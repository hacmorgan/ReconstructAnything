"""A run's progress, read from its files and nothing else.

`read_progress` is shared by the runner (which reports it to the agent) and `peek_run` (which the
viewer polls). Reading never writes, signals or takes a lock: unlike `MeshroomRunner.status`, it
cannot record a run's end or stop a run, so a viewer cannot change an outcome. `peek_run` also
never imports code a run names (the plan's free-space probe): it measures free space itself, and
it raises `ValueError` for a run file that is present but unreadable, so the viewer skips that
tick rather than drawing a run with no progress.
"""

from __future__ import annotations

import socket
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from ..storage.policy import disk_free
from ._procs import process_alive
from .experiment import Experiment, ExperimentState, Failure, RunResult
from .node_status import EXCERPT_LINES, SUCCESS, NodeStatus, node_status, tail
from .runner import RunProgress
from .supervisor import (
    COMPUTE_LOG,
    ENGINE_FILE,
    PLAN_FILE,
    EngineInfo,
    RunPlan,
    free_space_function,
    now,
    read_model,
)

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


class LiveRun(BaseModel):
    """What a read of a RUNNING experiment found; every field is None when it is not knowable."""

    model_config = _MODEL_CONFIG

    progress: RunProgress | None
    engine_alive: bool | None
    # The host the run is on, when it is not this one.
    elsewhere: str | None


def node_statuses(plan: RunPlan) -> dict[str, NodeStatus]:
    return {n.name: node_status(n.name, n.node_type, Path(n.folder)) for n in plan.nodes}


def read_progress(
    experiment: Experiment,
    run_dir: Path,
    plan: RunPlan,
    state: ExperimentState,
    *,
    failure: Failure | None = None,
    result: RunResult | None = None,
    free_space: Callable[[Path], int | None] | None = None,
) -> RunProgress:
    """`free_space` measures the hot root; by default the plan's own probe."""
    statuses = node_statuses(plan)
    cached_starts = dict(plan.cached_starts)
    computed = [
        n.name
        for n in plan.nodes
        if n.name in plan.to_execute
        or (n.name in cached_starts and statuses[n.name].start != cached_starts[n.name])
    ]
    cached = [n.name for n in plan.nodes if n.name in cached_starts and n.name not in computed]
    current = next((n for n in computed if statuses[n].state == "RUNNING"), None)
    excerpt = ""
    if current is not None:
        excerpt = statuses[current].log_tail(EXCERPT_LINES)
    elif failure is not None and failure.node is not None:
        excerpt = statuses[failure.node].log_tail(EXCERPT_LINES)
    if not excerpt:
        excerpt = tail(run_dir / COMPUTE_LOG, EXCERPT_LINES)
    engine = read_model(run_dir / ENGINE_FILE, EngineInfo)
    if result is not None:
        elapsed = result.wall_clock.total_seconds()
    elif engine is not None:
        elapsed = max(0.0, (now() - engine.started_at).total_seconds())
    else:
        elapsed = 0.0
    return RunProgress(
        experiment=experiment.id,
        state=state,
        nodes_total=len(plan.to_execute),
        nodes_done=sum(statuses[n].state == SUCCESS for n in plan.to_execute),
        current_node=current,
        cached=tuple(cached),
        computed=tuple(computed),
        log_excerpt=excerpt,
        elapsed_seconds=elapsed,
        free_bytes=(free_space or free_space_function(plan.free_space_probe))(Path(plan.hot_root)),
        failure=failure,
        result=result,
    )


def peek_run(experiment: Experiment, hostname: str | None = None) -> LiveRun:
    """The progress of a RUNNING experiment and whether its engine is still alive, from its run
    files alone. Not-running experiments, and runs whose files are not written yet, give Nones;
    a run file that is there but unreadable raises `ValueError`."""
    run = experiment.run
    if experiment.state != ExperimentState.RUNNING or run is None:
        return LiveRun(progress=None, engine_alive=None, elsewhere=None)
    if run.host != (hostname if hostname is not None else socket.gethostname()):
        return LiveRun(progress=None, engine_alive=None, elsewhere=run.host)
    run_dir = Path(run.run_dir)
    plan = _read_present(run_dir / PLAN_FILE, RunPlan)
    engine = _read_present(run_dir / ENGINE_FILE, EngineInfo)
    alive = (
        None if engine is None else process_alive(engine.pid, engine.start_ticks, engine.boot_id)
    )
    progress = (
        None
        if plan is None
        else read_progress(
            experiment, run_dir, plan, ExperimentState.RUNNING, free_space=_free_bytes
        )
    )
    return LiveRun(progress=progress, engine_alive=alive, elsewhere=None)


def _read_present[M: BaseModel](path: Path, model: type[M]) -> M | None:
    """The file's model, None if it is missing; a file that does not hold one raises
    `ValueError` (unlike `read_model`, which the runner relies on to treat it as missing)."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    return model.model_validate_json(text)


def _free_bytes(path: Path) -> int | None:
    try:
        return disk_free(path)
    except OSError:
        return None
