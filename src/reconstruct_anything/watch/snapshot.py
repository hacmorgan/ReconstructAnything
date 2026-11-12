"""Everything the watch view draws, gathered read-only in one pass.

`take_snapshot` opens the job read-only, reads its experiments' ledgered state and, for a live
run, its run files (`peek_run`); it never writes, signals or locks, so watching cannot change a
job. Any read that fails this tick (a file replaced mid-read, a ledger line half-written) is
`SnapshotUnavailable`: the view keeps its last frame and tries again.
"""

from __future__ import annotations

import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..experiments import ExperimentState, list_experiments
from ..experiments.experiment import APPROVAL_RECORDED, APPROVAL_REQUESTED, Experiment
from ..experiments.progress import peek_run
from ..job import RELAYED_QUESTION, Job, JobStateError, LedgerEntry
from ..storage.retention import JOB_ENDED

logger = logging.getLogger(__name__)

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
LOG_TAIL_LINES = 2
GPU_QUERY_TIMEOUT_SECONDS = 2
MIB = 2**20


class SnapshotUnavailable(Exception):
    """The job could not be read this tick."""


class BudgetBar(BaseModel):
    model_config = _MODEL_CONFIG

    name: Literal["iterations", "wall hours", "GPU-hours"]
    recorded: float
    live: float
    # None means unlimited.
    limit: float | None


class RunView(BaseModel):
    model_config = _MODEL_CONFIG

    experiment: int
    stage: str
    nodes_done: int
    nodes_total: int
    current_node: str | None
    elapsed_seconds: float
    expected_seconds: float | None
    upper_seconds: float | None
    log_tail: tuple[str, ...]
    free_bytes: int | None
    engine_exited: bool
    elsewhere: str | None


class ExperimentLine(BaseModel):
    model_config = _MODEL_CONFIG

    id: int
    stage: str
    state: str
    wall_seconds: float | None
    # The failure class, or the headline metric once evaluated, else "".
    note: str


class GpuReading(BaseModel):
    model_config = _MODEL_CONFIG

    utilisation_pct: int
    vram_used_bytes: int
    vram_total_bytes: int


class Snapshot(BaseModel):
    model_config = _MODEL_CONFIG

    job_id: str
    data_path: str
    bars: tuple[BudgetBar, ...]
    run: RunView | None
    waiting_on: str | None
    experiments: tuple[ExperimentLine, ...]
    gpu: GpuReading | None
    ended_at: datetime | None
    taken_at: datetime


_gpu_failure_logged = False


def read_gpu() -> GpuReading | None:
    """The GPU's figures, or None without one. A failing driver (not merely a missing
    `nvidia-smi`) is logged once, so a broken GPU is not mistaken for no GPU."""
    global _gpu_failure_logged
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=GPU_QUERY_TIMEOUT_SECONDS,
            check=True,
        ).stdout
        utilisation, used, total = (int(part) for part in out.splitlines()[0].split(","))
    except FileNotFoundError:
        return None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as err:
        if not _gpu_failure_logged:
            _gpu_failure_logged = True
            logger.warning("watch: no GPU figures, nvidia-smi failed (%s)", err)
        return None
    return GpuReading(
        utilisation_pct=utilisation, vram_used_bytes=used * MIB, vram_total_bytes=total * MIB
    )


def take_snapshot(job_dir: Path, *, now: datetime, gpu: GpuReading | None) -> Snapshot:
    try:
        return _snapshot(job_dir, now, gpu)
    # KeyError, IndexError and StopIteration: a backstop for a ledger entry the experiments'
    # fold has not caught up with; the derivations below tolerate the known cases.
    except (OSError, ValueError, KeyError, IndexError, StopIteration, JobStateError) as err:
        raise SnapshotUnavailable(f"{job_dir}: {type(err).__name__}: {err}") from err


def _snapshot(job_dir: Path, now: datetime, gpu: GpuReading | None) -> Snapshot:
    job = Job.open_dir(job_dir, read_only=True)
    # Entries first: the fold reads the ledger again, later, so it sees every entry they hold.
    entries = job.ledger.entries()
    experiments = list_experiments(job)
    live = next((e for e in experiments if e.state == ExperimentState.RUNNING), None)
    run = None if live is None else _run_view(live)
    return Snapshot(
        job_id=job.id,
        data_path=job.record.data_path,
        bars=_bars(job, run),
        run=run,
        waiting_on=None if run is not None else _waiting_on(entries, experiments, now),
        experiments=tuple(_line(e) for e in experiments),
        gpu=gpu,
        ended_at=next((e.timestamp for e in reversed(entries) if e.action == JOB_ENDED), None),
        taken_at=now,
    )


def _bars(job: Job, run: RunView | None) -> tuple[BudgetBar, ...]:
    limits, usage = job.record.budget.limits, job.record.budget.usage
    live_hours = 0.0 if run is None else run.elapsed_seconds / 3600
    wall_limit = limits.max_wall_clock
    return (
        BudgetBar(
            name="iterations",
            recorded=usage.iterations,
            live=0 if run is None else 1,
            limit=limits.max_iterations,
        ),
        BudgetBar(
            name="wall hours",
            recorded=usage.wall_clock.total_seconds() / 3600,
            live=live_hours,
            limit=None if wall_limit is None else wall_limit.total_seconds() / 3600,
        ),
        BudgetBar(
            name="GPU-hours", recorded=usage.gpu_hours, live=live_hours, limit=limits.max_gpu_hours
        ),
    )


def _run_view(experiment: Experiment) -> RunView:
    peeked = peek_run(experiment)
    progress = peeked.progress
    # The estimate the start was checked against; the proposal's own is optional.
    estimate = experiment.start.estimate if experiment.start else experiment.record.estimate
    time_estimate = None if estimate is None else estimate.time_seconds
    lines = [
        line for line in (progress.log_excerpt.splitlines() if progress else []) if line.strip()
    ]
    return RunView(
        experiment=experiment.id,
        stage=str(experiment.record.stage),
        nodes_done=0 if progress is None else progress.nodes_done,
        nodes_total=0 if progress is None else progress.nodes_total,
        current_node=None if progress is None else progress.current_node,
        elapsed_seconds=0.0 if progress is None else progress.elapsed_seconds,
        expected_seconds=None if time_estimate is None else time_estimate.expected,
        upper_seconds=None if time_estimate is None else time_estimate.upper,
        log_tail=tuple(lines[-LOG_TAIL_LINES:]),
        free_bytes=None if progress is None else progress.free_bytes,
        engine_exited=peeked.engine_alive is False,
        elsewhere=peeked.elsewhere,
    )


def _line(experiment: Experiment) -> ExperimentLine:
    note = ""
    if experiment.failure is not None:
        note = experiment.failure.failure_class
    elif experiment.evaluation is not None and experiment.evaluation.metrics:
        name, value = experiment.evaluation.metrics[0]
        note = f"{name} {value:g}"
    return ExperimentLine(
        id=experiment.id,
        stage=str(experiment.record.stage),
        state=str(experiment.state),
        wall_seconds=None
        if experiment.result is None
        else experiment.result.wall_clock.total_seconds(),
        note=note,
    )


def _waiting_on(
    entries: list[LedgerEntry], experiments: tuple[Experiment, ...], now: datetime
) -> str | None:
    asked = [e for e in entries if e.action in (APPROVAL_REQUESTED, RELAYED_QUESTION)]
    if asked:
        latest = asked[-1]
        subject = _subject(latest)
        answered = any(
            subject is not None and e.seq > latest.seq and e.details.get("subject") == subject
            for e in entries
            if e.action == APPROVAL_RECORDED
        )
        if not answered:
            if latest.action == RELAYED_QUESTION:
                return "answer the agent in chat"
            experiment = _by_id(experiments, latest.details.get("experiment"))
            if experiment is not None:
                hours = _expected_hours(experiment)
                expected = "" if hours is None else f" ({hours:.1f} h expected)"
                return f"your answer: start experiment {experiment.id}{expected}"
    decisions = [
        e for e in entries if e.action == APPROVAL_RECORDED and e.details.get("experiment")
    ]
    if decisions and decisions[-1].details.get("decision") == "approved":
        experiment = _by_id(experiments, decisions[-1].details.get("experiment"))
        if experiment is not None and experiment.state == ExperimentState.AWAITING_APPROVAL:
            return f"approved; agent to start experiment {experiment.id}"
    if not entries:
        return None
    last = entries[-1]
    return f"agent: last action {last.action}, {_age((now - last.timestamp).total_seconds())}"


def _age(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s ago"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    if seconds < 86400:
        return f"{seconds // 3600} h ago"
    return f"{seconds // 86400} d ago"


def _subject(entry: LedgerEntry) -> str | None:
    if entry.action == APPROVAL_REQUESTED:
        experiment = entry.details.get("experiment")
        return None if experiment is None else f"start experiment {experiment}"
    return entry.details.get("subject")


def _by_id(experiments: tuple[Experiment, ...], experiment_id: object) -> Experiment | None:
    return next((e for e in experiments if e.id == experiment_id), None)


def _expected_hours(experiment: Experiment) -> float | None:
    request = experiment.request
    return None if request is None else request.estimate.time_seconds.expected / 3600
