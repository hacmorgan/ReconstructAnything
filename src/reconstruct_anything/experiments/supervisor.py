"""The run supervisor: the process that owns `meshroom_compute` for one run.

Started by the runner as `python -m reconstruct_anything.experiments.supervisor RUN_DIR LOCK_FD`
in a new session; it forks at once (so it is nobody's zombie) and then:

1. writes `supervisor.json` (its PID, start time, boot), so a launch that times out can stop it;
2. launches the engine with SIGINT at its default (a server started from a non-interactive
   shell inherits SIGINT ignored, and the engine would then ignore the between-nodes SIGINT),
   handing it the run lock;
3. writes `engine.json`, and every poll checks free space, cancelling at the floor
   (`cancel.json` reason out-of-disk) with the same stop as a requested cancel;
4. as a child subreaper, stops any tool the engine orphaned, then writes `outcome.json`.

It never writes the job's ledger; the server records the run's end from these files. If it
fails after launching the engine, or is sent SIGTERM, it stops the engine before exiting.

Gap: if the supervisor and the engine are both SIGKILLed while a tool runs, the tool is
re-parented to init and runs on untracked. It holds no run lock, so a later run may start
beside it until it ends.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from .._files import publish_new, write_atomic
from ..engine.stages import Stage
from ..storage.policy import disk_free
from ._procs import boot_id, children_of, proc_stat, send_signal, stop_engine

MODULE = "reconstruct_anything.experiments.supervisor"
_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")

PLAN_FILE = "run.json"
SUPERVISOR_FILE = "supervisor.json"
ENGINE_FILE = "engine.json"
CANCEL_FILE = "cancel.json"
OUTCOME_FILE = "outcome.json"
ENGINE_PROJECT = "engine.mg"
COMPUTE_LOG = "compute.log"
SUPERVISOR_LOG = "supervisor.log"

_PR_SET_CHILD_SUBREAPER = 36


class PlannedNode(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    node_type: str
    folder: str


class RunPlan(BaseModel):
    """What was launched, written before the engine starts."""

    model_config = _MODEL_CONFIG

    experiment: int
    stage: Stage
    command: tuple[str, ...]
    cache_dir: str
    nodes: tuple[PlannedNode, ...]
    # What the engine will compute (its dfsToProcess from the start nodes).
    to_execute: tuple[str, ...]
    # Nodes SUCCESS at launch with their start times, to tell reused from recomputed.
    cached_starts: tuple[tuple[str, str | None], ...]
    hot_root: str
    floor_bytes: int
    poll_seconds: float
    env: tuple[tuple[str, str], ...] = ()
    # "module:function" taking a Path and returning free bytes; None is the real disk.
    free_space_probe: str | None = None
    # Whole-device GPU memory just before launch (nvidia-smi), when it could be measured.
    gpu_used_before_bytes: int | None = None
    gpu_free_before_bytes: int | None = None
    # What `command` is: `meshroom_compute`, or the OpenMVS driver (Task 32), which is stopped
    # through itself rather than its children (`stop_run`).
    driver: Literal["meshroom_compute", "openmvs"] = "meshroom_compute"


class ProcessInfo(BaseModel):
    model_config = _MODEL_CONFIG

    pid: int
    start_ticks: int
    boot_id: str


class EngineInfo(BaseModel):
    model_config = _MODEL_CONFIG

    pid: int
    start_ticks: int
    boot_id: str
    supervisor_pid: int
    supervisor_start_ticks: int
    # The supervisor's process group (its launch session). AliceVision tools run in sessions of
    # their own, so signalling this group would not reach them; nothing signals it.
    process_group: int
    started_at: datetime


class CancelRequest(BaseModel):
    model_config = _MODEL_CONFIG

    reason: Literal["requested", "out-of-disk"]
    at: datetime
    message: str = ""
    free_bytes: int | None = None
    floor_bytes: int | None = None


class Outcome(BaseModel):
    model_config = _MODEL_CONFIG

    returncode: int | None
    ended_at: datetime
    orphans: tuple[int, ...] = ()
    error: str | None = None


def now() -> datetime:
    return datetime.now(UTC)


def write_model(path: Path, model: BaseModel) -> None:
    write_atomic(path, model.model_dump_json(indent=2).encode())


def read_model[M: BaseModel](path: Path, model: type[M]) -> M | None:
    """The file's model; None if it is missing or does not hold one. Other errors raise."""
    try:
        return model.model_validate_json(path.read_text())
    except FileNotFoundError:
        return None
    except ValidationError:
        return None


def request_cancel(run_dir: Path, request: CancelRequest) -> bool:
    """Record why the run is being stopped; False if a reason is already recorded (it stands)."""
    try:
        publish_new(run_dir / CANCEL_FILE, request.model_dump_json(indent=2).encode())
    except FileExistsError:
        return False
    return True


def free_space_function(probe: str | None) -> Callable[[Path], int]:
    if probe is None:
        return disk_free
    module, _, name = probe.partition(":")
    return getattr(importlib.import_module(module), name)


def stop_run(
    run_dir: Path,
    driver: str,
    pid: int,
    start_ticks: int,
    *,
    timeout: float = 120.0,
) -> bool:
    """Stop a run's engine process the way its driver needs; True if it exited in time."""
    if driver == "openmvs":
        from ..engine.openmvs.runner import stop_driver

        return stop_driver(run_dir, pid, start_ticks, timeout=timeout)
    return stop_engine(pid, start_ticks, timeout=timeout)


def run_driver(run_dir: Path) -> str:
    plan = read_model(run_dir / PLAN_FILE, RunPlan)
    return plan.driver if plan is not None else "meshroom_compute"


def check_disk_floor(run_dir: Path, plan: RunPlan, engine: EngineInfo) -> bool:
    """Cancel the run as out of disk if free space is below the floor; True if this did."""
    free = free_space_function(plan.free_space_probe)(Path(plan.hot_root))
    if free >= plan.floor_bytes:
        return False
    request = CancelRequest(
        reason="out-of-disk",
        at=now(),
        message="free space reached the floor",
        free_bytes=free,
        floor_bytes=plan.floor_bytes,
    )
    if request_cancel(run_dir, request):
        stop_run(run_dir, plan.driver, engine.pid, engine.start_ticks)
        return True
    return False


def _become_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        print(
            f"warning: PR_SET_CHILD_SUBREAPER failed (errno {ctypes.get_errno()}); tools "
            "orphaned by the engine will not be stopped",
            file=sys.stderr,
            flush=True,
        )


def _reap_orphans(timeout: float = 30.0) -> tuple[int, ...]:
    """Stop and reap processes re-parented to this subreaper after the engine exited."""
    me = os.getpid()
    seen: set[int] = set()
    deadline = time.monotonic() + timeout
    while True:
        for child in children_of(me):
            stat = proc_stat(child)
            if stat is None:
                continue
            late = time.monotonic() >= deadline
            if child not in seen or late:
                send_signal(child, stat.start_ticks, signal.SIGKILL if late else signal.SIGTERM)
                seen.add(child)
        try:
            while os.waitpid(-1, os.WNOHANG)[0] > 0:
                pass
        except ChildProcessError:
            return tuple(sorted(seen))
        if not children_of(me, include_zombies=True):
            return tuple(sorted(seen))
        time.sleep(0.1)


def _terminated(signum: int, frame: object) -> None:
    raise SystemExit(f"supervisor received signal {signum}")


def supervise(run_dir: Path, lock_fd: int) -> None:
    """Run the engine for `run_dir`'s plan, watch free space, record how it ended."""
    if os.fork() > 0:
        os._exit(0)
    # A SIGTERM (a launch being abandoned, `stop_orphan`) unwinds through the except path
    # below, which stops the engine, instead of killing this process and orphaning it.
    signal.signal(signal.SIGTERM, _terminated)
    returncode: int | None = None
    error: str | None = None
    orphans: tuple[int, ...] = ()
    process: subprocess.Popen[bytes] | None = None
    engine: EngineInfo | None = None
    try:
        me = proc_stat(os.getpid())
        assert me is not None
        boot = boot_id()
        write_model(
            run_dir / SUPERVISOR_FILE,
            ProcessInfo(pid=os.getpid(), start_ticks=me.start_ticks, boot_id=boot),
        )
        plan = RunPlan.model_validate_json((run_dir / PLAN_FILE).read_text())
        _become_subreaper()
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", **dict(plan.env)}
        with (run_dir / COMPUTE_LOG).open("ab") as log:
            process = subprocess.Popen(
                plan.command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock_fd,),
                env=env,
                cwd=run_dir,
            )
        engine_stat = proc_stat(process.pid)
        engine = EngineInfo(
            pid=process.pid,
            # An engine that already exited is recorded with ticks no live process has.
            start_ticks=engine_stat.start_ticks if engine_stat else -1,
            boot_id=boot,
            supervisor_pid=os.getpid(),
            supervisor_start_ticks=me.start_ticks,
            process_group=me.pgrp,
            started_at=now(),
        )
        write_model(run_dir / ENGINE_FILE, engine)
        while process.poll() is None:
            check_disk_floor(run_dir, plan, engine)
            try:
                process.wait(timeout=plan.poll_seconds)
            except subprocess.TimeoutExpired:
                pass
        returncode = process.returncode
        orphans = _reap_orphans()
    except BaseException:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        if process is not None and process.poll() is None:
            stat = proc_stat(process.pid)
            if stat is not None:
                stop_run(run_dir, run_driver(run_dir), process.pid, stat.start_ticks)
            process.wait()
            returncode = process.returncode
            orphans = _reap_orphans()
    finally:
        write_model(
            run_dir / OUTCOME_FILE,
            Outcome(returncode=returncode, ended_at=now(), orphans=orphans, error=error),
        )
        os.close(lock_fd)


def _main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(f"usage: python -m {MODULE} RUN_DIR LOCK_FD")
    supervise(Path(argv[0]), int(argv[1]))


if __name__ == "__main__":
    _main(sys.argv[1:])
