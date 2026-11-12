"""The `watch` command's loop: redraw the view each tick, and leave at the right moments.

It leaves (0) at once for a job that has already ended; for one that ends while watched, once the
final frame has been up for the linger time; and when the MCP server it was launched beside is
gone. Ctrl-C leaves with 130. A tick whose read fails (`SnapshotUnavailable`) keeps the last
frame; after `STALE_AFTER_FAILURES` failures in a row the frame says it is stale, and why. The
watcher only reads: nothing here writes to a job.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from ..experiments._procs import proc_stat
from ..experiments.service import job_records
from ..job import Job, JobStateError
from ..storage.retention import JOB_ENDED
from .snapshot import GpuReading, Snapshot, SnapshotUnavailable, read_gpu, take_snapshot
from .view import render

GPU_REFRESH_SECONDS = 2.0
STALE_AFTER_FAILURES = 3


def server_alive(pid: int) -> bool:
    stat = proc_stat(pid)
    return stat is not None and stat.state not in ("Z", "X")


class DefaultJob(NamedTuple):
    path: Path | None
    # Jobs skipped because they could not be read, so "none open" can say it may be wrong.
    unreadable: int


def default_job(jobs_root: Path) -> DefaultJob:
    """The open job (no `job.ended`) whose ledger was written most recently."""
    newest: tuple[datetime, Path] | None = None
    unreadable = 0
    for record in job_records(jobs_root):
        job_dir = jobs_root.expanduser() / record.id
        try:
            entries = Job.open_dir(job_dir, read_only=True).ledger.entries()
        except (OSError, ValueError, JobStateError):
            unreadable += 1
            continue
        if not entries or any(e.action == JOB_ENDED for e in entries):
            continue
        last = max(e.timestamp for e in entries)
        if newest is None or last > newest[0]:
            newest = (last, job_dir)
    return DefaultJob(None if newest is None else newest[1], unreadable)


def run_watch(
    job_dir: Path,
    *,
    server_pid: int | None,
    refresh_seconds: float = 1.0,
    linger_seconds: float = 10.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    console: Console | None = None,
) -> int:
    console = console or Console()
    gpu: GpuReading | None = None
    gpu_read_at: float | None = None
    ended_seen_at: float | None = None
    last: Snapshot | None = None
    failures = 0
    failing_since = 0.0
    if server_pid is not None and not server_alive(server_pid):
        return 0
    if _already_ended(job_dir):
        return 0
    try:
        with Live(screen=True, auto_refresh=False, console=console) as live:
            while True:
                if server_pid is not None and not server_alive(server_pid):
                    return 0
                tick = clock()
                if gpu_read_at is None or tick - gpu_read_at >= GPU_REFRESH_SECONDS:
                    gpu, gpu_read_at = read_gpu(), tick
                size = console.size
                try:
                    snapshot = take_snapshot(job_dir, now=datetime.now(UTC), gpu=gpu)
                except SnapshotUnavailable as err:
                    if failures == 0:
                        failing_since = tick
                    failures += 1
                    if last is None:
                        live.update(Text(f"waiting for {job_dir.name}"), refresh=True)
                    elif failures >= STALE_AFTER_FAILURES:
                        # The cause alone: the full message leads with the job's path.
                        cause = err.__cause__ or err
                        stale = Text(
                            f"stale: reading failed for {tick - failing_since:.0f}s: "
                            f"{type(cause).__name__}: {cause}",
                            style="dim",
                            no_wrap=True,
                            overflow="crop",
                        )
                        frame = render(last, size.width, max(1, size.height - 1))
                        live.update(Group(frame, stale), refresh=True)
                else:
                    failures = 0
                    last = snapshot
                    live.update(render(snapshot, size.width, size.height), refresh=True)
                    if snapshot.ended_at is not None and ended_seen_at is None:
                        ended_seen_at = tick
                if ended_seen_at is not None and clock() - ended_seen_at >= linger_seconds:
                    return 0
                sleep(refresh_seconds)
    except KeyboardInterrupt:
        return 130


def _already_ended(job_dir: Path) -> bool:
    """Whether the job had ended before the watch began; an unreadable job is not known to have."""
    try:
        snapshot = take_snapshot(job_dir, now=datetime.now(UTC), gpu=None)
    except SnapshotUnavailable:
        return False
    return snapshot.ended_at is not None
