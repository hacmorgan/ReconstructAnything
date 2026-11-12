"""The `watch` command's loop: redraw the view each tick, and leave at the right moments.

It leaves (0) when the job has ended and the final frame has been up for the linger time, or when
the MCP server it was launched beside is gone; Ctrl-C leaves with 130. A tick whose read fails
(`SnapshotUnavailable`) keeps the last frame. The watcher only reads: nothing here writes to a job.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.text import Text

from ..experiments._procs import proc_stat
from ..experiments.service import job_records
from ..job import Job, JobStateError
from ..storage.retention import JOB_ENDED
from .snapshot import GpuReading, SnapshotUnavailable, read_gpu, take_snapshot
from .view import render

GPU_REFRESH_SECONDS = 2.0


def server_alive(pid: int) -> bool:
    stat = proc_stat(pid)
    return stat is not None and stat.state not in ("Z", "X")


def default_job(jobs_root: Path) -> Path | None:
    """The open job (no `job.ended`) whose ledger was written most recently."""
    newest: tuple[datetime, Path] | None = None
    for record in job_records(jobs_root):
        job_dir = jobs_root.expanduser() / record.id
        try:
            entries = Job.open_dir(job_dir, read_only=True).ledger.entries()
        except (OSError, ValueError, JobStateError):
            continue
        if not entries or any(e.action == JOB_ENDED for e in entries):
            continue
        last = max(e.timestamp for e in entries)
        if newest is None or last > newest[0]:
            newest = (last, job_dir)
    return None if newest is None else newest[1]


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
    shown = False
    if server_pid is not None and not server_alive(server_pid):
        return 0
    try:
        with Live(screen=True, auto_refresh=False, console=console) as live:
            while True:
                if server_pid is not None and not server_alive(server_pid):
                    return 0
                tick = clock()
                if gpu_read_at is None or tick - gpu_read_at >= GPU_REFRESH_SECONDS:
                    gpu, gpu_read_at = read_gpu(), tick
                try:
                    snapshot = take_snapshot(job_dir, now=datetime.now(UTC), gpu=gpu)
                except SnapshotUnavailable:
                    if not shown:
                        live.update(Text(f"waiting for {job_dir.name}"), refresh=True)
                else:
                    size = console.size
                    live.update(render(snapshot, size.width, size.height), refresh=True)
                    shown = True
                    if snapshot.ended_at is not None and ended_seen_at is None:
                        ended_seen_at = tick
                if ended_seen_at is not None and clock() - ended_seen_at >= linger_seconds:
                    return 0
                sleep(refresh_seconds)
    except KeyboardInterrupt:
        return 130
