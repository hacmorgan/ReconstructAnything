"""Processes found and signalled by PID only, and the per-job run lock.

Nothing here matches command lines: a calling shell's command line holds the same paths as the
engine's, and matching it once killed our own ssh shell (Spike 2). A PID is only signalled after
its `/proc` start time (and the boot) are checked against what was recorded, through a pidfd
where the platform has one, so a reused PID is never signalled.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProcStat:
    state: str
    ppid: int
    pgrp: int
    start_ticks: int


def proc_stat(pid: int) -> ProcStat | None:
    """`/proc/<pid>/stat`, or None if there is no such process."""
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    # The command name is in parentheses and may hold spaces or parentheses itself.
    fields = text[text.rindex(")") + 2 :].split()
    return ProcStat(
        state=fields[0], ppid=int(fields[1]), pgrp=int(fields[2]), start_ticks=int(fields[19])
    )


def boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def process_alive(pid: int, start_ticks: int, boot: str | None = None) -> bool:
    """Whether `pid` is still the process that started at `start_ticks` in boot `boot`."""
    if boot is not None and boot != boot_id():
        return False
    stat = proc_stat(pid)
    return stat is not None and stat.start_ticks == start_ticks and stat.state not in ("Z", "X")


def children_of(pid: int, *, include_zombies: bool = False) -> list[int]:
    """Child processes of `pid`, found by their parent PID in `/proc`."""
    children = []
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        stat = proc_stat(int(entry.name))
        if stat is None or stat.ppid != pid:
            continue
        if include_zombies or stat.state not in ("Z", "X"):
            children.append(int(entry.name))
    return sorted(children)


def send_signal(pid: int, start_ticks: int, sig: signal.Signals) -> bool:
    """Signal `pid` if it is still the process started at `start_ticks`; False if it is gone."""
    pidfd_open = getattr(os, "pidfd_open", None)
    if pidfd_open is None:
        if not process_alive(pid, start_ticks):
            return False
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, sig)
            return True
        return False
    try:
        fd = pidfd_open(pid)
    except ProcessLookupError:
        return False
    try:
        # The pidfd pins this process: checked after opening, the PID cannot be reused under us.
        if not process_alive(pid, start_ticks):
            return False
        try:
            signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            return False
        return True
    finally:
        os.close(fd)


def _child_ticks(pid: int) -> dict[int, int]:
    found = {}
    for child in children_of(pid):
        stat = proc_stat(child)
        if stat is not None:
            found[child] = stat.start_ticks
    return found


def stop_engine(pid: int, start_ticks: int, *, timeout: float = 120.0, poll: float = 0.1) -> bool:
    """Stop a running `meshroom_compute` cleanly; True if it exited within `timeout`.

    SIGTERM to each of its children (the AliceVision tool runs in its own session, so
    signalling the engine alone would orphan it); `meshroom_compute` then marks the node ERROR
    and exits. With no child for two polls it is between nodes, so SIGINT. A child started
    after that still gets SIGTERM. Past the timeout, SIGKILL to its children and to it.
    """
    deadline = time.monotonic() + timeout
    signalled: set[tuple[int, int]] = set()
    childless_polls = 0
    interrupted = False
    while process_alive(pid, start_ticks):
        children = _child_ticks(pid)
        if time.monotonic() >= deadline:
            for child, ticks in children.items():
                send_signal(child, ticks, signal.SIGKILL)
            send_signal(pid, start_ticks, signal.SIGKILL)
            return False
        for child, ticks in children.items():
            if (child, ticks) not in signalled:
                send_signal(child, ticks, signal.SIGTERM)
                signalled.add((child, ticks))
        childless_polls = 0 if children else childless_polls + 1
        if childless_polls >= 2 and not interrupted:
            send_signal(pid, start_ticks, signal.SIGINT)
            interrupted = True
        time.sleep(poll)
    return True


def wait_gone(pid: int, start_ticks: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while process_alive(pid, start_ticks):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


# --- the run lock ---------------------------------------------------------------------------


def try_exclusive_lock(path: Path) -> int | None:
    """An fd holding an exclusive lock on `path` (made if absent), or None if another holder
    has it. The job's run lock and the prune's tuning lock are taken this way."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


# The run lock's callers predate the neutral name.
try_run_lock = try_exclusive_lock


def run_is_live(path: Path) -> bool:
    """Whether a run holds the lock. Probing takes the lock for a moment, so a start racing a
    probe can be refused as if a run were live; it is safe to retry."""
    fd = try_run_lock(path)
    if fd is None:
        return True
    os.close(fd)
    return False


# --- the GPU lock ---------------------------------------------------------------------------


def try_gpu_lock(path: Path, *, exclusive: bool) -> int | None:
    """An fd holding the machine's GPU lock, or None if it is held the other way.

    Engine starts take it shared, only while they launch; a segmenter takes it exclusive for as
    long as it runs (`capture.segmenter.segmenter_device`).
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd
