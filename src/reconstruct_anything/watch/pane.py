"""The MCP server's one contact with tmux: one marked pane beside the pane it was launched from.

`PaneHost.show(job)` opens a pane running the watch view beside the caller's pane, without taking
focus, or reuses it: the same job is left alone, another job replaces the view in the same pane.
`close()` kills it. The pane is found again on every call, never remembered, by the pane
option `PANE_MARK` holding this server's pid; a pane without that exact mark is never touched, so
a pane id tmux has reused for someone else's pane is safe. `JOB_MARK` names the job it shows.

Opening is serialised per tmux window by an flock, since tool calls run in parallel. A zoomed
window gets no pane (a split would unzoom it). A pane or server that is gone means open afresh; a
dead marked pane (remain-on-exit) is respawned in place, so dead panes never pile up; a tmux that
does not answer means skip this time, since it may already have a pane. Failures are
logged and never raised: the pane is a convenience, never a reason for a tool call to fail.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import logging
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..experiments._procs import proc_stat
from .tmux import Tmux, TmuxResult

logger = logging.getLogger(__name__)

PANE_MARK = "@reconstruct-anything-pane"
JOB_MARK = "@reconstruct-anything-job"
PANE_WIDTH = "34%"
DEADLINE_SECONDS = 5.0
_LOCK_POLL_SECONDS = 0.02


def watch_command(jobs_root: Path, config: Path | None) -> Callable[[str], list[str]]:
    """The pane's command for a job: this environment's own CLI, run directly with no shell, so
    the pane closes when the viewer exits."""
    executable = str(Path(sys.executable).parent / "reconstruct-anything")
    root = jobs_root.expanduser()

    def command(job_id: str) -> list[str]:
        options = ["--config", str(config)] if config is not None else []
        return [
            executable,
            *options,
            "watch",
            "--job",
            str(root / job_id),
            "--server-pid",
            str(os.getpid()),
        ]

    return command


def _descends_from(pid: int, ancestor: int) -> bool:
    seen: set[int] = set()
    current = pid
    while current > 0 and current not in seen:
        if current == ancestor:
            return True
        seen.add(current)
        stat = proc_stat(current)
        if stat is None:
            return False
        current = stat.ppid
    return False


def _working_directory(pid: str) -> str | None:
    try:
        return os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return None


@dataclass(frozen=True)
class _OurPane:
    pane_id: str
    dead: bool
    job: str


class _GiveUp(Exception):
    """This call cannot go on; the reason has been logged."""


class PaneHost:
    def __init__(
        self,
        tmux: Tmux,
        caller_pane: str,
        command: Callable[[str], list[str]],
        lock_dir: Path,
        *,
        deadline_seconds: float = DEADLINE_SECONDS,
    ) -> None:
        self._tmux = tmux
        self._caller = caller_pane
        self._command = command
        self._lock_dir = lock_dir
        self._deadline_seconds = deadline_seconds
        self._mark = str(os.getpid())

    @classmethod
    def from_environment(
        cls,
        command: Callable[[str], list[str]],
        *,
        environ: Mapping[str, str] = os.environ,
        pid: int | None = None,
    ) -> PaneHost | None:
        """A host for the pane this process runs in, or None outside tmux or when `$TMUX_PANE`
        was inherited from another process tree (the process does not descend from the pane)."""
        pid = os.getpid() if pid is None else pid
        socket = environ.get("TMUX", "").split(",")[0]
        caller = environ.get("TMUX_PANE", "")
        if not socket or not caller:
            return None
        tmux = Tmux(socket=socket)
        answer = tmux.run(
            "display-message",
            "-p",
            "-t",
            caller,
            "#{pane_id} #{pane_pid}",
            deadline=time.monotonic() + DEADLINE_SECONDS,
        )
        if not answer.ok:
            logger.info(
                "no progress pane: tmux could not describe pane %s (%s)", caller, answer.error
            )
            return None
        fields = answer.stdout.split()
        if len(fields) != 2 or fields[0] != caller or not fields[1].isdigit():
            logger.info("no progress pane: tmux has no pane %s", caller)
            return None
        if not _descends_from(pid, int(fields[1])):
            logger.info(
                "no progress pane: $TMUX_PANE %s was inherited from another terminal", caller
            )
            return None
        runtime = environ.get("XDG_RUNTIME_DIR", "")
        lock_dir = Path(runtime) if os.path.isabs(runtime) else Path(tempfile.gettempdir())
        return cls(tmux, caller, command, lock_dir)

    def show(self, job_id: str) -> None:
        """Show `job_id` in the pane, opening it if needed. Never raises for tmux trouble."""
        deadline = time.monotonic() + self._deadline_seconds
        try:
            window, cwd = self._caller_window(deadline)
            with self._window_lock(window, deadline):
                panes = self._find_ours(window, deadline)
                if not panes:
                    self._split(job_id, cwd, deadline)
                    return
                pane = panes[0]
                if pane.dead or pane.job != job_id:
                    self._respawn(pane.pane_id, job_id, deadline)
        except _GiveUp:
            pass

    def close(self) -> None:
        """Kill every pane in this window carrying our exact mark, live or dead."""
        deadline = time.monotonic() + self._deadline_seconds
        try:
            window, _ = self._caller_window(deadline, refuse_zoomed=False)
            for pane in self._find_ours(window, deadline):
                self._check(
                    self._run("kill-pane", "-t", pane.pane_id, deadline=deadline),
                    f"close pane {pane.pane_id}",
                )
        except _GiveUp:
            pass

    def _run(self, *args: str, deadline: float) -> TmuxResult:
        return self._tmux.run(*args, deadline=deadline)

    def _check(self, result: TmuxResult, purpose: str) -> TmuxResult:
        if result.ok:
            return result
        if result.timed_out:
            logger.warning(
                "progress pane: tmux did not answer, could not %s (%s)", purpose, result.error
            )
        else:
            logger.info("progress pane: could not %s (%s)", purpose, result.error)
        raise _GiveUp

    def _caller_window(
        self, deadline: float, *, refuse_zoomed: bool = True
    ) -> tuple[str, str | None]:
        """The caller's window id and working directory; gives up when the caller is gone (tmux
        answers for another pane then) or, if asked, when the window is zoomed."""
        result = self._check(
            self._run(
                "display-message",
                "-p",
                "-t",
                self._caller,
                "#{pane_id} #{window_id} #{window_zoomed_flag} #{pane_pid}",
                deadline=deadline,
            ),
            f"find pane {self._caller}",
        )
        fields = result.stdout.split()
        if len(fields) != 4 or fields[0] != self._caller:
            logger.info("no progress pane: pane %s is gone", self._caller)
            raise _GiveUp
        _, window, zoomed, pane_pid = fields
        if refuse_zoomed and zoomed == "1":
            logger.info("no progress pane: the window of pane %s is zoomed", self._caller)
            raise _GiveUp
        return window, _working_directory(pane_pid)

    def _find_ours(self, window: str, deadline: float) -> list[_OurPane]:
        """The window's panes carrying our mark, live ones first. A dead one (remain-on-exit kept
        it after the viewer exited) is still ours to respawn or kill, so none pile up."""
        result = self._check(
            self._run(
                "list-panes",
                "-t",
                window,
                "-F",
                f"#{{pane_id}} #{{pane_dead}} #{{{PANE_MARK}}} #{{{JOB_MARK}}}",
                deadline=deadline,
            ),
            f"list the panes of window {window}",
        )
        panes = []
        for line in result.stdout.splitlines():
            fields = line.split(" ", 3)
            if len(fields) == 4 and fields[2] == self._mark:
                panes.append(_OurPane(pane_id=fields[0], dead=fields[1] != "0", job=fields[3]))
        return sorted(panes, key=lambda pane: pane.dead)

    def _require_time_to_answer(self, deadline: float, purpose: str) -> None:
        """Give up unless tmux has its full per-call timeout left: a split that times out may
        still act, leaving an unmarked second pane."""
        if deadline - time.monotonic() < self._tmux.timeout:
            logger.warning("progress pane: too little time left to %s", purpose)
            raise _GiveUp

    def _split(self, job_id: str, cwd: str | None, deadline: float) -> None:
        self._require_time_to_answer(deadline, "open the pane")
        directory = ["-c", cwd.replace("#", "##")] if cwd is not None else []
        result = self._run(
            *("split-window", "-h", "-d", "-l", PANE_WIDTH, "-P", "-F", "#{pane_id}"),
            *("-t", self._caller, *directory),
            *self._command(job_id),
            deadline=deadline,
        )
        if result.timed_out:
            logger.warning("progress pane: tmux did not answer a split; a pane may have opened")
            raise _GiveUp
        pane = self._check(result, "open the pane").stdout.strip()
        self._set_marks(pane, job_id, deadline, mark_owner=True)

    def _respawn(self, pane: str, job_id: str, deadline: float) -> None:
        self._require_time_to_answer(deadline, f"show job {job_id} in pane {pane}")
        self._check(
            self._run("respawn-pane", "-k", "-t", pane, *self._command(job_id), deadline=deadline),
            f"show job {job_id} in pane {pane}",
        )
        self._set_marks(pane, job_id, deadline, mark_owner=False)

    def _set_marks(self, pane: str, job_id: str, deadline: float, *, mark_owner: bool) -> None:
        marks = [(PANE_MARK, self._mark)] if mark_owner else []
        for option, value in [*marks, (JOB_MARK, job_id)]:
            self._check(
                self._run("set-option", "-p", "-t", pane, option, value, deadline=deadline),
                f"mark pane {pane}",
            )

    @contextmanager
    def _window_lock(self, window: str, deadline: float) -> Iterator[None]:
        server = self._tmux.socket or "\0".join(self._tmux.server_args)
        digest = hashlib.sha256(os.fsencode(server)).hexdigest()[:12]
        path = self._lock_dir / f"pane-{digest}-{window}.lock"
        try:
            descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except OSError as error:
            logger.warning("no progress pane: could not open the lock %s (%s)", path, error)
            raise _GiveUp from None
        try:
            while True:
                try:
                    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as error:
                    if error.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                        logger.warning("no progress pane: could not lock %s (%s)", path, error)
                        raise _GiveUp from None
                    if time.monotonic() >= deadline:
                        logger.warning("no progress pane: another call held %s too long", path)
                        raise _GiveUp from None
                    time.sleep(_LOCK_POLL_SECONDS)
            yield
        finally:
            os.close(descriptor)
