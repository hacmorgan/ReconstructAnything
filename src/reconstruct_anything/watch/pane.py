"""The MCP server's one contact with tmux: one marked pane beside the pane it was launched from.

`PaneHost.show(job)` opens a pane running the watch view beside the caller's pane, without taking
focus, or reuses it: the same job is left alone, another job replaces the view in the same pane.
`close()` kills it. The pane is found again on every call, never remembered, by the pane
option `PANE_MARK` holding this server's pid, anywhere in the caller's session (the user may move
it); a pane without that exact mark is never touched, so a pane id tmux has reused for someone
else's pane is safe. `JOB_MARK` names the job it shows. A pane we split but could not mark is
killed at once; extra marked panes are killed on the next show, so there is only ever one.

The pane goes beside the caller, at least the view's `MIN_WIDTH` columns wide, or below it, at
least the view's `MIN_HEIGHT` rows tall, when that would leave the caller narrower than
`CALLER_MIN_WIDTH`. A caller too small to give the view that and keep `CALLER_MIN_HEIGHT` rows
gets no pane. A pane id tmux prints is used as a target only when it looks like `%<digits>`:
an empty `-t` would mean tmux's current pane, which may not be ours.

Opening is serialised per tmux window by an flock, since tool calls run in parallel. A zoomed
window gets no new pane (a split would unzoom it). A pane or server that is gone means open
afresh; a dead marked pane (remain-on-exit) is respawned in place, so dead panes never pile up; a
tmux that does not answer means skip this time, since it may already have a pane. Failures are
logged and never raised: the pane is a convenience, never a reason for a tool call to fail.
"""

from __future__ import annotations

import errno
import fcntl
import hashlib
import logging
import os
import re
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from ..experiments._procs import proc_stat
from .tmux import Tmux, TmuxResult
from .view import MIN_HEIGHT, MIN_WIDTH

logger = logging.getLogger(__name__)

PANE_MARK = "@reconstruct-anything-pane"
JOB_MARK = "@reconstruct-anything-job"
PANE_SHARE = 0.34
CALLER_MIN_WIDTH = 80
CALLER_MIN_HEIGHT = 10
PANE_HEIGHT_SHARE = 0.4
_PANE_ID = re.compile(r"%\d+")
# Room for the caller query and the lock, then a split, its marks and a cleanup kill at the
# 2 s tmux timeout each; a tmux that answers takes milliseconds, so this bounds only a slow one.
DEADLINE_SECONDS = 8.0
_LOCK_POLL_SECONDS = 0.02


def watch_executable() -> Path:
    """This environment's own CLI, the pane's program."""
    return Path(sys.executable).parent / "reconstruct-anything"


def watch_command(jobs_root: Path, config: Path | None) -> Callable[[str], list[str]]:
    """The pane's command for a job: this environment's own CLI, run directly with no shell, so
    the pane closes when the viewer exits. Paths are made absolute: the pane starts in the
    caller's directory, not this process's."""
    executable = str(watch_executable())
    root = jobs_root.expanduser().absolute()
    config_file = None if config is None else config.expanduser().absolute()

    def command(job_id: str) -> list[str]:
        options = ["--config", str(config_file)] if config_file is not None else []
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
    except OSError as error:
        logger.debug("progress pane: no working directory for pid %s (%s)", pid, error)
        return None


def _lock_dir(environ: Mapping[str, str]) -> Path | None:
    """The user's runtime directory, else a private per-user directory under the temp dir; None
    when that is not ours alone, since another user could hold the lock there."""
    runtime = environ.get("XDG_RUNTIME_DIR", "")
    if os.path.isabs(runtime):
        return Path(runtime)
    path = Path(tempfile.gettempdir()) / f"ra-{os.getuid()}"
    try:
        path.mkdir(mode=0o700, exist_ok=True)
        info = os.lstat(path)
    except OSError as error:
        logger.warning("no progress pane: could not make the lock directory %s (%s)", path, error)
        return None
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        logger.warning("no progress pane: the lock directory %s is not private to this user", path)
        return None
    return path


@dataclass(frozen=True)
class _Caller:
    window: str
    zoomed: bool
    width: int
    height: int
    cwd: str | None


@dataclass(frozen=True)
class _OurPane:
    pane_id: str
    window: str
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
        # $TMUX is "socket,server pid,session"; the socket path may itself hold a comma.
        socket = environ.get("TMUX", "").rsplit(",", 2)[0]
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
        lock_dir = _lock_dir(environ)
        if lock_dir is None:
            return None
        return cls(tmux, caller, command, lock_dir)

    def show(self, job_id: str) -> None:
        """Show `job_id` in the pane, opening it if needed. Never raises for tmux trouble."""
        deadline = time.monotonic() + self._deadline_seconds
        try:
            caller = self._caller_window(deadline)
            with self._window_lock(caller.window, deadline):
                panes = self._find_ours(caller.window, deadline)
                if not panes:
                    if caller.zoomed:
                        logger.info(
                            "no progress pane: the window of pane %s is zoomed", self._caller
                        )
                        return
                    self._split(job_id, caller, deadline)
                    return
                pane, *extras = panes
                for extra in extras:
                    # Killing a pane in a zoomed window unzooms it; it can wait for a later show.
                    if not (caller.zoomed and extra.window == caller.window):
                        with suppress(_GiveUp):
                            self._check(
                                self._run("kill-pane", "-t", extra.pane_id, deadline=deadline),
                                f"close the extra pane {extra.pane_id}",
                            )
                if pane.dead or pane.job != job_id:
                    self._respawn(pane.pane_id, job_id, deadline)
        except _GiveUp:
            pass

    def close(self) -> None:
        """Kill every pane in the caller's session carrying our exact mark, live or dead."""
        deadline = time.monotonic() + self._deadline_seconds
        try:
            caller = self._caller_window(deadline)
            for pane in self._find_ours(caller.window, deadline):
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
        elif result.gone:
            logger.info("progress pane: could not %s (%s)", purpose, result.error)
        else:
            logger.warning("progress pane: could not %s (%s)", purpose, result.error)
        raise _GiveUp

    def _caller_window(self, deadline: float) -> _Caller:
        """The caller's window, zoom, width and working directory; gives up when the caller is
        gone (tmux answers for another pane then)."""
        result = self._check(
            self._run(
                "display-message",
                "-p",
                "-t",
                self._caller,
                "#{pane_id} #{window_id} #{window_zoomed_flag} #{pane_width} #{pane_height}"
                " #{pane_pid}",
                deadline=deadline,
            ),
            f"find pane {self._caller}",
        )
        fields = result.stdout.split()
        if (
            len(fields) != 6
            or fields[0] != self._caller
            or not fields[3].isdigit()
            or not fields[4].isdigit()
        ):
            logger.info("no progress pane: pane %s is gone", self._caller)
            raise _GiveUp
        _, window, zoomed, width, height, pane_pid = fields
        return _Caller(
            window=window,
            zoomed=zoomed == "1",
            width=int(width),
            height=int(height),
            cwd=_working_directory(pane_pid),
        )

    def _find_ours(self, window: str, deadline: float) -> list[_OurPane]:
        """The panes of the window's session carrying our mark, live ones first. A dead one
        (remain-on-exit kept it after the viewer exited) is still ours to respawn or kill."""
        result = self._check(
            self._run(
                "list-panes",
                "-s",
                "-t",
                window,
                "-F",
                f"#{{pane_id}} #{{window_id}} #{{pane_dead}} #{{{PANE_MARK}}} #{{{JOB_MARK}}}",
                deadline=deadline,
            ),
            f"list the panes of the session of window {window}",
        )
        panes = []
        for line in result.stdout.splitlines():
            fields = line.split(" ", 4)
            if len(fields) == 5 and fields[3] == self._mark and _PANE_ID.fullmatch(fields[0]):
                panes.append(
                    _OurPane(
                        pane_id=fields[0], window=fields[1], dead=fields[2] != "0", job=fields[4]
                    )
                )
        return sorted(panes, key=lambda pane: pane.dead)

    def _require_time_to_answer(self, deadline: float, purpose: str, *, calls: int) -> None:
        """Give up unless tmux has its full per-call timeout left for each of `calls`: a split
        that times out may still act, and a pane we cannot mark must still be killed."""
        if deadline - time.monotonic() < calls * self._tmux.timeout:
            logger.warning("progress pane: too little time left to %s", purpose)
            raise _GiveUp

    def _split(self, job_id: str, caller: _Caller, deadline: float) -> None:
        # The split, the marks, and killing the pane if the marks fail.
        self._require_time_to_answer(deadline, "open the pane", calls=3)
        side = max(MIN_WIDTH, round(caller.width * PANE_SHARE))
        if caller.width - side - 1 >= CALLER_MIN_WIDTH:
            size = ["-h", "-l", str(side)]
        else:
            rows = max(MIN_HEIGHT, round(caller.height * PANE_HEIGHT_SHARE))
            if caller.height - rows - 1 < CALLER_MIN_HEIGHT:
                logger.info(
                    "no progress pane: pane %s is too small (%d rows) to give the view %d rows",
                    self._caller,
                    caller.height,
                    rows,
                )
                raise _GiveUp
            size = ["-v", "-l", str(rows)]
        directory = ["-c", caller.cwd.replace("#", "##")] if caller.cwd is not None else []
        result = self._run(
            *("split-window", *size, "-d", "-P", "-F", "#{pane_id}"),
            *("-t", self._caller, *directory),
            *self._command(job_id),
            deadline=deadline,
        )
        if result.timed_out:
            logger.warning("progress pane: tmux did not answer a split; a pane may have opened")
            raise _GiveUp
        pane = self._check(result, "open the pane").stdout.strip()
        if not _PANE_ID.fullmatch(pane):
            logger.warning("progress pane: tmux printed no usable pane id for the split (%r)", pane)
            raise _GiveUp
        try:
            self._set_marks(pane, job_id, deadline, mark_owner=True)
        except _GiveUp:
            # Unmarked, it could never be found again; we split it a moment ago, so it is ours.
            killed = self._run("kill-pane", "-t", pane, deadline=deadline)
            logger.warning(
                "progress pane: closed the pane %s it could not mark%s",
                pane,
                "" if killed.ok else f", or tried to ({killed.error})",
            )
            raise

    def _respawn(self, pane: str, job_id: str, deadline: float) -> None:
        self._require_time_to_answer(deadline, f"show job {job_id} in pane {pane}", calls=2)
        self._check(
            self._run("respawn-pane", "-k", "-t", pane, *self._command(job_id), deadline=deadline),
            f"show job {job_id} in pane {pane}",
        )
        self._set_marks(pane, job_id, deadline, mark_owner=False)

    def _set_marks(self, pane: str, job_id: str, deadline: float, *, mark_owner: bool) -> None:
        """Mark the pane in one tmux call. remain-on-exit off: a viewer that exits must close
        its pane, even under a global remain-on-exit."""
        marks = [(PANE_MARK, self._mark)] if mark_owner else []
        commands: list[str] = []
        for option, value in [*marks, (JOB_MARK, job_id), ("remain-on-exit", "off")]:
            commands += [*([";"] if commands else []), "set-option", "-p", "-t", pane]
            commands += [option, value]
        self._check(self._run(*commands, deadline=deadline), f"mark pane {pane}")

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
