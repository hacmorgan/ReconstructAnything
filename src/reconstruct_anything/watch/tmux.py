"""One tmux server, asked one command at a time, never hanging and never raising.

Every call runs under the caller's deadline as well as its own timeout: a wedged tmux server must
not hang the MCP server. A failure is reported, not raised, and sorted into "gone" (the pane or the
server does not exist, so a fresh pane may be opened) and "timed out" (tmux did not say, so
nothing may be assumed).
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass

# What tmux says when the target or the whole server is not there. A refused or missing socket
# means no server; other connect errors (access denied) do not.
_GONE_MESSAGES = ("can't find pane", "can't find window", "no server running")
_CONNECT_FAILURE = "error connecting to"
_NO_SERVER_CONNECT_ERRORS = ("(No such file or directory)", "(Connection refused)")


@dataclass(frozen=True)
class TmuxResult:
    ok: bool
    stdout: str = ""
    gone: bool = False
    timed_out: bool = False
    error: str = ""


def _reports_gone(stderr: str) -> bool:
    if any(message in stderr for message in _GONE_MESSAGES):
        return True
    return _CONNECT_FAILURE in stderr and any(e in stderr for e in _NO_SERVER_CONNECT_ERRORS)


@dataclass(frozen=True)
class Tmux:
    socket: str | None = None
    server_args: tuple[str, ...] = ()
    timeout: float = 2.0
    executable: str = "tmux"

    def argv(self, *args: str) -> list[str]:
        socket = ("-S", self.socket) if self.socket else ()
        return [self.executable, *socket, *self.server_args, *args]

    def run(self, *args: str, deadline: float) -> TmuxResult:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return TmuxResult(ok=False, timed_out=True, error="deadline passed before asking")
        timeout = min(self.timeout, remaining)
        # The server is named on the command line; an inherited $TMUX must not pick another.
        env = {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE")}
        try:
            result = subprocess.run(
                self.argv(*args),
                capture_output=True,
                text=True,
                errors="surrogateescape",
                stdin=subprocess.DEVNULL,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return TmuxResult(ok=False, timed_out=True, error=f"no answer within {timeout:.3g}s")
        except OSError as error:
            return TmuxResult(ok=False, error=str(error) or type(error).__name__)
        if result.returncode != 0:
            stderr = result.stderr.strip() or f"exit {result.returncode}"
            return TmuxResult(
                ok=False, stdout=result.stdout, gone=_reports_gone(stderr), error=stderr
            )
        return TmuxResult(ok=True, stdout=result.stdout)
