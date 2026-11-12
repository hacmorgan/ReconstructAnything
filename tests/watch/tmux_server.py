"""A private tmux server for pane tests, and a guard that keeps every test off the user's server.

The developer's own tmux server runs on the machines these tests run on. Every command here goes
through `env -u TMUX -u TMUX_PANE tmux -L ra-test-<uuid> -f /dev/null`, and teardown kills only
that server. `guard_tmux` fails a test whose `Tmux` could reach any other server.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest

from reconstruct_anything.watch.tmux import Tmux

PRIVATE_PREFIX = "ra-test-"


def _private_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in ("TMUX", "TMUX_PANE")}


@dataclass(frozen=True)
class TmuxServer:
    name: str
    socket: str
    caller: str
    cwd: Path

    def __call__(self, *args: str) -> str:
        """Run a tmux command on the private server; its stdout without its trailing newline."""
        result = subprocess.run(
            ["tmux", "-L", self.name, *args],
            env=_private_env(),
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return result.stdout.rstrip("\n")

    def tmux(self, **kwargs) -> Tmux:
        return Tmux(socket=None, server_args=("-L", self.name), **kwargs)

    def panes(self) -> list[dict[str, str]]:
        fields = ("pane_id", "pane_active", "pane_pid", "pane_start_command", "pane_current_path")
        marks = ("@reconstruct-anything-pane", "@reconstruct-anything-job")
        fmt = "\t".join(f"#{{{f}}}" for f in (*fields, *marks))
        out = self("list-panes", "-t", self.caller, "-F", fmt)
        names = (*fields, *marks)
        return [dict(zip(names, line.split("\t"), strict=True)) for line in out.splitlines()]


@pytest.fixture
def tmux_server(tmp_path: Path):
    if shutil.which("tmux") is None:
        pytest.skip("tmux is not installed")
    name = f"{PRIVATE_PREFIX}{uuid.uuid4().hex[:12]}"
    # A '#' in the caller's directory checks it reaches split-window -c undoubled.
    cwd = tmp_path / "caller#dir"
    cwd.mkdir()
    base = ["tmux", "-L", name, "-f", "/dev/null"]
    subprocess.run(
        [*base, "new-session", "-d", "-x", "200", "-y", "50", "-c", str(cwd), "sleep", "3600"],
        env=_private_env(),
        check=True,
        timeout=10,
    )
    socket = ""
    try:
        server = TmuxServer(name=name, socket="", caller="", cwd=cwd)
        socket = server("display-message", "-p", "#{socket_path}")
        caller = server("display-message", "-p", "#{pane_id}")
        yield TmuxServer(name=name, socket=socket, caller=caller, cwd=cwd)
    finally:
        subprocess.run(
            ["tmux", "-L", name, "kill-server"], env=_private_env(), capture_output=True, timeout=10
        )
        # kill-server leaves the socket file behind.
        if Path(socket).name == name:
            Path(socket).unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def guard_tmux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Fail loudly if a test's Tmux names neither a private `-L ra-test-*` server nor a socket
    under the test's tmp dir or named `ra-test-*`."""
    original = Tmux.run

    def guarded(self: Tmux, *args: str, deadline: float):
        private_name = (
            len(self.server_args) == 2
            and self.server_args[0] == "-L"
            and self.server_args[1].startswith(PRIVATE_PREFIX)
        )
        private_socket = self.socket is not None and (
            Path(self.socket).name.startswith(PRIVATE_PREFIX)
            or Path(self.socket).is_relative_to(tmp_path)
        )
        if not (private_name or private_socket):
            pytest.fail(f"a test's Tmux could reach a real tmux server: {self!r}")
        return original(self, *args, deadline=deadline)

    monkeypatch.setattr(Tmux, "run", guarded)
