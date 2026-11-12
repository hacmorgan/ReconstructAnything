"""A private tmux server for pane tests, and a guard that keeps every test off the user's server.

The developer's own tmux server runs on the machines these tests run on. Every command here goes
through `env -u TMUX -u TMUX_PANE tmux -L ra-test-<uuid> -f /dev/null`, and teardown kills only
that server. The suite-wide guards in tests/conftest.py fail a test whose `Tmux` could reach any
other server; the `ra-test-` prefix here is what they accept.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest
from private_tmux import PRIVATE_TMUX_PREFIX

from reconstruct_anything.watch.tmux import Tmux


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
        fields = (
            "pane_id",
            "window_id",
            "pane_width",
            "pane_left",
            "pane_top",
            "pane_active",
            "pane_dead",
            "pane_pid",
            "pane_start_command",
            "pane_current_path",
        )
        marks = ("@reconstruct-anything-pane", "@reconstruct-anything-job")
        fmt = "\t".join(f"#{{{f}}}" for f in (*fields, *marks))
        out = self("list-panes", "-s", "-t", self.caller, "-F", fmt)
        names = (*fields, *marks)
        return [dict(zip(names, line.split("\t"), strict=True)) for line in out.splitlines()]


@pytest.fixture
def tmux_server(request: pytest.FixtureRequest, tmp_path: Path):
    """A private server with one session; parametrize indirectly with (columns, rows) to size
    it (default 200x50)."""
    if shutil.which("tmux") is None:
        pytest.skip("tmux is not installed")
    columns, rows = getattr(request, "param", (200, 50))
    name = f"{PRIVATE_TMUX_PREFIX}{uuid.uuid4().hex[:12]}"
    # A '#' in the caller's directory checks it reaches split-window -c undoubled.
    cwd = tmp_path / "caller#dir"
    cwd.mkdir()
    base = ["tmux", "-L", name, "-f", "/dev/null"]
    subprocess.run(
        [*base, "new-session", "-d", "-x", str(columns), "-y", str(rows), "-c", str(cwd)]
        + ["sleep", "3600"],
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
