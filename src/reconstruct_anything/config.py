"""Settings of the config file beyond `[storage]`:

- `[progress_pane] enabled` (default true) turns off the tmux pane the MCP server opens beside
  the agent to show a job's progress.
- `[tuning] ssh_host` (default this machine's hostname) is the host the tuning session's
  `ssh -L` command names, as the user's laptop reaches this machine.
"""

import socket
import tomllib
from pathlib import Path

from .storage.policy import DEFAULT_CONFIG_PATH


def _load(path: Path | None) -> dict:
    """The config file's tables; a missing default file is empty, an explicit path must exist
    (as for `load_policy`)."""
    if path is None:
        try:
            text = DEFAULT_CONFIG_PATH.expanduser().read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
    else:
        text = path.expanduser().read_text(encoding="utf-8")
    return tomllib.loads(text)


def load_pane_enabled(path: Path | None = None) -> bool:
    """Whether the progress pane may open."""
    enabled = _load(path).get("progress_pane", {}).get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"[progress_pane] enabled must be true or false, not {enabled!r}")
    return enabled


def load_tuning_ssh_host(path: Path | None = None) -> str:
    host = _load(path).get("tuning", {}).get("ssh_host")
    if host is None:
        return socket.gethostname()
    if not isinstance(host, str) or not host.strip():
        raise ValueError(f"[tuning] ssh_host must be a host name, not {host!r}")
    return host
