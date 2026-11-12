"""Settings of the config file beyond `[storage]`: `[progress_pane] enabled` (default true)
turns off the tmux pane the MCP server opens beside the agent to show a job's progress."""

import tomllib
from pathlib import Path

from .storage.policy import DEFAULT_CONFIG_PATH


def load_pane_enabled(path: Path | None = None) -> bool:
    """Whether the progress pane may open; a missing default file means yes, an explicit path
    must exist (as for `load_policy`)."""
    if path is None:
        try:
            text = DEFAULT_CONFIG_PATH.expanduser().read_text(encoding="utf-8")
        except FileNotFoundError:
            return True
    else:
        text = path.expanduser().read_text(encoding="utf-8")
    enabled = tomllib.loads(text).get("progress_pane", {}).get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"[progress_pane] enabled must be true or false, not {enabled!r}")
    return enabled
