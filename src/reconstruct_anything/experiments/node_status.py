"""Reading and cleaning the engine's per-node folders in a job cache (Spike 2).

Each node writes `<cache>/<nodeType>/<uid>/` with, per chunk, a status, a log and statistics:
`status`, `log`, `statistics` for a single-chunk node, `<i>.status`, `<i>.log`,
`<i>.statistics` for a chunked one. Status values: NONE, SUBMITTED, RUNNING, ERROR, STOPPED,
KILLED, SUCCESS.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..engine.pipeline_config import PipelineConfiguration
from ..engine.stages import NODES, Link

SUCCESS = "SUCCESS"
FAILED_STATES = frozenset({"ERROR", "STOPPED", "KILLED"})
# Left by an engine that died; `meshroom_compute` refuses to start while a node it would
# compute shows them.
LIVE_STATES = frozenset({"SUBMITTED", "RUNNING"})

LOG_TAIL_LINES = 40
EXCERPT_LINES = 15


def chunk_files(folder: Path, suffix: str) -> list[Path]:
    """Each chunk's `<suffix>` file: `<suffix>` alone, or `<i>.<suffix>`, by chunk number."""
    if not folder.is_dir():
        return []
    pattern = re.compile(rf"(\d+)\.{re.escape(suffix)}")
    numbered = []
    single = []
    for path in folder.iterdir():
        if path.name == suffix:
            single.append(path)
        elif match := pattern.fullmatch(path.name):
            numbered.append((int(match[1]), path))
    return [p for _, p in sorted(numbered)] + single


@dataclass(frozen=True)
class NodeStatus:
    name: str
    node_type: str
    folder: Path
    state: str
    chunks: tuple[Mapping[str, Any], ...]

    @property
    def live(self) -> bool:
        """Any chunk SUBMITTED or RUNNING."""
        return any(c.get("status") in LIVE_STATES for c in self.chunks)

    @property
    def start(self) -> str | None:
        starts = sorted(s for c in self.chunks if (s := c.get("startDateTime")))
        return starts[0] if starts else None

    @property
    def elapsed_seconds(self) -> float:
        return float(sum(c.get("elapsedTime") or 0.0 for c in self.chunks))

    @property
    def return_code(self) -> int | None:
        codes = [c.get("returnCode") for c in self.chunks if c.get("returnCode") is not None]
        failed = [c for c in codes if c != 0]
        return (failed or codes or [None])[0]

    def log_tail(self, lines: int = LOG_TAIL_LINES) -> str:
        """The log tail of the chunk that failed or is running, else of the last chunk."""
        logs = {p.name.removesuffix("log"): p for p in chunk_files(self.folder, "log")}
        chosen = None
        for status_file in chunk_files(self.folder, "status"):
            try:
                state = json.loads(status_file.read_text()).get("status")
            except (OSError, ValueError):
                continue
            if state in FAILED_STATES or state == "RUNNING":
                chosen = logs.get(status_file.name.removesuffix("status"))
                break
        if chosen is None and logs:
            chosen = list(logs.values())[-1]
        return tail(chosen, lines) if chosen else ""


def node_status(name: str, node_type: str, folder: Path) -> NodeStatus:
    chunks = []
    for path in chunk_files(folder, "status"):
        try:
            chunks.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            # Written in place by the engine; a half-written file reads as not started yet.
            chunks.append({"status": "NONE"})
    states = {c.get("status") for c in chunks}
    if not chunks:
        state = "NONE"
    elif states & FAILED_STATES:
        state = next(s for s in ("ERROR", "KILLED", "STOPPED") if s in states)
    elif "RUNNING" in states:
        state = "RUNNING"
    elif "SUBMITTED" in states:
        state = "SUBMITTED"
    elif states == {SUCCESS}:
        state = SUCCESS
    else:
        state = "NONE"
    return NodeStatus(name, node_type, folder, state, tuple(chunks))


def _node_folders(cache_dir: Path) -> Iterable[tuple[str, Path]]:
    if not cache_dir.is_dir():
        return
    for type_dir in sorted(p for p in cache_dir.iterdir() if p.is_dir() and not p.is_symlink()):
        for folder in sorted(p for p in type_dir.iterdir() if p.is_dir() and not p.is_symlink()):
            yield type_dir.name, folder


def remove_node_folder(folder: Path, cache_dir: Path) -> bool:
    """Delete a node folder, only if it really is `<cache_dir>/<type>/<uid>`."""
    real, cache = folder.resolve(), cache_dir.resolve()
    if real.parent.parent != cache or folder.is_symlink() or not real.is_dir():
        return False
    shutil.rmtree(real, ignore_errors=True)
    return True


def clean_stale_nodes(cache_dir: Path) -> list[Path]:
    """Delete node folders where any chunk is SUBMITTED or RUNNING.

    Only call while holding the job's run lock: then no engine is running, so such a status was
    left by one that died, and the folder may hold partial outputs.
    """
    return _clean(cache_dir, lambda s: s.live)


def clean_unfinished_nodes(cache_dir: Path) -> list[Path]:
    """Delete every node folder that is not SUCCESS in all its chunks.

    Under the run lock no engine runs, so these are leftovers (failed, cancelled, stale); the
    engine would recompute them anyway, over whatever partial files they hold. A failed run's
    log tail is kept in its ledgered failure.
    """
    return _clean(cache_dir, lambda s: s.state != SUCCESS)


def _clean(cache_dir: Path, doomed: Callable[[NodeStatus], bool]) -> list[Path]:
    removed = []
    for node_type, folder in _node_folders(cache_dir):
        if doomed(node_status(folder.name, node_type, folder)) and remove_node_folder(
            folder, cache_dir
        ):
            removed.append(folder)
    return removed


@dataclass(frozen=True)
class CachedNode:
    node_type: str
    uid: str
    folder: Path


def successful_cache_nodes(cache_dir: Path) -> tuple[CachedNode, ...]:
    """Every node folder in a job cache (`<type>/<uid>`) whose status is SUCCESS."""
    return tuple(
        CachedNode(node_type, folder.name, folder)
        for node_type, folder in _node_folders(cache_dir)
        if node_status(folder.name, node_type, folder).state == SUCCESS
    )


def cached_fingerprints(
    configuration: PipelineConfiguration, folders: Mapping[str, Path]
) -> frozenset[str]:
    """The configuration's node fingerprints whose cache folder holds a SUCCESS status.

    `folders` is the engine's `{node name: cache folder}` (`ResolvedGraph.folders`, from
    `prepare_project` or `resolve_graph`): the nodes a run of it would reuse.
    """
    return frozenset(
        fingerprint
        for name, fingerprint in configuration.node_fingerprints
        if name in folders and node_status(name, NODES[name].type, folders[name]).state == SUCCESS
    )


def upstream(name: str, present: Iterable[str]) -> tuple[str, ...]:
    """The nodes among `present` that `name` reads from."""
    present = set(present)
    found: list[str] = []
    for target in NODES[name].links.values():
        links: Iterable[Link] = target if isinstance(target, tuple) else (target,)
        found.extend(link.node for link in links if link.node in present)
    return tuple(dict.fromkeys(found))


def stage_leaves(nodes: Sequence[str]) -> tuple[str, ...]:
    """The nodes of a graph no other node in it reads from, in pipeline order."""
    read = {u for n in nodes for u in upstream(n, nodes)}
    return tuple(n for n in nodes if n not in read)


def nodes_to_process(
    nodes: Sequence[str], start: Sequence[str], succeeded: Callable[[str], bool]
) -> tuple[str, ...]:
    """What the engine will compute, in pipeline order: its `dfsToProcess`.

    Walk upstream from `start` (the `--toNode` node, or every leaf), stopping each branch at a
    node that is SUCCESS. A non-SUCCESS node behind a SUCCESS one is never reached, so it is
    not computed (Meshroom `graph.py`, `dfsToProcess`).
    """
    reached: set[str] = set()
    stack = list(start)
    while stack:
        name = stack.pop()
        if name in reached or succeeded(name):
            continue
        reached.add(name)
        stack.extend(upstream(name, nodes))
    return tuple(n for n in nodes if n in reached)


def tail(path: Path, lines: int) -> str:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 64 * 1024))
            data = f.read()
    except OSError:
        return ""
    return "\n".join(data.decode("utf-8", "replace").splitlines()[-lines:])


def folder_bytes(folder: Path) -> int:
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            with contextlib.suppress(OSError):
                total += os.lstat(os.path.join(root, name)).st_blocks * 512
    return total


def peak_vram_bytes(status: NodeStatus, baseline_bytes: int | None = None) -> int | None:
    """A node's peak GPU memory above the pre-run baseline, from the engine's 10 s statistics.

    The engine samples the whole device, desktop included. Without a baseline the node's first
    sample stands in for it. A node shorter than one interval may show no rise.
    """
    peak = None
    for path in chunk_files(status.folder, "statistics"):
        try:
            curves = json.loads(path.read_text())["computer"]["curves"]
            used = [int(float(v)) for v in curves.get("gpuMemoryUsed", ())]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if used:
            base = used[0] * 2**20 if baseline_bytes is None else baseline_bytes
            rise = max(0, max(used) * 2**20 - base)
            peak = rise if peak is None else max(peak, rise)
    return peak
