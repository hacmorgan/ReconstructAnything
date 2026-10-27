"""The only module that runs Meshroom's own Python code: graph loading and cache-folder resolution.

A node's cache folder is `<cache>/<nodeType>/<uid>`, where the uid hashes the node's invalidating
inputs as Python `str()` values and upstream uids (Spike 2). Re-implementing that would mean
reproducing the engine's value coercion and per-attribute rules, so instead the graph is loaded
with the graph code of the matching Meshroom source tag, against the installed engine's node
definitions. A wrong uid would still fail safe: the engine compares stored uids on load.

The source tag is imported in a child process (`python -m reconstruct_anything.engine.meshroom_api`)
so its `sys.path`, environment, logging and plugin registry never leak into the caller.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ENGINE_ROOT = Path.home() / "opt" / "meshroom-2025.1.0"
DEFAULT_SOURCE_TAG = Path.home() / "opt" / "meshroom-src-2025.1.0"
ENGINE_ROOT_ENV = "RA_MESHROOM_ROOT"
SOURCE_TAG_ENV = "RA_MESHROOM_SRC"
_MODULE = "reconstruct_anything.engine.meshroom_api"
_ISSUE = re.compile(r"Compatibility issue detected for node '([^']+)': (\w+)")


class MeshroomError(RuntimeError):
    """The Meshroom source tag could not be loaded or did not finish resolving the graph."""


class IncompatibleGraphError(ValueError):
    """The engine does not accept some nodes as written; `issues` maps node name to issue."""

    def __init__(self, issues: Mapping[str, str]) -> None:
        self.issues = dict(issues)
        listed = ", ".join(f"{name} ({issue})" for name, issue in sorted(self.issues.items()))
        super().__init__(
            f"The engine does not accept these nodes as written: {listed}. A DescriptionConflict "
            "usually means an invalid value or an incomplete group; a VersionConflict a node "
            "version the installed engine does not have."
        )


@dataclass(frozen=True)
class MeshroomInstall:
    """Where the installed engine and its matching source tag live."""

    engine_root: Path = DEFAULT_ENGINE_ROOT
    source_tag: Path = DEFAULT_SOURCE_TAG

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> MeshroomInstall:
        env = os.environ if environ is None else environ
        return cls(
            engine_root=Path(env.get(ENGINE_ROOT_ENV, DEFAULT_ENGINE_ROOT)).expanduser(),
            source_tag=Path(env.get(SOURCE_TAG_ENV, DEFAULT_SOURCE_TAG)).expanduser(),
        )

    @property
    def nodes_path(self) -> Path:
        return self.engine_root / "aliceVision" / "share" / "meshroom"

    def missing(self) -> list[str]:
        problems = []
        if not (self.source_tag / "meshroom" / "core" / "graph.py").is_file():
            problems.append(f"no Meshroom source tag at {self.source_tag}")
        if not self.nodes_path.is_dir():
            problems.append(f"no engine node definitions at {self.nodes_path}")
        return problems


@dataclass(frozen=True)
class ResolvedGraph:
    """Each node's uid and cache folder, in graph order, as the engine computes them."""

    uids: Mapping[str, str]
    folders: Mapping[str, Path]
    # Loader warnings other than compatibility issues (which raise instead).
    warnings: tuple[str, ...] = field(default=())


Run = Callable[..., subprocess.CompletedProcess[str]]


def resolve_graph(
    graph_file: Path,
    project_file: Path,
    cache_dir: Path,
    install: MeshroomInstall | None = None,
    *,
    run: Run = subprocess.run,
    timeout: float = 300.0,
) -> ResolvedGraph:
    """Load `graph_file`, save the full project to `project_file`, return node folders.

    Raises IncompatibleGraphError if any node is a CompatibilityNode or the loader reported a
    compatibility issue: in a template the engine silently "upgrades" such a node, dropping
    values it does not accept, so an accepted node with a lost override would otherwise pass.
    """
    install = install or MeshroomInstall.from_env()
    missing = install.missing()
    if missing:
        raise MeshroomError("; ".join(missing))
    request = {
        "graph": str(graph_file),
        "project": str(project_file),
        "cache": str(cache_dir),
        "source_tag": str(install.source_tag),
    }
    env = {**os.environ, "MESHROOM_NODES_PATH": str(install.nodes_path)}
    try:
        completed = run(
            [sys.executable, "-m", _MODULE],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise MeshroomError(f"resolving {graph_file} took longer than {timeout} s") from None
    if completed.returncode != 0:
        tail = "\n".join(completed.stderr.strip().splitlines()[-20:])
        raise MeshroomError(f"resolving {graph_file} failed ({completed.returncode}):\n{tail}")
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as err:
        raise MeshroomError(
            f"resolving {graph_file} gave an unreadable reply ({err}): {completed.stdout[:200]!r}"
        ) from None
    if result["issues"]:
        raise IncompatibleGraphError(result["issues"])
    return ResolvedGraph(
        uids={name: node["uid"] for name, node in result["nodes"].items()},
        folders={name: Path(node["folder"]) for name, node in result["nodes"].items()},
        warnings=tuple(result["warnings"]),
    )


def install_py312_shims() -> None:
    """Stand in for modules the Meshroom source imports but Python 3.12 lacks.

    `strtobool` must behave exactly like the real one: BoolParam values pass through it, and a
    value converted differently would change the node uid.
    """
    try:
        import psutil  # noqa: F401
    except ImportError:
        sys.modules["psutil"] = types.ModuleType("psutil")
    try:
        import distutils.util  # noqa: F401
    except ImportError:
        distutils = types.ModuleType("distutils")
        util = types.ModuleType("distutils.util")
        util.strtobool = strtobool  # type: ignore[attr-defined]
        dir_util = types.ModuleType("distutils.dir_util")
        distutils.util = util  # type: ignore[attr-defined]
        distutils.dir_util = dir_util  # type: ignore[attr-defined]
        sys.modules["distutils"] = distutils
        sys.modules["distutils.util"] = util
        sys.modules["distutils.dir_util"] = dir_util


def strtobool(value: str) -> int:
    lowered = str(value).lower()
    if lowered in ("y", "yes", "t", "true", "on", "1"):
        return 1
    if lowered in ("n", "no", "f", "false", "off", "0"):
        return 0
    raise ValueError(f"invalid truth value {value!r}")


class _Collector(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _resolve_in_process(request: Mapping[str, Any]) -> dict[str, Any]:
    install_py312_shims()
    sys.path.insert(0, request["source_tag"])
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    collector = _Collector()
    root.addHandler(collector)

    import meshroom
    import meshroom.core
    import meshroom.core.graph
    from meshroom.core.node import CompatibilityNode

    meshroom.setupEnvironment()
    meshroom.core.initPlugins()
    meshroom.core.initNodes()
    collector.messages.clear()

    graph = meshroom.core.graph.loadGraph(request["graph"])
    issues = {}
    for message in collector.messages:
        match = _ISSUE.search(message)
        if match:
            issues[match[1]] = match[2]
    for node in graph.nodes:
        if isinstance(node, CompatibilityNode):
            issues[node.name] = node.issue.name
    if issues:
        return {"nodes": {}, "issues": issues, "warnings": collector.messages}

    project = Path(request["project"])
    fd, tmp = tempfile.mkstemp(dir=project.parent, prefix=f".{project.name}.", suffix=".tmp")
    os.close(fd)
    try:
        graph.save(tmp)
        os.replace(tmp, project)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    # Saving to a new path resets cacheDir to <project dir>/MeshroomCache, so set it afterwards.
    graph.cacheDir = request["cache"]
    graph.update()
    nodes = {n.name: {"uid": n._uid, "folder": n.internalFolder} for n in graph.nodes}
    return {"nodes": nodes, "issues": {}, "warnings": collector.messages}


def _main() -> None:
    request = json.loads(sys.stdin.read())
    # Anything Meshroom or a native library prints must not corrupt the JSON reply, so fd 1 is
    # pointed at stderr for the work and the reply goes to a saved copy of the real stdout.
    sys.stdout.flush()
    reply = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    result = _resolve_in_process(request)
    reply.write(json.dumps(result))
    reply.flush()


if __name__ == "__main__":
    _main()
