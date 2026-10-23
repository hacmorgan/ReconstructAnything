"""Spike 2: generate a Meshroom graph, run it headless to StructureFromMotion, report the cache.

The graph is written as minimal `.mg` JSON (only the nodes S1 needs, plus two ConvertSfMFormat
nodes for readable outputs). It is then loaded with Meshroom's own graph code from the matching
source tag, which fills every default and computes each node's uid. That gives every node's
output folder (`<cache>/<nodeType>/<uid>`) before anything runs. The installed engine's
`meshroom_compute` then executes it with `--cache` pointing into the job directory.

See docs/devtools/spikes/2026-10-spike2-graph.md. Standard library plus the Meshroom source tag.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_ENGINE_ROOT = Path.home() / "opt" / "meshroom-2025.1.0"
DEFAULT_MESHROOM_SRC = Path.home() / "opt" / "meshroom-src-2025.1.0"
DEFAULT_WORK_DIR = Path.home() / ".local/share/reconstruct-anything/spikes/spike2/job"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".exr", ".dng", ".cr2", ".nef"}

RELEASE_VERSION = "2025.1.0"
FILE_VERSION = "2.0"
# Versions of the node definitions in the pinned engine (the module `__version__`; see the
# catalogue fixture). The engine upgrades or flags nodes whose version differs from these.
NODE_VERSIONS = {
    "CameraInit": "12.0",
    "FeatureExtraction": "1.3",
    "ImageMatching": "2.0",
    "FeatureMatching": "2.0",
    "StructureFromMotion": "3.3",
    "ConvertSfMFormat": "2.0",
}
FINAL_NODES = ("ConvertSfMFormat_1", "ConvertSfMFormat_2")


@dataclass
class ChunkStatus:
    status: str
    start: str | None
    elapsed: float


def install_py312_shims() -> None:
    """Stand in for modules the Meshroom source imports but Python 3.12 lacks.

    `strtobool` must behave like the real one: BoolParam values pass through it, and a value
    converted differently would change the node uid.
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

        def strtobool(value: str) -> int:
            lowered = str(value).lower()
            if lowered in ("y", "yes", "t", "true", "on", "1"):
                return 1
            if lowered in ("n", "no", "f", "false", "off", "0"):
                return 0
            raise ValueError(f"invalid truth value {value!r}")

        util.strtobool = strtobool  # type: ignore[attr-defined]
        dir_util = types.ModuleType("distutils.dir_util")
        distutils.util = util  # type: ignore[attr-defined]
        distutils.dir_util = dir_util  # type: ignore[attr-defined]
        sys.modules["distutils"] = distutils
        sys.modules["distutils.util"] = util
        sys.modules["distutils.dir_util"] = dir_util


def parse_value(raw: str) -> Any:
    """JSON where possible (`2`, `true`, `[...]`), otherwise the raw string (`high`)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_overrides(items: list[str]) -> dict[str, dict[str, Any]]:
    """`NODE.param=value` -> {node: {param: value}}; NODE is a type or an instance name.

    A nested parameter is written `NODE.group.param=value`.
    """
    overrides: dict[str, dict[str, Any]] = {}
    for item in items:
        target, sep, raw = item.partition("=")
        node, dot, param = target.partition(".")
        if not sep or not dot or not param:
            raise SystemExit(f"bad --override {item!r}: expected NODE.param=value")
        if "_" not in node:
            node = f"{node}_1"
        overrides.setdefault(node, {})[param] = parse_value(raw)
    return overrides


def set_nested(inputs: dict[str, Any], dotted: str, value: Any) -> None:
    """Groups serialize as nested objects in `.mg` inputs, so `a.b=v` becomes {"a": {"b": v}}."""
    *groups, leaf = dotted.split(".")
    target = inputs
    for group in groups:
        target = target.setdefault(group, {})
    target[leaf] = value


def find_images(dataset: Path) -> list[Path]:
    images = sorted(p for p in dataset.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise SystemExit(f"no images in {dataset}")
    return images


def viewpoint(image: Path) -> dict[str, Any]:
    """A CameraInit view left for aliceVision_cameraInit to fill (ids from the image, metadata).

    Every key must be present: list elements are group values, which only match their
    description when complete; a partial one is reported as a compatibility issue.
    """
    return {
        "viewId": -1,
        "poseId": -1,
        "path": str(image),
        "intrinsicId": -1,
        "rigId": -1,
        "subPoseId": -1,
        "metadata": "",
    }


def build_graph(images: list[Path], overrides: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The minimal `.mg`: links and non-default values only; the engine fills the rest."""
    nodes: dict[str, dict[str, Any]] = {
        "CameraInit_1": {
            "nodeType": "CameraInit",
            "inputs": {"viewpoints": [viewpoint(p) for p in images]},
        },
        "FeatureExtraction_1": {
            "nodeType": "FeatureExtraction",
            "inputs": {"input": "{CameraInit_1.output}"},
        },
        "ImageMatching_1": {
            "nodeType": "ImageMatching",
            "inputs": {
                "input": "{FeatureExtraction_1.input}",
                "featuresFolders": ["{FeatureExtraction_1.output}"],
            },
        },
        "FeatureMatching_1": {
            "nodeType": "FeatureMatching",
            "inputs": {
                "input": "{ImageMatching_1.input}",
                "featuresFolders": "{ImageMatching_1.featuresFolders}",
                "imagePairsList": "{ImageMatching_1.output}",
                "describerTypes": "{FeatureExtraction_1.describerTypes}",
            },
        },
        "StructureFromMotion_1": {
            "nodeType": "StructureFromMotion",
            "inputs": {
                "input": "{FeatureMatching_1.input}",
                "featuresFolders": "{FeatureMatching_1.featuresFolders}",
                "matchesFolders": ["{FeatureMatching_1.output}"],
                "describerTypes": "{FeatureMatching_1.describerTypes}",
            },
        },
        "ConvertSfMFormat_1": {
            "nodeType": "ConvertSfMFormat",
            "inputs": {
                "input": "{StructureFromMotion_1.output}",
                "describerTypes": "{StructureFromMotion_1.describerTypes}",
                "fileExt": "json",
            },
        },
        "ConvertSfMFormat_2": {
            "nodeType": "ConvertSfMFormat",
            "inputs": {
                "input": "{StructureFromMotion_1.output}",
                "describerTypes": "{StructureFromMotion_1.describerTypes}",
                "fileExt": "ply",
            },
        },
    }
    positions = [[0, 0], [200, 0], [400, 0], [600, 0], [800, 0], [1000, 0], [1000, 160]]
    for name, position in zip(nodes, positions, strict=True):
        nodes[name]["position"] = position
    for name, params in overrides.items():
        if name not in nodes:
            raise SystemExit(f"--override names unknown node {name!r}; nodes: {', '.join(nodes)}")
        for param, value in params.items():
            set_nested(nodes[name]["inputs"], param, value)
    used_types = sorted({n["nodeType"] for n in nodes.values()})
    return {
        "header": {
            "releaseVersion": RELEASE_VERSION,
            "fileVersion": FILE_VERSION,
            # Template mode lets inputs list only non-default values; without it the loader
            # demands every attribute and auto-upgrades each node with a DescriptionConflict.
            "template": True,
            "nodesVersions": {t: NODE_VERSIONS[t] for t in used_types},
        },
        "graph": nodes,
    }


def resolve_graph(
    graph_file: Path, project_file: Path, engine_root: Path, meshroom_src: Path, cache: Path
) -> dict[str, Path]:
    """Load `graph_file` with Meshroom's graph code, save the full project, return node folders.

    The saved project holds every node's uid; the engine recomputes them on load and turns any
    node whose stored uid differs into a non-computable CompatibilityNode, so a wrong uid fails
    loudly instead of silently writing elsewhere.
    """
    install_py312_shims()
    os.environ["MESHROOM_NODES_PATH"] = str(engine_root / "aliceVision/share/meshroom")
    sys.path.insert(0, str(meshroom_src))
    import meshroom
    import meshroom.core
    import meshroom.core.graph

    meshroom.setupEnvironment()
    logging.getLogger().setLevel(logging.WARNING)
    meshroom.core.initPlugins()
    meshroom.core.initNodes()
    graph = meshroom.core.graph.loadGraph(str(graph_file))
    incompatible = [n.name for n in graph.nodes if type(n).__name__ != "Node"]
    if incompatible:
        raise SystemExit(f"engine does not accept nodes as written: {incompatible}")
    graph.save(str(project_file))
    # Saving to a new path resets cacheDir to <project dir>/MeshroomCache, so set it afterwards.
    graph.cacheDir = str(cache)
    graph.update()
    return {n.name: Path(n.internalFolder) for n in graph.nodes}


def read_chunks(folder: Path) -> list[ChunkStatus]:
    """One `status` file for single-chunk nodes, `<i>.status` per chunk for parallel ones."""
    files = sorted(folder.glob("*status")) if folder.is_dir() else []
    chunks = []
    for path in files:
        data = json.loads(path.read_text())
        chunks.append(
            ChunkStatus(
                status=data.get("status", "NONE"),
                start=data.get("startDateTime"),
                elapsed=float(data.get("elapsedTime") or 0.0),
            )
        )
    return chunks


def node_state(chunks: list[ChunkStatus]) -> str:
    if not chunks:
        return "NONE"
    states = {c.status for c in chunks}
    for bad in ("ERROR", "KILLED", "STOPPED", "RUNNING", "SUBMITTED"):
        if bad in states:
            return bad
    return "SUCCESS" if states == {"SUCCESS"} else "/".join(sorted(states))


def others_busy() -> list[str]:
    """Other AliceVision / Meshroom compute processes on this host (we never touch them)."""
    out = subprocess.run(
        ["pgrep", "-af", "aliceVision_|meshroom_compute"], capture_output=True, text=True
    ).stdout
    return [line for line in out.splitlines() if "pgrep" not in line]


def export_fixture(
    out: Path, graph_file: Path, folders: dict[str, Path], dataset: Path, cache: Path
) -> None:
    """Copy the S1 outputs into a test fixture, with host paths replaced by placeholders.

    AliceVision writes JSON with escaped slashes (`\\/`), so paths are replaced after parsing,
    not in the raw text. The SfM JSON is re-serialized without indentation to keep it small.
    """

    def scrub(value: Any) -> Any:
        if isinstance(value, str):
            return value.replace(str(cache), "<CACHE>").replace(str(dataset), "<DATASET>")
        if isinstance(value, list):
            return [scrub(v) for v in value]
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items()}
        return value

    def copy_json(source: Path, target: Path) -> None:
        data = scrub(json.loads(source.read_text()))
        target.write_text(json.dumps(data, separators=(",", ":")) + "\n")

    out.mkdir(parents=True, exist_ok=True)
    copy_json(folders["ConvertSfMFormat_1"] / "sfm.json", out / "sfm.json")
    copy_json(folders["StructureFromMotion_1"] / "cameras.sfm", out / "cameras.sfm")
    shutil.copyfile(folders["ConvertSfMFormat_2"] / "sfm.ply", out / "sfm.ply")
    graph = scrub(json.loads(graph_file.read_text()))
    (out / "project.mg").write_text(json.dumps(graph, indent=4) + "\n")
    for path in sorted(out.iterdir()):
        print(f"  {path.name:12} {path.stat().st_size:>9} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True, help="folder of images")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--engine-root", type=Path, default=DEFAULT_ENGINE_ROOT)
    parser.add_argument("--meshroom-src", type=Path, default=DEFAULT_MESHROOM_SRC)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="NODE.param=value",
        help="repeatable; NODE is a node type (first instance) or an instance name",
    )
    parser.add_argument(
        "--to-node", help="stop after this node (default: the whole graph, ending in the converts)"
    )
    parser.add_argument("--no-compute", action="store_true", help="write and resolve only")
    parser.add_argument(
        "--export-fixture", type=Path, help="after a successful run, copy S1 outputs here"
    )
    args = parser.parse_args()

    dataset = args.dataset.expanduser().absolute()
    work = args.work_dir.expanduser().absolute()
    cache = work / "cache"
    work.mkdir(parents=True, exist_ok=True)
    graph_file = work / "graph.mg"
    project_file = work / "project.mg"

    graph = build_graph(find_images(dataset), parse_overrides(args.override))
    graph_file.write_text(json.dumps(graph, indent=4) + "\n")
    engine_root = args.engine_root.expanduser()
    folders = resolve_graph(
        graph_file, project_file, engine_root, args.meshroom_src.expanduser(), cache
    )
    print(f"graph:   {graph_file}\nproject: {project_file}\ncache:   {cache}")
    if args.no_compute:
        for name, folder in folders.items():
            print(f"  {name:24} {folder}")
        return

    busy = others_busy()
    if busy:
        raise SystemExit("another compute is running; not starting:\n  " + "\n  ".join(busy))

    before = {name: read_chunks(folder) for name, folder in folders.items()}
    command = [str(engine_root / "meshroom_compute"), str(project_file)]
    command += ["--cache", str(cache)]
    if args.to_node:
        command += ["--toNode", args.to_node]
    log_path = work / "compute.log"
    print("running: " + " ".join(command) + f"\nlog:     {log_path}")
    started = time.monotonic()
    with log_path.open("w") as log:
        returncode = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    wall = time.monotonic() - started

    print(f"\nexit code {returncode}, wall {wall:.1f} s\n")
    print(f"{'node':24} {'status':9} {'run':8} {'elapsed':>8}  output folder")
    failed = returncode != 0
    for name, folder in folders.items():
        after = read_chunks(folder)
        state = node_state(after)
        was_done = node_state(before[name]) == "SUCCESS"
        unchanged = [c.start for c in before[name]] == [c.start for c in after]
        if state == "SUCCESS":
            run = "cached" if was_done and unchanged else "computed"
        else:
            run = "-"
            failed = failed or state in ("ERROR", "KILLED", "STOPPED")
        elapsed = sum(c.elapsed for c in after)
        print(f"{name:24} {state:9} {run:8} {elapsed:7.1f}s  {folder}")
    if args.export_fixture and not failed:
        print(f"\nfixture: {args.export_fixture}")
        export_fixture(args.export_fixture.expanduser(), graph_file, folders, dataset, cache)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
