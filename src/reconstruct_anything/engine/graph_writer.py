"""Writes a Pipeline Configuration as a template-style Meshroom graph (`.mg`), and resolves it.

The template holds only links, the pipeline's wired inputs and non-default settings; the engine
fills every other default on load (Spike 2). Two details keep the loader quiet and the values
intact:

- `header.template` is true, so inputs may be partial, and `nodesVersions` pins the catalogue's
  node versions. Only a different major version is a VersionConflict; a minor difference loads
  as the installed version without notice, so the catalogue must match the installed engine.
- A group is written whole, with catalogue defaults for its unchanged children, and each
  CameraInit viewpoint carries all seven keys. A partial group loads as a DescriptionConflict
  that the engine "upgrades" with warnings.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .._files import write_atomic
from .catalogue import Catalogue, load_catalogue
from .fingerprint import non_default, plain_value, wired_values
from .meshroom_api import MeshroomInstall, ResolvedGraph, resolve_graph
from .pipeline_config import PipelineConfiguration
from .stages import NODES, VIEWPOINTS, nodes_for

FILE_VERSION = "2.0"
_GROUP = "GroupAttribute"
_LIST = "ListAttribute"


class GraphWriterError(ValueError):
    """The configuration cannot be written for this engine, or resolves to other nodes."""


def viewpoint(path: str) -> dict[str, Any]:
    """A CameraInit view left for aliceVision_cameraInit to fill (ids and metadata).

    Not Meshroom's GUI-style `initialize()`, which pre-fills metadata and so gives another
    CameraInit uid for the same images: never mix the two styles in one job.
    """
    return {
        "viewId": -1,
        "poseId": -1,
        "path": path,
        "intrinsicId": -1,
        "rigId": -1,
        "subPoseId": -1,
        "metadata": "",
    }


def build_graph(
    config: PipelineConfiguration, catalogue: Catalogue | None = None
) -> dict[str, Any]:
    catalogue = catalogue or load_catalogue(config.engine_version)
    if catalogue.version != config.engine_version:
        raise GraphWriterError(
            f"configuration is for engine {config.engine_version}, catalogue is {catalogue.version}"
        )
    changed = non_default(((s.path, s.value) for s in config.settings), catalogue)
    mask_folder = config.mask_set.folder if config.mask_set else None
    graph: dict[str, Any] = {}
    for node in nodes_for(config.stage, config.dense_engine):
        inputs: dict[str, Any] = {
            attribute: [t.expression() for t in target]
            if isinstance(target, tuple)
            else target.expression()
            for attribute, target in node.links.items()
        }
        for attribute, value in wired_values(node, config.images, mask_folder).items():
            if (node.name, attribute) == VIEWPOINTS:
                inputs[attribute] = [viewpoint(p) for p in value]
            else:
                inputs[attribute] = plain_value(value)
        for path, value in changed.items():
            node_type, _, rest = path.partition(".")
            if node_type == node.type:
                _set(inputs, catalogue, node_type, rest, plain_value(value))
        graph[node.name] = {
            "nodeType": node.type,
            "position": list(node.position),
            "inputs": inputs,
        }
    used_types = sorted({n.type for n in nodes_for(config.stage, config.dense_engine)})
    return {
        "header": {
            "releaseVersion": config.engine_version,
            "fileVersion": FILE_VERSION,
            "template": True,
            "nodesVersions": {t: catalogue.node(t).version for t in used_types},
        },
        "graph": graph,
    }


def _set(
    inputs: dict[str, Any], catalogue: Catalogue, node_type: str, rest: str, value: Any
) -> None:
    *groups, leaf = rest.split(".")
    target = inputs
    prefix = node_type
    for group in groups:
        prefix = f"{prefix}.{group}"
        if group not in target:
            target[group] = _group_defaults(catalogue, prefix)
        target = target[group]
    target[leaf] = value


def _group_defaults(catalogue: Catalogue, group_path: str) -> dict[str, Any]:
    """Every direct child of a group at its catalogue default, nested groups included."""
    out: dict[str, Any] = {}
    depth = group_path.count(".") + 1
    for param in catalogue.parameters(group_path.split(".", 1)[0]):
        if not param.path.startswith(group_path + ".") or param.path.count(".") != depth:
            continue
        if param.kind == _GROUP:
            out[param.leaf] = _group_defaults(catalogue, param.path)
        elif param.kind == _LIST:
            out[param.leaf] = list(param.default or [])
        else:
            out[param.leaf] = param.default
    return out


def graph_json(config: PipelineConfiguration, catalogue: Catalogue | None = None) -> str:
    return json.dumps(build_graph(config, catalogue), indent=4, ensure_ascii=False) + "\n"


def write_graph(
    config: PipelineConfiguration, path: Path, catalogue: Catalogue | None = None
) -> None:
    write_atomic(path, graph_json(config, catalogue).encode("utf-8"))


@dataclass(frozen=True)
class PreparedProject:
    graph_file: Path
    project_file: Path
    resolved: ResolvedGraph


Resolve = Callable[..., ResolvedGraph]


def prepare_project(
    config: PipelineConfiguration,
    directory: Path,
    cache_dir: Path,
    *,
    install: MeshroomInstall | None = None,
    catalogue: Catalogue | None = None,
    resolve: Resolve = resolve_graph,
) -> PreparedProject:
    """Write `graph.mg`, resolve it to `project.mg` and every node's cache folder.

    `project.mg` is what the runner hands to the engine (on a copy: the engine rewrites the file
    it is given). It does not record the cache folder, so the runner must pass `--cache
    cache_dir` or the engine writes to `<project dir>/MeshroomCache` instead of the resolved
    folders. Raises IncompatibleGraphError if the engine does not accept a node as written.

    An OpenMVS configuration's OpenMVS nodes are not the engine's: their folders are
    `<cache_dir>/<Tool>/<fingerprint>` and are appended after the Meshroom nodes'.
    """
    graph_file = directory / "graph.mg"
    project_file = directory / "project.mg"
    write_graph(config, graph_file, catalogue)
    resolved = resolve(graph_file, project_file, cache_dir, install)
    meshroom = config.meshroom_nodes
    if sorted(resolved.folders) != sorted(meshroom):
        raise GraphWriterError(
            f"the engine resolved nodes {list(resolved.folders)}, expected {list(meshroom)}"
        )
    fingerprints = config.fingerprints_by_node
    # The engine lists nodes by name suffix; keep the configuration's pipeline order.
    in_order = ResolvedGraph(
        uids={
            **{n: resolved.uids[n] for n in meshroom},
            **{n: fingerprints[n] for n in config.openmvs_nodes},
        },
        folders={
            **{n: resolved.folders[n] for n in meshroom},
            **{n: cache_dir / NODES[n].type / fingerprints[n] for n in config.openmvs_nodes},
        },
        warnings=resolved.warnings,
    )
    return PreparedProject(graph_file=graph_file, project_file=project_file, resolved=in_order)
