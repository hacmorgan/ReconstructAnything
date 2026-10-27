"""Pure-Python fingerprints of a configuration's nodes, standing in for the engine's uids.

The engine's uid (`meshroom/core/node.py` `_computeUid`) hashes each node's enabled,
invalidating attributes and, through links, its upstream uids. A node fingerprint here hashes the
node's type and version, **every** non-default setting except `RESOURCE_PARAMETERS`, its wired
inputs, and its upstream fingerprints.

Hashing more than the engine is deliberate. Several `invalidate: false` settings switch other,
invalidating attributes on or off (`Meshing.densify`, `Meshing.addMaskHelperPoints`,
`Texturing.colorMapping.enable`, ...), and the engine leaves disabled attributes out of its uid,
so changing such a switch changes the uid even though the switch itself is not hashed. Only
parameters known to touch nothing but resources are left out. As a result a fingerprint can
report a node as changed when the engine would reuse it, never the reverse: any error is towards
re-running.

The cache folders themselves always come from the engine (`meshroom_api`).

Stored configurations carry `FINGERPRINT_SCHEME`. Bump it whenever a change here would give a
different fingerprint for the same configuration (what is hashed, `RESOURCE_PARAMETERS`, value
normalisation). Records of an older scheme still load but are unverified, and the runner refuses
them until they are configured again.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .catalogue import Catalogue
from .stages import MASKS_FOLDERS, VIEWPOINTS, Link, NodeSpec, Stage, nodes_for

FINGERPRINT_SCHEME = 1

# Leaf names of parameters that only set CPU threads or GPU count. Each is `invalidate: false`
# and enables nothing, so they are left out of node fingerprints (but kept in the configuration
# fingerprint). Do not add a parameter here without checking it toggles no other attribute.
RESOURCE_PARAMETERS = frozenset({"maxThreads", "nbGPUs"})


def plain_value(value: Any) -> Any:
    """`value` with tuples turned into lists, recursively, as JSON would hold it."""
    if isinstance(value, tuple | list):
        return [plain_value(v) for v in value]
    if isinstance(value, dict):
        return {k: plain_value(v) for k, v in value.items()}
    return value


def is_resource_parameter(path: str, catalogue: Catalogue) -> bool:
    info = catalogue.parameter(path)
    return info.leaf in RESOURCE_PARAMETERS and info.invalidates is False


def non_default(settings: Iterable[tuple[str, Any]], catalogue: Catalogue) -> dict[str, Any]:
    """`{path: value}` for settings that differ from the engine default.

    The engine leaves default values out of a template and hashes them identically, so setting
    a parameter to its default must not change anything downstream.
    """
    return {
        path: value
        for path, value in settings
        if plain_value(value) != catalogue.parameter(path).default
    }


def wired_values(node: NodeSpec, images: Sequence[str], mask_folder: str | None) -> dict[str, Any]:
    """Inputs the pipeline fixes for `node`, other than links."""
    values = dict(node.values)
    if node.name == VIEWPOINTS[0]:
        values[VIEWPOINTS[1]] = tuple(images)
    if node.name == MASKS_FOLDERS[0] and mask_folder is not None:
        values[MASKS_FOLDERS[1]] = (mask_folder,)
    return values


def _sha(data: Any) -> str:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def node_fingerprints(
    stage: Stage,
    settings: Mapping[str, Any],
    images: Sequence[str],
    mask: tuple[str, str] | None,
    catalogue: Catalogue,
) -> tuple[tuple[str, str], ...]:
    """`(node name, fingerprint)` in pipeline order. `mask` is `(folder, content digest)`."""
    changed = non_default(settings.items(), catalogue)
    fingerprints: dict[str, str] = {}
    for node in nodes_for(stage):
        own = {
            path: plain_value(value)
            for path, value in changed.items()
            if path.split(".", 1)[0] == node.type and not is_resource_parameter(path, catalogue)
        }
        links = {
            attribute: [_link(fingerprints, t) for t in target]
            if isinstance(target, tuple)
            else _link(fingerprints, target)
            for attribute, target in node.links.items()
        }
        wired = plain_value(wired_values(node, images, mask[0] if mask else None))
        if node.name == MASKS_FOLDERS[0] and mask is not None:
            wired["masksDigest"] = mask[1]
        fingerprints[node.name] = _sha(
            {
                "engine": catalogue.version,
                "type": node.type,
                "version": catalogue.node(node.type).version,
                "settings": own,
                "wired": wired,
                "links": links,
            }
        )
    return tuple(fingerprints.items())


def _link(fingerprints: Mapping[str, str], link: Link) -> list[str]:
    return [fingerprints[link.node], link.attribute]


def configuration_fingerprint(
    stage: Stage,
    settings: Mapping[str, Any],
    nodes: Sequence[tuple[str, str]],
    catalogue: Catalogue,
) -> str:
    """The effective graph's identity, for spotting repeated attempts and cache hits.

    It covers what the engine would run, not how the configuration got there: recipes, reasons,
    deferred recipe changes and deferred requirements are not part of it, so the same effective
    settings reached by a recipe or by an override give the same fingerprint. Resource settings
    change no node but are still part of what was asked for, so they are included here.
    """
    resources = {
        path: plain_value(value)
        for path, value in non_default(settings.items(), catalogue).items()
        if is_resource_parameter(path, catalogue)
    }
    return _sha(
        {
            "engine": catalogue.version,
            "stage": str(stage),
            "nodes": [list(pair) for pair in nodes],
            "resources": resources,
        }
    )
