"""Lifecycle stages S1-S4 and the engine nodes each one runs (spec 4.1, Spike 2).

The pipeline is Meshroom's `photogrammetry` template without Publish, plus two ConvertSfMFormat
nodes (`json`, `ply`) that make the sparse result readable. Stages are cumulative: a stage's graph
holds every node of the stages before it, so a child experiment reuses its parent's cached nodes.
S2 (preview) and S3 (full) run the same nodes; S2 differs only by the resolution bounds in
`STAGE_SETTINGS`.

Node names are fixed (`<Type>_1`, and `_2` for the second convert). The engine does not hash
names, but the runner and the user address nodes by them, so they must not change between a
parent and a child configuration.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Literal


class Stage(StrEnum):
    """Engine stages; S0 (inspect) runs no engine nodes and so has no pipeline."""

    S1 = "S1"
    S2 = "S2"
    S3 = "S3"
    S4 = "S4"

    @property
    def title(self) -> str:
        return _TITLES[self]


_TITLES = {Stage.S1: "sparse", Stage.S2: "preview", Stage.S3: "full", Stage.S4: "texture"}


@dataclass(frozen=True)
class Link:
    """An edge: this input takes the value of `node.attribute`."""

    node: str
    attribute: str

    def expression(self) -> str:
        return f"{{{self.node}.{self.attribute}}}"


@dataclass(frozen=True)
class NodeSpec:
    name: str
    type: str
    # The first stage that runs this node. Dense nodes are S2: at S3 and S4 they run with
    # full-resolution settings, see `stage_of`.
    phase: Stage
    position: tuple[int, int]
    links: Mapping[str, Link | tuple[Link, ...]] = field(default_factory=dict)
    # Inputs the pipeline fixes; they cannot be overridden.
    values: Mapping[str, Any] = field(default_factory=dict)


def _l(node: str, attribute: str) -> Link:
    return Link(node, attribute)


# Links follow the engine's own photogrammetry.mg template, converts as in Spike 2.
PIPELINE: tuple[NodeSpec, ...] = (
    NodeSpec("CameraInit_1", "CameraInit", Stage.S1, (0, 0)),
    NodeSpec(
        "FeatureExtraction_1",
        "FeatureExtraction",
        Stage.S1,
        (200, 0),
        {"input": _l("CameraInit_1", "output")},
    ),
    NodeSpec(
        "ImageMatching_1",
        "ImageMatching",
        Stage.S1,
        (400, 0),
        {
            "input": _l("FeatureExtraction_1", "input"),
            "featuresFolders": (_l("FeatureExtraction_1", "output"),),
        },
    ),
    NodeSpec(
        "FeatureMatching_1",
        "FeatureMatching",
        Stage.S1,
        (600, 0),
        {
            "input": _l("ImageMatching_1", "input"),
            "featuresFolders": _l("ImageMatching_1", "featuresFolders"),
            "imagePairsList": _l("ImageMatching_1", "output"),
            "describerTypes": _l("FeatureExtraction_1", "describerTypes"),
        },
    ),
    NodeSpec(
        "StructureFromMotion_1",
        "StructureFromMotion",
        Stage.S1,
        (800, 0),
        {
            "input": _l("FeatureMatching_1", "input"),
            "featuresFolders": _l("FeatureMatching_1", "featuresFolders"),
            "matchesFolders": (_l("FeatureMatching_1", "output"),),
            "describerTypes": _l("FeatureMatching_1", "describerTypes"),
        },
    ),
    NodeSpec(
        "ConvertSfMFormat_1",
        "ConvertSfMFormat",
        Stage.S1,
        (1000, 160),
        {
            "input": _l("StructureFromMotion_1", "output"),
            "describerTypes": _l("StructureFromMotion_1", "describerTypes"),
        },
        {"fileExt": "json"},
    ),
    NodeSpec(
        "ConvertSfMFormat_2",
        "ConvertSfMFormat",
        Stage.S1,
        (1000, 320),
        {
            "input": _l("StructureFromMotion_1", "output"),
            "describerTypes": _l("StructureFromMotion_1", "describerTypes"),
        },
        {"fileExt": "ply"},
    ),
    NodeSpec(
        "PrepareDenseScene_1",
        "PrepareDenseScene",
        Stage.S2,
        (1000, 0),
        {"input": _l("StructureFromMotion_1", "output")},
    ),
    NodeSpec(
        "DepthMap_1",
        "DepthMap",
        Stage.S2,
        (1200, 0),
        {
            "input": _l("PrepareDenseScene_1", "input"),
            "imagesFolder": _l("PrepareDenseScene_1", "output"),
        },
    ),
    NodeSpec(
        "DepthMapFilter_1",
        "DepthMapFilter",
        Stage.S2,
        (1400, 0),
        {"input": _l("DepthMap_1", "input"), "depthMapsFolder": _l("DepthMap_1", "output")},
    ),
    NodeSpec(
        "Meshing_1",
        "Meshing",
        Stage.S2,
        (1600, 0),
        {
            "input": _l("DepthMapFilter_1", "input"),
            "depthMapsFolder": _l("DepthMapFilter_1", "output"),
        },
    ),
    NodeSpec(
        "MeshFiltering_1",
        "MeshFiltering",
        Stage.S2,
        (1800, 0),
        {"inputMesh": _l("Meshing_1", "outputMesh")},
    ),
    NodeSpec(
        "Texturing_1",
        "Texturing",
        Stage.S4,
        (2000, 0),
        {
            "input": _l("Meshing_1", "output"),
            "imagesFolder": _l("DepthMap_1", "imagesFolder"),
            "inputMesh": _l("MeshFiltering_1", "outputMesh"),
        },
    ),
)

NODES: Mapping[str, NodeSpec] = MappingProxyType({n.name: n for n in PIPELINE})

# Inputs the pipeline sets from the configuration's own fields rather than from settings.
VIEWPOINTS = ("CameraInit_1", "viewpoints")
MASKS_FOLDERS = ("PrepareDenseScene_1", "masksFolders")
BOUNDING_BOX_NODE = "Meshing_1"

# Node types whose settings recipes and overrides may change: one instance each, so a type-level
# path such as `DepthMap.downscale` names exactly one node. ConvertSfMFormat is fixed.
SETTABLE_TYPES: Mapping[str, str] = MappingProxyType(
    {n.type: n.name for n in PIPELINE if n.type != "ConvertSfMFormat"}
)

# Lowest precedence: the project's choices for every stage. Spec 4.1 asks for JPEG/PNG textures.
BASE_SETTINGS: Mapping[str, Any] = MappingProxyType(
    {"Texturing.colorMapping.colorMappingFileType": "png"}
)


@dataclass(frozen=True)
class ResolutionBound:
    """The finest value a stage allows for one resolution parameter.

    `coarser` says which way is coarser: a larger DepthMap.downscale, but fewer Meshing.maxPoints.
    """

    value: int
    coarser: Literal["higher", "lower"]

    def coarsest(self, value: int) -> int:
        return max(value, self.value) if self.coarser == "higher" else min(value, self.value)

    def allows(self, value: int) -> bool:
        return self.coarsest(value) == value


# The S2 preview (spec 4.1: "dense at heavy downscale ..., coarse mesh") never runs finer than
# these, whatever recipes ask for; an override may only make it coarser still. They are
# resolution parameters only, so an S2 and its S3 differ only in resolution (spec 4.3 rule 2).
# DepthMap.downscale 4 processes a quarter of the default's pixels; Meshing.maxPoints 1M (the
# draft recipe's value, default 5M) bounds the preview mesh even when depth maps are dense.
STAGE_SETTINGS: Mapping[Stage, Mapping[str, ResolutionBound]] = MappingProxyType(
    {
        Stage.S2: MappingProxyType(
            {
                "DepthMap.downscale": ResolutionBound(4, "higher"),
                "Meshing.maxPoints": ResolutionBound(1_000_000, "lower"),
            }
        )
    }
)

# Parameters an S2 preview and its S3 may differ in without breaking spec 4.3 rule 2.
RESOLUTION_PARAMETERS = frozenset({"DepthMap.downscale", "Meshing.maxPoints"})


def nodes_for(stage: Stage) -> tuple[NodeSpec, ...]:
    """The nodes a graph for `stage` holds, in pipeline order."""
    last = Stage.S2 if stage in (Stage.S2, Stage.S3) else stage
    return tuple(n for n in PIPELINE if _rank(n.phase) <= _rank(last))


def stage_of(node: str, target: Stage) -> Stage:
    """The stage whose work `node` is, in a graph for `target`."""
    phase = NODES[node].phase
    if phase is Stage.S2 and target is not Stage.S2:
        return Stage.S3
    return phase


def first_stage_with(node_type: str) -> Stage:
    return next(n.phase for n in PIPELINE if n.type == node_type)


def _rank(stage: Stage) -> int:
    return list(Stage).index(stage)
