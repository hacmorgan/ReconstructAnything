"""The fixed list of tuning knobs and each knob's stock value for an experiment.

A knob thresholds one array of a package (`score`). Its `target` says what a change means:
an engine setting to override, a filter on the fused cloud, or a cut of the mesh. Packages set
the real range of `max-sim` and `cloud-distance` from data, so their ranges here are fallbacks.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from reconstruct_anything.engine.catalogue import Catalogue
from reconstruct_anything.engine.openmvs.catalogue import load_openmvs_catalogue
from reconstruct_anything.engine.pipeline_config import PipelineConfiguration
from reconstruct_anything.engine.stages import DenseEngine

StoppingPoint = Literal["dense-cloud", "mesh"]
Kind = Literal["exact", "estimate"]
Target = Literal["engine-override", "fused-cloud", "cut"]


class UnknownKnobError(ValueError):
    pass


class Knob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    label: str
    engines: tuple[DenseEngine, ...]
    stopping_point: StoppingPoint
    # The package array this knob thresholds.
    score: str
    # `below` keeps pixels under the value, and a value of 0 means off.
    keep: Literal["at-least", "at-most", "below"]
    kind: Kind
    target: Target
    # The catalogue path of the engine setting, for engine overrides.
    path: str | None = None
    translation: str | None = None
    minimum: float
    maximum: float
    step: float
    integer: bool


_MESHROOM: tuple[DenseEngine, ...] = ("meshroom",)
_BOTH: tuple[DenseEngine, ...] = ("meshroom", "openmvs")

KNOBS: tuple[Knob, ...] = (
    Knob(
        id="min-consistent-cams",
        label="Minimum consistent cameras",
        engines=_MESHROOM,
        stopping_point="dense-cloud",
        score="nmod",
        keep="at-least",
        kind="exact",
        target="engine-override",
        path="DepthMapFilter.minNumOfConsistentCams",
        minimum=0,
        maximum=10,
        step=1,
        integer=True,
    ),
    Knob(
        id="min-consistent-cams-low-sim",
        label="Minimum consistent cameras for weak matches",
        engines=_MESHROOM,
        stopping_point="dense-cloud",
        score="nmod",
        keep="at-least",
        kind="exact",
        target="engine-override",
        path="DepthMapFilter.minNumOfConsistentCamsWithLowSimilarity",
        minimum=0,
        maximum=10,
        step=1,
        integer=True,
    ),
    Knob(
        id="max-sim",
        label="Maximum similarity",
        engines=_MESHROOM,
        stopping_point="dense-cloud",
        score="sim",
        keep="at-most",
        kind="exact",
        target="fused-cloud",
        minimum=-1.0,
        maximum=5.0,
        step=0.01,
        integer=False,
    ),
    Knob(
        id="min-views",
        label="Minimum views",
        engines=("openmvs",),
        stopping_point="dense-cloud",
        score="views",
        keep="at-least",
        kind="exact",
        target="engine-override",
        path="DensifyPointCloud.number-views-fuse",
        translation=(
            "filters the fused cloud by its view count; "
            "the engine instead needs this many agreeing views during fusion"
        ),
        minimum=1,
        maximum=10,
        step=1,
        integer=True,
    ),
    Knob(
        id="large-triangles",
        label="Large triangle factor",
        engines=_MESHROOM,
        stopping_point="mesh",
        score="edge_ratio",
        keep="below",
        kind="exact",
        target="engine-override",
        path="MeshFiltering.filterLargeTrianglesFactor",
        minimum=0,
        maximum=100,
        step=0.1,
        integer=False,
    ),
    Knob(
        id="cloud-distance",
        label="Distance from the dense cloud",
        engines=_BOTH,
        stopping_point="mesh",
        score="cloud_distance",
        keep="at-most",
        kind="estimate",
        target="cut",
        minimum=0.0,
        maximum=1.0,
        step=0.001,
        integer=False,
    ),
)


def knobs_for(engine: DenseEngine, stopping_point: StoppingPoint) -> tuple[Knob, ...]:
    return tuple(k for k in KNOBS if engine in k.engines and k.stopping_point == stopping_point)


def knob(id: str) -> Knob:
    for k in KNOBS:
        if k.id == id:
            return k
    valid = ", ".join(k.id for k in KNOBS)
    raise UnknownKnobError(f"unknown knob {id!r}; valid ids: {valid}")


def stock_value(
    spec: Knob, configuration: PipelineConfiguration, catalogue: Catalogue
) -> float | None:
    """The engine's value for this knob in the experiment, or None when the engine has none.

    `catalogue` is the Meshroom catalogue; an OpenMVS option (a knob OpenMVS has) uses the
    configuration's own OpenMVS catalogue, or the default build when the experiment ran Meshroom.
    """
    if spec.target != "engine-override" or spec.path is None:
        return None
    if "openmvs" in spec.engines:
        for setting in configuration.openmvs_settings:
            if setting.path == spec.path:
                return float(setting.value)
        openmvs = configuration.openmvs_catalogue or load_openmvs_catalogue()
        return float(openmvs.option(spec.path).default)
    for setting in configuration.settings:
        if setting.path == spec.path:
            return float(setting.value)
    return float(catalogue.parameter(spec.path).default)
