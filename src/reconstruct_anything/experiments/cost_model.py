"""The Cost Model: time, VRAM and disk a run will use, with an uncertainty that narrows (spec 3.4).

**What is estimated.** Only the nodes a configuration re-runs: those whose fingerprint is not
in `cached_nodes`, the fingerprints the runner found in the job cache with SUCCESS status
(`meshroom_runner.cached_fingerprints`). `candidate_cached_nodes` gives the set earlier
configurations would leave, before pruning.

**Work units.** Each node's work is counted in units that let runs of any size share one rate:

- `images`: one per image (CameraInit, SfM, the converts, ImageMatching);
- `pairs`: image pairs matched (FeatureMatching): every pair below ImageMatching.minNbImages
  (and for the exhaustive and frustum methods), else images x (nbMatches + nbNeighbors);
- `pixels`: images x megapixels (FeatureExtraction, PrepareDenseScene, Texturing);
- `dense-pixels`: images x megapixels / DepthMap.downscale^2 (DepthMap, DepthMapFilter,
  Meshing, MeshFiltering).
- `openmvs-pixels` (Task 32): images x megapixels x s^2, with s the scale a tool works its
  images at, 2^-resolution-level, and for DensifyPointCloud (whose cloud ReconstructMesh also
  scales with) no larger than max-resolution over the long image side. OpenMVSExport and
  TextureMesh's atlas scale with plain `pixels`. Each OpenMVS node learns its own rate from the
  `elapsedTime` the driver records, like any other node.

**Seconds** per node = rate x units. The rate is log-normal: the seed's rate is the prior,
worth `prior_weight` runs, and every recorded run of the node (and variant) is one observation
of log(seconds / units). The expected value is the posterior median; the upper bound is the
`quantile` of a Student-t predictive with `prior_dof` + n degrees of freedom. The spread counts
the seed's own distance from the data, so runs that agree narrow it and runs that disagree
widen it, never below a floor (SfM is not reproducible and the desktop shares the machine).
Extrapolating far from the sizes seen adds `extrapolation_sigma` per unit of
|log(units / geometric-mean units seen)|, in quadrature. A run's time is its nodes' sum, upper
bounds included, plus the seed's `run_startup_seconds` (twice that at the upper bound) when
anything runs.

**VRAM** is counted for GPU nodes only (`gpu_nodes`): DepthMap, and FeatureExtraction when
`forceCpuExtraction` is off and a popsift-served describer (`sift`, `sift_upright`) is asked
for. Estimating one needs the image size (`megapixels`). Its own quantile uses
`vram_prior_dof` (Spike 0's DepthMap peak was identical across runs).

- **DepthMap's** figure is what it *needs*, not what it takes. The engine sizes its parallel
  tiles to the memory it finds, so its peak follows free VRAM (Spike 0: 1.2 GiB with 2 tiles;
  Task 18: 1.8 GiB at downscale 4 with 2.9 GiB free), and a peak is not pooled as a
  requirement. It starts only if its first-tile requirement fits in the share of free memory
  it budgets (80% in every logged plan). That requirement is AliceVision 3.3's own arithmetic
  from its sources (`depth_map_plan_mb`): the input images (R + maxTCams Ts) after downscale,
  and one tile's SGM and refine buffers sized from the tile buffer (the downscaled image when
  tiling is off), with CUDA's row padding and the single-tile override (a downscaled image
  that fits one tile runs SGM at stepXY 1). It reproduces Spike 0's plan, the S2 preview's and
  the forced OOM's exactly; image width and height come from `megapixels` at the seed's 4:3
  aspect. Logged requirements (`first_tile_requirement_bytes`) are what it learns from,
  success or OOM. Peaks are kept with the free VRAM they ran under.
- **FeatureExtraction (popsift)** peaks scale with the pixels SIFT processes, x4 for each
  upscaled octave (images of 6 MP or less once; describerQuality ultra once more), and are
  learned as peaks.

Values are pooled per exact `vram_settings` (every VRAM-relevant setting plus a whole-megapixel
bucket), so coarser previews never lower a finer run's bound. A coarser key borrows a finer
key's learned bound as a cap, never the reverse; the seed counts as a measurement at the
reference, so it caps every coarser key. A raised setting with no analytic model (a denser
describerPreset, a larger maxNbFeatures) is not admitted on the GPU until a run measures it.
An out-of-GPU-memory failure with no logged requirement is not a VRAM estimate: it refuses a
retry at that key or any finer one until free VRAM is clearly higher than when it failed, or a
later run at a key at least as demanding completes.

**Disk** per node = the seed's bytes per unit x units, times one run-level ratio. RunResult
reports disk for the whole run only, so each successful run observes actual / seed-predicted
over the nodes it computed, and that ratio is log-normal like a rate.

Learning reads RunResult's `computed_nodes` (reused nodes' figures are an earlier run's),
`vram_free_at_start_bytes`, `node_peak_vram_bytes` (peaks above the pre-run baseline) and
`vram_requirement_bytes` (DepthMap's logged first-tile requirement). A
failing node's figures are partial and not learned, nor is a failed or cancelled run's disk.

`vram_admission` builds the start hook (`rules.Admission`) that checks the run's GPU nodes
against free VRAM measured at start time: the desktop holds ~2 GiB of enzo's 4 GiB and varies.
A CostEstimate's VRAM for DepthMap is therefore its first-tile requirement; the engine then
takes up to 80% of what is free. The default 256 MiB margin is tuned to enzo, where nvidia-smi's
free figure runs ~142 MiB above the engine's logged "device memory available" (2130 vs 1988 MB
in Spike 0). Before the remote adapter, derive the margin per host from that difference.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from statistics import NormalDist
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from ..engine.catalogue import load_catalogue
from ..engine.fingerprint import plain_value
from ..engine.openmvs.catalogue import load_openmvs_catalogue
from ..engine.pipeline_config import PipelineConfiguration
from ..engine.stages import NODES, OPENMVS_TYPES, Stage, stage_of
from .experiment import Bound, CostEstimate, Experiment, ExperimentState, Failure, RunResult
from .rules import Admission

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

MIB = 2**20
DEFAULT_VRAM_MARGIN_BYTES = 256 * MIB
# Keeps logs finite for nodes that report (near) zero seconds.
_TINY = 1e-3

Scaling = Literal["images", "pairs", "pixels", "dense-pixels", "openmvs-pixels"]
SCALING: Mapping[str, Scaling] = {
    "CameraInit_1": "images",
    "FeatureExtraction_1": "pixels",
    "ImageMatching_1": "images",
    "FeatureMatching_1": "pairs",
    "StructureFromMotion_1": "images",
    "ConvertSfMFormat_1": "images",
    "ConvertSfMFormat_2": "images",
    "PrepareDenseScene_1": "pixels",
    "DepthMap_1": "dense-pixels",
    "DepthMapFilter_1": "dense-pixels",
    "Meshing_1": "dense-pixels",
    "MeshFiltering_1": "dense-pixels",
    "Texturing_1": "pixels",
    "OpenMVSExport_1": "pixels",
    "DensifyPointCloud_1": "openmvs-pixels",
    "ReconstructMesh_1": "openmvs-pixels",
    "RefineMesh_1": "openmvs-pixels",
    "TextureMesh_1": "pixels",
}
# Whose resolution an OpenMVS node's work follows.
_OPENMVS_SCALE_TOOL = {
    "DensifyPointCloud_1": "DensifyPointCloud",
    "ReconstructMesh_1": "DensifyPointCloud",
    "RefineMesh_1": "RefineMesh",
}
DEPTH_MAP = "DepthMap_1"
FEATURES = "FeatureExtraction_1"
DOWNSCALE = "DepthMap.downscale"
SGM_STEP = "DepthMap.sgm.sgmStepXY"
FORCE_CPU_FEATURES = "FeatureExtraction.forceCpuExtraction"
DESCRIBERS = "FeatureExtraction.describerTypes"
# AliceVision's ImageDescriber_SIFT switches to popsift on a CUDA device; sift_float and dspsift
# have their own CPU-only describers (`useCuda() false` in the 3.x headers).
POPSIFT_DESCRIBERS = frozenset({"sift", "sift_upright"})
MEGAPIXELS = "megapixels"
# SIFT upscales images up to 3000 x 2000 by one octave (SIFT.hpp getImageFirstOctave).
_SIFT_UPSCALE_MP = 6.0
_ORDERED = ("low", "medium", "normal", "high", "ultra")
# maxNbFeatures 0 means the density preset's default; normal's is taken as 10000, the
# SiftParams default.
_DEFAULT_FEATURES = 10_000
_FIRST_TILE = re.compile(r"requirement for the first tile:\s*([0-9]+(?:\.[0-9]+)?)\s*MB")


def first_tile_requirement_bytes(log_text: str) -> int | None:
    """DepthMap's logged first-tile requirement (the engine's MB are 2^20 bytes), if any.

    The last plan in the log counts: a chunk retried after a failure logs its plan again.
    """
    found = _FIRST_TILE.findall(log_text)
    return round(float(found[-1]) * MIB) if found else None


def _ordered(value: Any) -> float:
    return float(_ORDERED.index(value)) if value in _ORDERED else math.inf


def _finer_when_lower(value: Any) -> float:
    return -float(value)


def _tile(value: Any) -> float:
    # 0 or less turns tiling off: one buffer for the whole image.
    return math.inf if value <= 0 else float(value)


def _features(value: Any) -> float:
    return float(value) if value > 0 else float(_DEFAULT_FEATURES)


def _sift_megapixels(value: Any) -> float:
    # Small images are upscaled, so 6 MP needs more than 12 MP.
    return value * 4.0 if value <= _SIFT_UPSCALE_MP else float(value)


@dataclass(frozen=True)
class _Raiser:
    """A setting a GPU node's VRAM depends on. `rank` grows with the VRAM it may need."""

    path: str
    rank: Callable[[Any], float]
    analytic: bool


_RAISERS: Mapping[str, tuple[_Raiser, ...]] = {
    DEPTH_MAP: (
        _Raiser(DOWNSCALE, _finer_when_lower, True),
        _Raiser("DepthMap.maxTCams", float, True),
        _Raiser("DepthMap.tiling.tileBufferWidth", _tile, True),
        _Raiser("DepthMap.tiling.tileBufferHeight", _tile, True),
        _Raiser("DepthMap.sgm.sgmScale", _finer_when_lower, True),
        _Raiser(SGM_STEP, _finer_when_lower, True),
        _Raiser("DepthMap.sgm.sgmMaxDepths", float, True),
        _Raiser("DepthMap.refine.refineScale", _finer_when_lower, True),
        _Raiser("DepthMap.refine.refineStepXY", _finer_when_lower, True),
        _Raiser("DepthMap.refine.refineHalfNbDepths", float, True),
        _Raiser(MEGAPIXELS, float, True),
    ),
    FEATURES: (
        _Raiser("FeatureExtraction.describerQuality", _ordered, True),
        _Raiser("FeatureExtraction.describerPreset", _ordered, False),
        _Raiser("FeatureExtraction.maxNbFeatures", _features, False),
        _Raiser(MEGAPIXELS, _sift_megapixels, True),
    ),
}
_REMEDIES = {
    DEPTH_MAP: "raise DepthMap.downscale or shrink DepthMap.tiling.tileBufferWidth/Height",
    FEATURES: f"turn {FORCE_CPU_FEATURES} back on (CPU features, about 8x slower)",
}

Settings = Callable[[str], Any]
VramSettings = tuple[tuple[str, int | float | str], ...]


class MegapixelsRequiredError(ValueError):
    """A GPU node's VRAM depends on image size, so its estimate needs `megapixels`."""


class SeedLookupError(KeyError):
    """The cost seed has no figures for a node variant."""


class AdmissionMismatchError(ValueError):
    """A VRAM admission was handed an estimate other than the one it was built from.

    Raised rather than returned, so no admission override reason can turn it into a warning.
    """


# --- the seed -------------------------------------------------------------------------------


def _frozen(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((k, _frozen(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_frozen(v) for v in value)
    return value


class SeedReference(BaseModel):
    """The run the seed figures were measured on, and the settings it used."""

    model_config = _MODEL_CONFIG

    engine_version: str
    dataset: str
    images: PositiveInt
    width: PositiveInt
    height: PositiveInt
    host: str
    gpu: str
    gpu_total_bytes: PositiveInt
    baseline_vram_bytes: NonNegativeInt
    # `(path, value)`; parameters not listed ran at the engine default.
    settings: tuple[tuple[str, Any], ...]
    settings_source: str

    @field_validator("settings", mode="before")
    @classmethod
    def _freeze(cls, value: Any) -> Any:
        return _frozen(value)

    @property
    def megapixels(self) -> float:
        return self.width * self.height / 1e6


class DepthMapPlan(BaseModel):
    """AliceVision's device-memory plan for the reference DepthMap (MB of 2^20 bytes)."""

    model_config = _MODEL_CONFIG

    input_images_mb: PositiveFloat
    per_tile_sgm_mb: PositiveFloat
    per_tile_refine_mb: PositiveFloat
    simultaneous_tiles: PositiveInt
    device_available_mb: PositiveFloat
    engine_available_mb: PositiveFloat
    source: str

    @property
    def first_tile_mb(self) -> float:
        return self.input_images_mb + self.per_tile_sgm_mb + self.per_tile_refine_mb

    @property
    def available_fraction(self) -> float:
        """The share of free device memory the engine budgets for itself."""
        return self.engine_available_mb / self.device_available_mb


class SeedNode(BaseModel):
    """One node's measured cost on the reference run."""

    model_config = _MODEL_CONFIG

    node: str
    variant: str = "default"
    seconds: PositiveFloat
    peak_vram_bytes: NonNegativeInt = 0
    disk_bytes: NonNegativeInt
    # Where this measurement's settings differ from the reference's.
    settings: tuple[tuple[str, Any], ...] = ()
    vram_plan: DepthMapPlan | None = None
    source: str

    @field_validator("settings", mode="before")
    @classmethod
    def _freeze(cls, value: Any) -> Any:
        return _frozen(value)


class CostSeed(BaseModel):
    model_config = _MODEL_CONFIG

    schema_version: Literal[1] = 1
    provenance: str
    reference: SeedReference
    run_startup_seconds: NonNegativeFloat
    run_startup_source: str
    nodes: tuple[SeedNode, ...]

    @model_validator(mode="after")
    def _one_entry_each(self) -> Self:
        keys = [(n.node, n.variant) for n in self.nodes]
        if len(set(keys)) != len(keys):
            raise ValueError(f"the seed lists a node variant more than once: {keys}")
        unknown = sorted({n.node for n in self.nodes} - set(NODES))
        if unknown:
            raise ValueError(f"the seed names nodes the pipeline does not have: {unknown}")
        if self.entry(DEPTH_MAP, "default").vram_plan is None:
            raise ValueError("the seed's DepthMap_1 needs its vram_plan")
        return self

    def entry(self, node: str, variant: str) -> SeedNode:
        for entry in self.nodes:
            if entry.node == node and entry.variant == variant:
                return entry
        raise SeedLookupError(f"the cost seed has no figures for {node} ({variant})")

    @property
    def depth_map_plan(self) -> DepthMapPlan:
        plan = self.entry(DEPTH_MAP, "default").vram_plan
        assert plan is not None  # checked on load
        return plan

    def settings(self, entry: SeedNode) -> Settings:
        """The settings `entry` was measured at."""
        values = dict(self.reference.settings) | dict(entry.settings)
        catalogue = load_catalogue(self.reference.engine_version)

        def value(path: str) -> Any:
            if path in values:
                return plain_value(values[path])
            if path.split(".", 1)[0] in OPENMVS_TYPES:
                return load_openmvs_catalogue().option(path).default
            return catalogue.parameter(path).default

        return value


def load_cost_seed() -> CostSeed:
    """The seed shipped with the package (`cost_seed.json`; Spike 0 and 2 measurements)."""
    text = resources.files(__package__).joinpath("cost_seed.json").read_text(encoding="utf-8")
    return CostSeed.model_validate(json.loads(text))


# --- what a configuration asks of each node -------------------------------------------------


def _settings(configuration: PipelineConfiguration) -> Settings:
    values = {
        s.path: plain_value(s.value)
        for s in (*configuration.settings, *configuration.openmvs_settings)
    }
    catalogue = load_catalogue(configuration.engine_version)
    openmvs = configuration.openmvs_catalogue or load_openmvs_catalogue()

    def value(path: str) -> Any:
        if path in values:
            return values[path]
        if path.split(".", 1)[0] in OPENMVS_TYPES:
            return openmvs.option(path).default
        return catalogue.parameter(path).default

    return value


def _popsift(settings: Settings) -> tuple[bool, bool]:
    """(any describer runs on popsift, every describer does); never when CPU is forced."""
    if settings(FORCE_CPU_FEATURES):
        return False, False
    describers = set(settings(DESCRIBERS) or ())
    any_gpu = bool(describers & POPSIFT_DESCRIBERS)
    return any_gpu, any_gpu and describers <= POPSIFT_DESCRIBERS


def _variant(settings: Settings, node: str) -> str:
    """Which seed a node's time and disk come from: GPU SIFT only when no describer is CPU."""
    if node == FEATURES:
        return "gpu" if _popsift(settings)[1] else "cpu"
    return "default"


def _is_gpu(settings: Settings, node: str) -> bool:
    return node == DEPTH_MAP or (node == FEATURES and _popsift(settings)[0])


def _vram_variant(node: str) -> str:
    return "gpu" if node == FEATURES else "default"


def gpu_nodes(configuration: PipelineConfiguration) -> tuple[str, ...]:
    """The configuration's nodes that need GPU memory, in pipeline order."""
    settings = _settings(configuration)
    return tuple(n for n in configuration.nodes if _is_gpu(settings, n))


def candidate_cached_nodes(configurations: Iterable[PipelineConfiguration]) -> frozenset[str]:
    """Node fingerprints these configurations' runs would have left in the cache.

    Estimates take what is actually there (`meshroom_runner.cached_fingerprints`); this is an
    upper bound, before any pruning or failed run.
    """
    return frozenset(fp for c in configurations for _, fp in c.node_fingerprints)


def _pairs(settings: Settings, images: int) -> float:
    method = settings("ImageMatching.method")
    every = images * (images - 1) / 2
    matches = settings("ImageMatching.nbMatches") or images
    neighbours = settings("ImageMatching.nbNeighbors") or images
    small = images < settings("ImageMatching.minNbImages")
    if method == "Sequential":
        return min(every, images * neighbours)
    if method == "VocabularyTree":
        return every if small else min(every, images * matches)
    if method == "SequentialAndVocabularyTree":
        return every if small else min(every, images * (matches + neighbours))
    return every


def _units(node: str, settings: Settings, images: int, megapixels: float) -> float:
    scaling = SCALING[node]
    if scaling == "images":
        return float(images)
    if scaling == "pairs":
        return max(float(_pairs(settings, images)), 1.0)
    if scaling == "pixels":
        return images * megapixels
    if scaling == "openmvs-pixels":
        tool = _OPENMVS_SCALE_TOOL[node]
        scale = 0.5 ** settings(f"{tool}.resolution-level")
        if tool == "DensifyPointCloud":
            long_side = math.sqrt(megapixels * 1e6 * max(IMAGE_ASPECT, 1 / IMAGE_ASPECT))
            scale = min(scale, settings(f"{tool}.max-resolution") / long_side)
        return images * megapixels * scale**2
    return images * megapixels / settings(DOWNSCALE) ** 2


def _vram_settings(
    node: str, settings: Settings, megapixels: float, size: ImageSize | None = None
) -> VramSettings:
    bucket = math.ceil(megapixels - 1e-9)

    def value(path: str) -> Any:
        if path == MEGAPIXELS:
            return bucket
        if node == DEPTH_MAP and path == SGM_STEP:
            # As run: a coarser downscale can make SGM finer (single tile), so the key must say.
            return effective_sgm_step(settings, megapixels, size)
        return settings(path)

    return tuple((r.path, value(r.path)) for r in _RAISERS[node])


def _dominates(node: str, finer: VramSettings, coarser: VramSettings) -> bool:
    """Whether every setting of `finer` may need at least the VRAM `coarser`'s does."""
    raisers = {r.path: r for r in _RAISERS[node]}
    a, b = dict(finer), dict(coarser)
    if a.keys() != b.keys():
        return False
    return all(a[p] == b[p] or raisers[p].rank(a[p]) >= raisers[p].rank(b[p]) for p in a)


# --- DepthMap's first-tile requirement: AliceVision 3.3's own arithmetic ---
#
# From the v3.3.0 sources: DepthMapEstimator::getNbSimultaneousTiles (the logged plan), the Sgm
# and Refine constructors (their device buffers), mvsUtils::hasOnlyOneTile and
# main_depthMapEstimation.cpp (the single-tile overrides). Reproduces all three logged plans
# byte for byte: Spike 0's reference, the S2 preview at downscale 4 (tests/fixtures/depthmap_plans)
# and the forced OOM.

# cudaMallocPitch's row alignment: device-specific (cudaDeviceProp), fitted on enzo's GTX 980,
# where it is the one value that makes the three logged plans exact (a 256-byte SGM volume row
# is padded to 512, doubling it). Check it against a logged plan on any other GPU.
_PITCH_ALIGNMENT = 512
# Element sizes: TSim (similarity volumes) uchar, TSimAcc uint, TSimRefine half, float2 depth
# maps, CudaRGBA half4 mipmaps (all fitted to and confirmed by the logged plans).
_SIM, _SIM_ACC, _SIM_REFINE, _FLOAT, _FLOAT2, _RGBA = 1, 4, 2, 4, 8, 8


def _pitched(row_bytes: int) -> int:
    return -(-row_bytes // _PITCH_ALIGNMENT) * _PITCH_ALIGNMENT


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# DepthMap sizes its buffers by the largest image width and height (mp.getMaxImageWidth and
# Height, which may come from different images). Without them, `megapixels` at 4:3 stands in,
# in whichever orientation needs more.
IMAGE_ASPECT = 4 / 3
ImageSize = tuple[int, int]


def _image_size(megapixels: float, aspect: float) -> ImageSize:
    width = round(math.sqrt(megapixels * 1e6 * aspect))
    return width, round(width / aspect)


def _scale_step(settings: Settings, kind: Literal["sgm", "refine"]) -> tuple[int, int, bool]:
    """(scale, stepXY, automatic); -1 lets the engine choose: counted at 1, the most memory."""
    scale = settings(f"DepthMap.{kind}.{kind}Scale")
    step = settings(f"DepthMap.{kind}.{kind}StepXY")
    auto = scale == -1 or step == -1
    return max(scale, 1), max(step, 1), auto


def _dims(settings: Settings, size: ImageSize) -> tuple[int, int, int, int]:
    """(image width, image height, tile buffer width, height) as DepthMap sees them."""
    downscale = settings(DOWNSCALE)
    image_w, image_h = _ceil_div(size[0], downscale), _ceil_div(size[1], downscale)
    buffer_w = settings("DepthMap.tiling.tileBufferWidth")
    buffer_h = settings("DepthMap.tiling.tileBufferHeight")
    if buffer_w <= 0 or buffer_h <= 0:
        return image_w, image_h, image_w, image_h
    return image_w, image_h, buffer_w, buffer_h


def _sgm_step(settings: Settings, size: ImageSize) -> int:
    image_w, image_h, buffer_w, buffer_h = _dims(settings, size)
    scale, step, auto = _scale_step(settings, "sgm")
    # hasOnlyOneTile compares bufferHeight with both sides (sic, AliceVision 3.3).
    if (
        buffer_h >= image_w
        and buffer_h >= image_h
        and not auto
        and step == 2
        and _ceil_div(image_w, scale * step) < buffer_w * 0.5
        and _ceil_div(image_h, scale * step) < buffer_h * 0.5
    ):
        return 1
    return step


def _plan(settings: Settings, size: ImageSize) -> tuple[float, float, float]:
    image_w, image_h, buffer_w, buffer_h = _dims(settings, size)
    sgm_scale = _scale_step(settings, "sgm")[0]
    sgm_step = _sgm_step(settings, size)

    mipmap = image_w * 1.5 * image_h * _RGBA
    images = mipmap * (1 + settings("DepthMap.maxTCams"))

    w, h = _ceil_div(buffer_w, sgm_scale * sgm_step), _ceil_div(buffer_h, sgm_scale * sgm_step)
    depths = settings("DepthMap.sgm.sgmMaxDepths")
    side = max(w, h)
    sgm = (
        _pitched(depths * _FLOAT)  # depth list
        + _pitched(w * _FLOAT2) * h  # depth/thickness map
        + 2 * _pitched(w * _SIM) * h * depths  # best and second-best similarity volumes
        + 2 * _pitched(side * _SIM_ACC) * depths  # volume optimisation slices
        + _pitched(side * _SIM_ACC)  # axis accumulator
    )

    refine_scale, refine_step, _ = _scale_step(settings, "refine")
    w, h = (
        _ceil_div(buffer_w, refine_scale * refine_step),
        _ceil_div(buffer_h, refine_scale * refine_step),
    )
    refine_depths = 2 * settings("DepthMap.refine.refineHalfNbDepths") + 1
    refine = (
        3 * _pitched(w * _FLOAT2) * h  # SGM pixel size, refined and optimised depth/sim maps
        + _pitched(w * _SIM_REFINE) * h * refine_depths  # refine volume
        # colour optimisation's two maps, counted even when it is turned off (8 MiB at 1024 px).
        + 2 * _pitched(w * _FLOAT) * h
    )
    return images / MIB, sgm / MIB, refine / MIB


def _worst_size(settings: Settings, megapixels: float, size: ImageSize | None) -> ImageSize:
    """`size`, or the orientation of `megapixels` at 4:3 that needs more."""
    if size is not None:
        return size
    landscape = _image_size(megapixels, IMAGE_ASPECT)
    portrait = (landscape[1], landscape[0])
    return max((landscape, portrait), key=lambda s: sum(_plan(settings, s)))


def effective_sgm_step(settings: Settings, megapixels: float, size: ImageSize | None = None) -> int:
    """SGM's stepXY as the engine runs it: a default 2 drops to 1 for a single small tile.

    With autoAdjustSmallImage (on by default, not exposed by Meshroom) and one tile, a user-set
    stepXY of 2 drops to 1 when the image at SGM scale is under half the buffer each way. The
    T cameras per tile also rise to maxTCams, which changes no buffer size.
    """
    return _sgm_step(settings, _worst_size(settings, megapixels, size))


def depth_map_plan_mb(
    settings: Settings, megapixels: float, size: ImageSize | None = None
) -> tuple[float, float, float]:
    """(input images, SGM per tile, refine per tile) in the engine's MB (2^20 bytes).

    `size` is the largest image width and height; without it, see `_worst_size`.
    """
    return _plan(settings, _worst_size(settings, megapixels, size))


def _first_tile_bytes(settings: Settings, megapixels: float, size: ImageSize | None) -> float:
    return sum(depth_map_plan_mb(settings, megapixels, size)) * MIB


def _sift_pixels(settings: Settings, megapixels: float) -> float:
    octave = -1 if settings("FeatureExtraction.describerQuality") == "ultra" else 0
    if megapixels <= _SIFT_UPSCALE_MP:
        octave -= 1
    return megapixels * 4.0 ** (-octave)


# --- history --------------------------------------------------------------------------------


class NodeObservation(BaseModel):
    """What one computed node of a recorded run used, with the units of work it did."""

    model_config = _MODEL_CONFIG

    node: str
    variant: str = "default"
    units: PositiveFloat
    seconds: NonNegativeFloat | None = None
    # GPU nodes only: the settings VRAM depends on, the peak and the free VRAM it ran under,
    # DepthMap's logged first-tile requirement, and after an out-of-memory failure with no
    # logged requirement, the free VRAM it failed with.
    vram_settings: VramSettings = ()
    peak_vram_bytes: NonNegativeInt | None = None
    vram_free_at_start_bytes: NonNegativeInt | None = None
    vram_requirement_bytes: NonNegativeInt | None = None
    oom_free_bytes: NonNegativeInt | None = None


class RunObservation(BaseModel):
    """One recorded run: its computed nodes' figures and, for a successful run, its disk."""

    model_config = _MODEL_CONFIG

    nodes: tuple[NodeObservation, ...] = ()
    vram_free_at_start_bytes: NonNegativeInt | None = None
    # What the seed predicts for the nodes the run computed; the run-level disk ratio's base.
    disk_predicted_bytes: NonNegativeFloat | None = None
    disk_bytes: NonNegativeInt | None = None
    # What could not be learned from the run, and why.
    notes: tuple[str, ...] = ()


class RunFacts(BaseModel):
    """What the Cost Model needs about a run beyond its RunResult."""

    model_config = _MODEL_CONFIG

    megapixels: PositiveFloat | None = None
    # The largest image width and height, as DepthMap sizes its buffers by.
    image_size: tuple[PositiveInt, PositiveInt] | None = None
    # `(node, bytes)`: first-tile requirements the RunResult lacks (parsed from logs later);
    # each replaces the result's figure for its node.
    vram_requirement_bytes: tuple[tuple[str, NonNegativeInt], ...] = ()

    @field_validator("vram_requirement_bytes", mode="before")
    @classmethod
    def _as_pairs(cls, value: Any) -> Any:
        return tuple(sorted(value.items())) if isinstance(value, Mapping) else value

    @classmethod
    def for_run(
        cls,
        configuration: PipelineConfiguration,
        result: RunResult,
        *,
        megapixels: float | None,
        vram_requirement_bytes: Mapping[str, int] | None = None,
        image_size: ImageSize | None = None,
    ) -> RunFacts:
        """Facts for a run, refused when a GPU node it computed has no image size to go with."""
        gpu = [n for n in gpu_nodes(configuration) if n in result.computed_nodes]
        if gpu and megapixels is None:
            raise MegapixelsRequiredError(
                f"the run computed {', '.join(gpu)}, whose VRAM depends on the image size; "
                "give megapixels"
            )
        return cls(
            megapixels=megapixels,
            image_size=image_size,
            vram_requirement_bytes=vram_requirement_bytes or {},
        )


class NodeEstimate(BaseModel):
    """One node's share of an estimate, with how much history it rests on."""

    model_config = _MODEL_CONFIG

    node: str
    stage: Stage
    variant: str
    gpu: bool
    units: float
    seconds: Bound
    # DepthMap: its first-tile requirement (it takes more when more is free).
    peak_vram_bytes: Bound
    disk_bytes: Bound
    observations: NonNegativeInt
    vram_settings: VramSettings = ()
    vram_observations: NonNegativeInt = 0
    # The free VRAM it needs at start (DepthMap budgets only part of what is free).
    admission_free_bytes: NonNegativeFloat = 0
    # Raised settings with no model and no measurement: not admitted on the GPU.
    unmeasured: tuple[str, ...] = ()
    # The most free VRAM an unsuperseded out-of-memory failure at this key or coarser had.
    oom_free_bytes: NonNegativeInt | None = None
    vram_basis: str = ""


class RunEstimate(BaseModel):
    """A run's estimate with the per-node breakdown it was summed from."""

    model_config = _MODEL_CONFIG

    fingerprint: str
    nodes: tuple[NodeEstimate, ...]
    estimate: CostEstimate

    @property
    def gpu_nodes(self) -> tuple[str, ...]:
        return tuple(n.node for n in self.nodes if n.gpu)


# --- the model ------------------------------------------------------------------------------


def _t_quantile(probability: float, dof: float) -> float:
    """Student-t quantile by the Cornish-Fisher expansion (Abramowitz & Stegun 26.7.5).

    Within 1% of the exact value from 2 degrees of freedom.
    """
    z = NormalDist().inv_cdf(probability)
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    return z + g1 / dof + g2 / dof**2 + g3 / dof**3 + g4 / dof**4


class CostModel(BaseModel):
    """Seed plus recorded runs; see the module docstring for the model.

    Sigmas are of the natural log: 0.25 is roughly "within 30% either way".
    """

    model_config = _MODEL_CONFIG

    seed: CostSeed
    history: tuple[RunObservation, ...] = ()
    # How many runs the seed counts as, for the median and for the spread.
    prior_weight: PositiveFloat = 1.0
    prior_dof: float = Field(default=4.0, ge=2.0)
    vram_prior_dof: float = Field(default=30.0, ge=2.0)
    quantile: float = Field(default=0.95, gt=0.5, lt=1.0)
    # Wide: the seed is one 6-image run.
    time_sigma: PositiveFloat = 0.5
    time_floor: PositiveFloat = 0.1
    extrapolation_sigma: NonNegativeFloat = 0.15
    # GPU SIFT: narrow at the measured settings, wider where scaled.
    vram_sigma: PositiveFloat = 0.1
    analytic_vram_sigma: PositiveFloat = 0.25
    # DepthMap's requirement is the engine's own arithmetic, and logged exactly once seen.
    depth_map_vram_sigma: PositiveFloat = 0.05
    vram_floor: PositiveFloat = 0.03
    disk_sigma: PositiveFloat = 0.5
    disk_floor: PositiveFloat = 0.1

    def with_history(self, *runs: RunObservation) -> CostModel:
        return self.model_copy(update={"history": (*self.history, *runs)})

    def _lognormal(
        self,
        prior: float,
        sigma: float,
        floor: float,
        observed: Sequence[float],
        extra_sigma: float = 0.0,
        dof: float | None = None,
    ) -> tuple[float, float]:
        """(median, upper bound) of the posterior predictive, in `prior`'s units."""
        k, n = self.prior_weight, len(observed)
        m0 = math.log(max(prior, _TINY))
        logs = [math.log(max(v, _TINY)) for v in observed]
        mu = (k * m0 + sum(logs)) / (k + n)
        spread = (k * sigma**2 + k * (m0 - mu) ** 2 + sum((x - mu) ** 2 for x in logs)) / (k + n)
        predictive = math.hypot(max(floor, math.sqrt(spread * (1 + 1 / (k + n)))), extra_sigma)
        t = _t_quantile(self.quantile, (self.prior_dof if dof is None else dof) + n)
        return math.exp(mu), math.exp(mu + t * predictive)

    def _disk_ratio(self) -> tuple[float, float]:
        ratios = [
            r.disk_bytes / r.disk_predicted_bytes
            for r in self.history
            if r.disk_bytes is not None and r.disk_predicted_bytes
        ]
        return self._lognormal(1.0, self.disk_sigma, self.disk_floor, ratios)

    def _observations(self, node: str) -> list[tuple[int, NodeObservation]]:
        """`(run index, observation)` of `node`, oldest run first."""
        return [(i, o) for i, r in enumerate(self.history) for o in r.nodes if o.node == node]

    def _reference_units(self, entry: SeedNode) -> float:
        reference = self.seed.reference
        return _units(entry.node, self.seed.settings(entry), reference.images, reference.megapixels)

    def _seconds(self, node: str, variant: str, units: float) -> tuple[Bound, int]:
        entry = self.seed.entry(node, variant)
        reference = self._reference_units(entry)
        seen = [
            o for _, o in self._observations(node) if o.variant == variant and o.seconds is not None
        ]
        k = self.prior_weight
        centre = (k * math.log(reference) + sum(math.log(o.units) for o in seen)) / (k + len(seen))
        rate, upper = self._lognormal(
            entry.seconds / reference,
            self.time_sigma,
            self.time_floor,
            [o.seconds / o.units for o in seen if o.seconds is not None],
            self.extrapolation_sigma * abs(math.log(units) - centre),
        )
        return Bound(expected=rate * units, upper=upper * units), len(seen)

    # VRAM: DepthMap learns requirements, GPU SIFT learns peaks.

    @staticmethod
    def _learned(node: str, observation: NodeObservation) -> int | None:
        if node == DEPTH_MAP:
            return observation.vram_requirement_bytes
        return observation.peak_vram_bytes

    def _values(self, node: str, key: VramSettings) -> list[int]:
        return [
            v
            for _, o in self._observations(node)
            if o.vram_settings == key and (v := self._learned(node, o)) is not None
        ]

    def _vram_prior(
        self, node: str, settings: Settings, megapixels: float, size: ImageSize | None
    ) -> float:
        entry = self.seed.entry(node, _vram_variant(node))
        reference, ref_mp = self.seed.settings(entry), self.seed.reference.megapixels
        if node == DEPTH_MAP:
            return _first_tile_bytes(settings, megapixels, size)
        ratio = _sift_pixels(settings, megapixels) / _sift_pixels(reference, ref_mp)
        return entry.peak_vram_bytes * ratio

    def _vram_bound(self, node: str, prior: float, sigma: float, values: Sequence[int]):
        return self._lognormal(prior, sigma, self.vram_floor, values, dof=self.vram_prior_dof)

    def _vram(
        self, node: str, settings: Settings, megapixels: float, size: ImageSize | None
    ) -> dict[str, Any]:
        entry = self.seed.entry(node, _vram_variant(node))
        ref_settings = self.seed.settings(entry)
        seed_ref = self.seed.reference
        ref_size = (seed_ref.width, seed_ref.height)
        key = _vram_settings(node, settings, megapixels, size)
        reference_key = _vram_settings(node, ref_settings, seed_ref.megapixels, ref_size)
        reference = dict(reference_key)
        raisers = {r.path: r for r in _RAISERS[node]}
        at_reference = all(v == reference[p] for p, v in key if p != MEGAPIXELS) and abs(
            math.log(megapixels / self.seed.reference.megapixels)
        ) <= math.log(1.1)
        if node == DEPTH_MAP:
            sigma = reference_sigma = self.depth_map_vram_sigma
        else:
            reference_sigma = self.vram_sigma
            sigma = reference_sigma if at_reference else self.analytic_vram_sigma
        values = self._values(node, key)
        expected, upper = self._vram_bound(
            node, self._vram_prior(node, settings, megapixels, size), sigma, values
        )
        basis = ["the seed" if at_reference else "the seed scaled to these settings"]
        if node == DEPTH_MAP:
            basis[0] = f"first-tile requirement from {basis[0]}"
        unmeasured = ()
        if not values:
            unmeasured = tuple(
                f"{p}={v}"
                for p, v in key
                if not raisers[p].analytic and raisers[p].rank(v) > raisers[p].rank(reference[p])
            )
        if unmeasured:
            upper = max(upper, float(self.seed.reference.gpu_total_bytes))
            basis = [f"not admitted on the GPU without a measurement at {', '.join(unmeasured)}"]
        observations = self._observations(node)
        caps = [
            self._vram_bound(node, max(vs), sigma, vs)[1]
            for finer in {o.vram_settings for _, o in observations}
            if finer != key and _dominates(node, finer, key) and (vs := self._values(node, finer))
        ]
        if reference_key != key and _dominates(node, reference_key, key):
            seed_prior = self._vram_prior(node, ref_settings, seed_ref.megapixels, ref_size)
            caps.append(
                self._vram_bound(
                    node, seed_prior, reference_sigma, self._values(node, reference_key)
                )[1]
            )
        if caps and min(caps) < upper:
            upper = min(caps)
            basis.append("capped by a finer measurement's bound")
        expected = min(expected, upper)
        oom = self._oom_free(node, key)
        if oom is not None:
            basis.append(
                f"ran out of GPU memory with {oom / MIB:.0f} MiB free: a retry needs clearly more"
            )
        plan = self.seed.depth_map_plan
        fraction = plan.available_fraction if node == DEPTH_MAP else 1.0
        return {
            "peak_vram_bytes": Bound(expected=expected, upper=upper),
            "vram_settings": key,
            "vram_observations": len(values),
            "admission_free_bytes": upper / fraction,
            "unmeasured": unmeasured,
            "oom_free_bytes": oom,
            "vram_basis": "; ".join(basis),
        }

    def _oom_free(self, node: str, key: VramSettings) -> int | None:
        """The most free VRAM an out-of-memory failure at `key` or coarser had, if not since
        outdone by a completed run at least as demanding as that failure."""
        observations = self._observations(node)
        relevant = [
            o.oom_free_bytes
            for i, o in observations
            if o.oom_free_bytes is not None
            and _dominates(node, key, o.vram_settings)
            and not any(
                j > i
                and later.seconds is not None
                and _dominates(node, later.vram_settings, o.vram_settings)
                for j, later in observations
            )
        ]
        return max(relevant, default=None)

    def estimate_run(
        self,
        configuration: PipelineConfiguration,
        *,
        cached_nodes: Collection[str] = frozenset(),
        megapixels: float | None = None,
        image_size: ImageSize | None = None,
    ) -> RunEstimate:
        """The estimate for the nodes of `configuration` whose fingerprint is not cached.

        `cached_nodes` are the node fingerprints present in the cache with SUCCESS status.
        `megapixels` is the mean image size; without it time and disk assume the seed's, and a
        run with a GPU node is refused (MegapixelsRequiredError). `image_size` is the largest
        image width and height, which DepthMap's buffers follow; without it they are taken
        from `megapixels` at 4:3, in the orientation that needs more.
        """
        settings = _settings(configuration)
        nodes = [n for n, fp in configuration.node_fingerprints if fp not in cached_nodes]
        gpu = [n for n in nodes if _is_gpu(settings, n)]
        if gpu and megapixels is None:
            raise MegapixelsRequiredError(
                f"estimating {', '.join(gpu)} needs the image size (megapixels): their VRAM "
                "scales with it"
            )
        mp = self.seed.reference.megapixels if megapixels is None else megapixels
        ratio, ratio_upper = self._disk_ratio()
        estimates: list[NodeEstimate] = []
        for node in nodes:
            variant = _variant(settings, node)
            entry = self.seed.entry(node, variant)
            units = _units(node, settings, len(configuration.images), mp)
            seconds, seen = self._seconds(node, variant, units)
            disk = entry.disk_bytes / self._reference_units(entry) * units
            vram: dict[str, Any] = {"peak_vram_bytes": Bound(expected=0, upper=0)}
            if node in gpu:
                vram = self._vram(node, settings, mp, image_size)
            estimates.append(
                NodeEstimate(
                    node=node,
                    stage=stage_of(node, configuration.stage),
                    variant=variant,
                    gpu=node in gpu,
                    units=units,
                    seconds=seconds,
                    disk_bytes=Bound(expected=disk * ratio, upper=disk * ratio_upper),
                    observations=seen,
                    **vram,
                )
            )
        startup = self.seed.run_startup_seconds if estimates else 0.0
        estimate = CostEstimate(
            time_seconds=Bound(
                expected=startup + sum(n.seconds.expected for n in estimates),
                upper=2 * startup + sum(n.seconds.upper for n in estimates),
            ),
            peak_vram_bytes=Bound(
                expected=max((n.peak_vram_bytes.expected for n in estimates), default=0.0),
                upper=max((n.peak_vram_bytes.upper for n in estimates), default=0.0),
            ),
            disk_bytes=Bound(
                expected=sum(n.disk_bytes.expected for n in estimates),
                upper=sum(n.disk_bytes.upper for n in estimates),
            ),
            stages=tuple(s for s in Stage if any(n.stage == s for n in estimates)),
            basis=self._basis(configuration, estimates, megapixels),
        )
        return RunEstimate(
            fingerprint=configuration.fingerprint, nodes=tuple(estimates), estimate=estimate
        )

    def estimate(
        self,
        configuration: PipelineConfiguration,
        *,
        cached_nodes: Collection[str] = frozenset(),
        megapixels: float | None = None,
        image_size: ImageSize | None = None,
    ) -> CostEstimate:
        return self.estimate_run(
            configuration, cached_nodes=cached_nodes, megapixels=megapixels, image_size=image_size
        ).estimate

    def _basis(
        self,
        configuration: PipelineConfiguration,
        nodes: Sequence[NodeEstimate],
        megapixels: float | None,
    ) -> str:
        reference = self.seed.reference
        reused = len(configuration.nodes) - len(nodes)
        parts = [
            f"{len(nodes)} node(s) to run, {reused} reused from the cache",
            f"seeded from {reference.dataset} on Meshroom {reference.engine_version} with "
            f"{len(self.history)} recorded run(s)",
            f"medians with {self.quantile:.0%} upper bounds (log-normal per-node rates)",
        ]
        if configuration.engine_version != reference.engine_version:
            parts.append(f"this configuration uses engine {configuration.engine_version}")
        if megapixels is None:
            parts.append(f"image size unknown; assumed {reference.megapixels:.1f} MP")
        for n in nodes:
            if n.gpu:
                parts.append(
                    f"GPU node {n.node}: needs {n.admission_free_bytes / MIB:.0f} MiB free "
                    f"({n.vram_basis})"
                )
        return "Cost Model: " + "; ".join(parts) + "."

    def observe(
        self,
        configuration: PipelineConfiguration,
        result: RunResult,
        *,
        megapixels: float | None = None,
        failure: Failure | None = None,
        complete: bool = True,
        vram_requirement_bytes: Mapping[str, int] | None = None,
        strict: bool = True,
        image_size: ImageSize | None = None,
    ) -> RunObservation:
        """What a finished run of `configuration` teaches the model.

        Only `result.computed_nodes` count: a reused node's figures are an earlier run's. The
        failing node's figures are partial and dropped; an out-of-GPU-memory failure records
        its logged requirement, or else the free VRAM it failed with. Disk counts only for a
        `complete` (successful) run. GPU nodes' VRAM needs `megapixels`: without it a `strict`
        call raises, otherwise that VRAM is skipped and noted. DepthMap's requirement comes from
        `result.vram_requirement_bytes`; `vram_requirement_bytes` adds to it or replaces it per
        node (a log parsed after the run was recorded).
        """
        if not result.computed_nodes:
            return RunObservation(notes=("the run reported no computed nodes; nothing learned",))
        settings = _settings(configuration)
        seconds = dict(result.node_seconds)
        peaks = dict(result.node_peak_vram_bytes)
        requirements = {**dict(result.vram_requirement_bytes), **(vram_requirement_bytes or {})}
        free = result.vram_free_at_start_bytes
        failed = failure.node if failure else None
        out_of_memory = failure is not None and failure.failure_class == "out-of-gpu-memory"
        notes: list[str] = []
        observed: list[NodeObservation] = []
        for node in configuration.nodes:
            if node not in result.computed_nodes:
                continue
            gpu = _is_gpu(settings, node)
            oom = gpu and node == failed and out_of_memory
            if node == failed and not oom:
                continue
            requirement = requirements.get(node) if node == DEPTH_MAP else None
            if not oom and node not in seconds and node not in peaks and requirement is None:
                continue
            vram_ok = gpu
            if gpu and megapixels is None:
                if strict:
                    raise MegapixelsRequiredError(
                        f"recording {node} needs the image size (megapixels) its VRAM depends on"
                    )
                notes.append(f"{node}: VRAM not learned, the image size is unknown")
                vram_ok = False
            mp = self.seed.reference.megapixels if megapixels is None else megapixels
            # A logged requirement that fitted the engine's share of free memory did not explain
            # the failure, so the free VRAM it failed with still blocks a like-for-like retry.
            fitted = (
                requirement is not None
                and free is not None
                and requirement <= self.seed.depth_map_plan.available_fraction * free
            )
            oom_free = free if oom and vram_ok and (requirement is None or fitted) else None
            if oom and vram_ok and requirement is None and free is None:
                notes.append(f"{node} ran out of GPU memory but free VRAM at start is unknown")
            observation = NodeObservation(
                node=node,
                variant=_variant(settings, node),
                units=_units(node, settings, len(configuration.images), mp),
                seconds=None if node == failed else seconds.get(node),
                vram_settings=_vram_settings(node, settings, mp, image_size) if vram_ok else (),
                peak_vram_bytes=peaks.get(node) if vram_ok and node != failed else None,
                vram_free_at_start_bytes=free if vram_ok else None,
                vram_requirement_bytes=requirement if vram_ok else None,
                oom_free_bytes=oom_free,
            )
            vram_fields = (
                observation.peak_vram_bytes,
                observation.vram_requirement_bytes,
                observation.oom_free_bytes,
            )
            if observation.seconds is None and all(v is None for v in vram_fields):
                continue
            observed.append(observation)
        if megapixels is None and any(
            SCALING[o.node] in ("pixels", "dense-pixels", "openmvs-pixels") for o in observed
        ):
            notes.append(
                f"the image size is unknown: per-pixel rates assume "
                f"{self.seed.reference.megapixels:.1f} MP"
            )
        predicted = 0.0
        for o in observed:
            if o.seconds is not None:
                entry = self.seed.entry(o.node, o.variant)
                predicted += entry.disk_bytes / self._reference_units(entry) * o.units
        counts = complete and result.disk_bytes is not None and predicted > 0
        return RunObservation(
            nodes=tuple(observed),
            vram_free_at_start_bytes=free,
            disk_predicted_bytes=predicted if counts else None,
            disk_bytes=result.disk_bytes if counts else None,
            notes=tuple(notes),
        )


def history_from(
    model: CostModel,
    experiments: Iterable[Experiment],
    facts: Callable[[Experiment], RunFacts | None] = lambda _: None,
) -> tuple[RunObservation, ...]:
    """Observations from every experiment that ran to an end, in the order given.

    A record that cannot be learned from in full never breaks the rest: what it lacks (VRAM
    without an image size) is skipped and noted, and one that cannot be read is noted alone.
    """
    runs: list[RunObservation] = []
    for experiment in experiments:
        if experiment.result is None:
            continue
        known = facts(experiment) or RunFacts()
        succeeded = any(s.state == ExperimentState.SUCCEEDED for s in experiment.steps)
        try:
            run = model.observe(
                experiment.record.configuration,
                experiment.result,
                megapixels=known.megapixels,
                image_size=known.image_size,
                failure=experiment.failure,
                complete=succeeded and experiment.failure is None,
                vram_requirement_bytes=dict(known.vram_requirement_bytes),
                strict=False,
            )
        except (MegapixelsRequiredError, ValidationError, SeedLookupError) as err:
            run = RunObservation(notes=(f"not learned: {err}",))
        notes = tuple(f"experiment {experiment.id}: {n}" for n in run.notes)
        runs.append(run.model_copy(update={"notes": notes}))
    return tuple(runs)


# --- VRAM admission -------------------------------------------------------------------------


class VramProbeError(Exception):
    """Free VRAM could not be measured; the message says why."""


class GpuMemory(BaseModel):
    model_config = _MODEL_CONFIG

    index: NonNegativeInt
    name: str
    total_bytes: NonNegativeInt
    used_bytes: NonNegativeInt
    free_bytes: NonNegativeInt


VramProbe = Callable[[], GpuMemory]
Run = Callable[..., subprocess.CompletedProcess[str]]

_QUERY = (
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,memory.used,memory.free",
    "--format=csv,noheader,nounits",
)


def nvidia_smi_probe(
    *, gpu: int = 0, run: Run = subprocess.run, timeout: float = 10.0
) -> GpuMemory:
    """GPU `gpu`'s memory now, from `nvidia-smi` (MiB figures); VramProbeError if unreadable.

    v1 has one GPU. On a multi-GPU host (the RTX 3090 box), probe the GPU the engine will use:
    nvidia-smi numbers GPUs in PCI bus order but CUDA fastest first unless
    CUDA_DEVICE_ORDER=PCI_BUS_ID, and DepthMap's nbGPUs=0 uses every GPU, each needing room.
    """
    try:
        done = run(list(_QUERY), capture_output=True, text=True, timeout=timeout, check=False)
    except FileNotFoundError as err:
        raise VramProbeError("nvidia-smi was not found (no NVIDIA driver on PATH)") from err
    except subprocess.TimeoutExpired as err:
        raise VramProbeError(f"nvidia-smi timed out after {timeout:g} s") from err
    except OSError as err:
        raise VramProbeError(f"nvidia-smi could not run: {err}") from err
    if done.returncode != 0:
        detail = (done.stderr or done.stdout or "").strip() or "no output"
        raise VramProbeError(f"nvidia-smi failed (exit {done.returncode}): {detail}")
    unreadable: list[str] = []
    listed: list[int] = []
    for line in (raw.strip() for raw in done.stdout.splitlines()):
        if not line:
            continue
        fields = [f.strip() for f in line.split(",")]
        try:
            index = int(fields[0])
        except ValueError:
            unreadable.append(line)
            continue
        listed.append(index)
        if index != gpu:
            continue
        try:
            if len(fields) < 5:
                raise ValueError(line)
            total, used, free = (int(f) * MIB for f in fields[-3:])
        except ValueError:
            unreadable.append(line)
            continue
        return GpuMemory(
            index=index,
            name=", ".join(fields[1:-3]),
            total_bytes=total,
            used_bytes=used,
            free_bytes=free,
        )
    if unreadable:
        raise VramProbeError(f"could not read GPU {gpu}'s memory from nvidia-smi: {unreadable}")
    raise VramProbeError(f"nvidia-smi lists no GPU {gpu} (GPUs listed: {listed or 'none'})")


def _mib(value: float) -> str:
    return f"{value / MIB:.0f} MiB"


_OVERRIDE = "or give an admission override reason to start it anyway"


def vram_admission(
    estimated: RunEstimate,
    *,
    probe: VramProbe = nvidia_smi_probe,
    margin_bytes: int = DEFAULT_VRAM_MARGIN_BYTES,
) -> Admission:
    """The start hook checking `estimated`'s GPU nodes against free VRAM measured now.

    Each GPU node must find its `admission_free_bytes` plus `margin_bytes` free. A node at a
    raised setting nobody has measured is refused outright, and one that ran out of memory at
    these settings (or coarser) is refused until free VRAM is clearly higher than it was then.
    A run with no GPU node to re-run is admitted without probing; a failed probe refuses. The
    hook must be given the start's own estimate, or it raises AdmissionMismatchError.
    """

    def admit(experiment: Experiment, estimate: CostEstimate) -> tuple[str, ...]:
        configuration = experiment.record.configuration
        if estimated.fingerprint != configuration.fingerprint or estimated.estimate != estimate:
            raise AdmissionMismatchError(
                f"the VRAM admission for experiment {experiment.id} was built from another "
                "estimate; estimate the configuration again at start time"
            )
        gpu = [n for n in estimated.nodes if n.gpu]
        if not gpu:
            return ()
        problems = [
            f"{n.node} is not admitted on the GPU at {', '.join(n.unmeasured)}: its GPU memory "
            "at that setting has never been measured. "
            + (
                f"Turn {FORCE_CPU_FEATURES} on to extract on the CPU, or keep "
                "describerPreset and maxNbFeatures at measured values, "
                if n.node == FEATURES
                else ""
            )
            + _OVERRIDE
            + " (a run measures it)"
            for n in gpu
            if n.unmeasured
        ]
        measured = [n for n in gpu if not n.unmeasured]
        if not measured:
            return tuple(problems)
        named = ", ".join(n.node for n in measured)
        try:
            memory = probe()
        except VramProbeError as err:
            return (
                *problems,
                f"cannot measure free GPU memory for {named} of experiment {experiment.id}: "
                f"{err}. Check the NVIDIA driver (nvidia-smi) works on this host, " + _OVERRIDE,
            )
        free = memory.free_bytes
        for n in measured:
            if n.oom_free_bytes is not None and free <= n.oom_free_bytes + margin_bytes:
                problems.append(
                    f"{n.node} ran out of GPU memory at these settings (or coarser ones) with "
                    f"{_mib(n.oom_free_bytes)} free, and {_mib(free)} is free now; a retry needs "
                    f"more than {_mib(n.oom_free_bytes + margin_bytes)}. Free GPU memory, "
                    f"{_REMEDIES[n.node]}, " + _OVERRIDE
                )
        short = [n for n in measured if n.admission_free_bytes + margin_bytes > free]
        if short:
            need = max(n.admission_free_bytes for n in short)
            remedies = "; ".join(_REMEDIES[n.node] for n in short)
            problems.append(
                f"experiment {experiment.id} needs {_mib(need + margin_bytes)} of free GPU "
                f"memory for {', '.join(n.node for n in short)} ({_mib(need)} plus a "
                f"{_mib(margin_bytes)} safety margin), but GPU {memory.index} ({memory.name}) "
                f"has {_mib(free)} free, with {_mib(memory.used_bytes)} of "
                f"{_mib(memory.total_bytes)} held by the desktop and other processes. Close GPU "
                f"applications, or lower the need: {remedies}"
            )
        return tuple(problems)

    return admit
