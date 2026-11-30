"""Tuning packages: one experiment's geometry at a stopping point, with the scores its knobs
threshold, written once for the browser viewer.

**Format.** Two files under `<run_dir>/evaluation/tuning/`, named `<stopping-point>-<digest>`:
a JSON manifest (`Manifest`) and a `.bin` of little-endian arrays, each starting on an 8-byte
boundary so the browser can view it as a typed array in place. The digest is the first 16 hex
of the sha256 of the identity (scheme, stopping point, engine, source node folders, budgets), so
a package is reused while its sources are.

**Thinning.** Above the budget, a uniform random subset of the items is kept, seeded by the
digest, so a rebuild keeps the same items. Each knob's histogram counts every item before
thinning, so its removed counts are the full-resolution ones.

**Sources.** A package is read from the experiment's own node folders (its run plan), which
must all be SUCCESS and complete: a pruned or unfinished folder holds a partial set of maps, and
a package of those must never be built. Building writes only the package files and the tuning
lock file, and holds that lock shared while it reads the cache, so pruning waits.

**Meshroom dense cloud.** Every unfiltered depth pixel with a depth above 0 (`DepthMap_1`),
back-projected as `evaluation.dense_cloud` does, with its unfiltered similarity (`DepthMap_1`)
and its consistent-camera count (`DepthMapFilter_1`'s nmod map), which together decide exactly
what DepthMapFilter keeps (`depth_filter.filter_keeps`).

**OpenMVS dense cloud.** DensifyPointCloud's points with the number of views of each.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError

from .._files import write_atomic
from ..alicevision import OutputFormatError, read_ply_points, read_ply_view_counts, read_sfm_json
from ..engine.catalogue import load_catalogue
from ..engine.openmvs.export import ExportError, read_exr_channels
from ..engine.pipeline_config import PipelineConfiguration
from ..engine.stages import NODES, DenseEngine
from ..evaluation.dense_cloud import (
    DEPTH_SUFFIX,
    DepthCamera,
    FusionError,
    back_project,
    view_colours,
)
from ..evaluation.outputs import OPENMVS_CLOUD_NODE, SFM_JSON_NODE, run_folders
from ..experiments.experiment import Experiment, ExperimentState, get_experiment
from ..experiments.node_status import SUCCESS, node_status
from ..job import Job
from .depth_filter import filter_keeps
from .knobs import Knob, StoppingPoint, knobs_for, stock_value

SCHEME = 1
PACKAGE_DIR = Path("evaluation") / "tuning"
UNFILTERED_NODE = "DepthMap_1"
FILTER_NODE = "DepthMapFilter_1"
IMAGES_NODE = "PrepareDenseScene_1"
SIM_SUFFIX = "_simMap.exr"
NMOD_SUFFIX = "_nmodMap.png"
SIM_THRESHOLDS = 200
_ALIGN = 8
_TUNABLE = (ExperimentState.SUCCEEDED, ExperimentState.EVALUATED)
_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")


class PackageError(ValueError):
    """A package cannot be built; the message says why and what to do."""


class PackageArray(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    dtype: Literal["float32", "uint8", "uint32", "int32"]
    offset: int
    count: int
    width: int


class KnobInfo(BaseModel):
    model_config = _MODEL_CONFIG

    knob: str
    stock: float | None
    minimum: float
    maximum: float
    # (threshold, items the knob alone removes at it), counted over every item before thinning.
    histogram: tuple[tuple[float, int], ...]


class Manifest(BaseModel):
    model_config = _MODEL_CONFIG

    scheme: int = SCHEME
    digest: str
    experiment: int
    engine: DenseEngine
    stopping_point: StoppingPoint
    kind: Literal["points", "mesh"]
    items_full: int
    items_shown: int
    thinned: bool
    notes: tuple[str, ...]
    knobs: tuple[KnobInfo, ...]
    arrays: tuple[PackageArray, ...]


@contextmanager
def tuning_build_lock(job: Job) -> Iterator[None]:
    """Hold the job's tuning lock shared; prune refuses while anyone holds it.

    PackageError if a prune holds it: the folders it is deleting are what a build reads.
    """
    with job.paths.tuning_lock_file.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PackageError(
                "a prune of this job is running; build the tuning package once it is done"
            ) from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_bytes())


def package_paths(manifest_path: Path) -> tuple[Path, Path]:
    """The manifest and its arrays file."""
    return manifest_path, manifest_path.with_suffix(".bin")


def manifest_path(job: Job, manifest: Manifest) -> Path:
    run_dir = _run_dir(get_experiment(job, manifest.experiment))
    return run_dir / PACKAGE_DIR / f"{manifest.stopping_point}-{manifest.digest}.json"


# --- building -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Context:
    experiment: int
    stopping_point: StoppingPoint
    configuration: PipelineConfiguration
    folders: dict[str, Path]
    knobs: tuple[Knob, ...]
    digest: str
    budget: int
    # Each knob's stock value, by knob id.
    stocks: dict[str, float | None]

    def missing(self, what: str) -> PackageError:
        return PackageError(
            f"cannot build the {self.stopping_point} package of experiment {self.experiment}: "
            f"{what}. Its cache was pruned or never finished; rerun the experiment from its "
            "record (rerun_from_record) and build again"
        )


@dataclass(frozen=True)
class _Built:
    kind: Literal["points", "mesh"]
    items_full: int
    arrays: tuple[tuple[str, np.ndarray], ...]
    knobs: tuple[KnobInfo, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class _Builder:
    # The node folders the package is read from, in the identity and checked SUCCESS.
    nodes: tuple[str, ...]
    budget: Literal["max_points", "max_faces"]
    build: Callable[[_Context], _Built]


def build_package(
    job: Job,
    experiment: int,
    stopping_point: StoppingPoint,
    *,
    max_points: int = 3_000_000,
    max_faces: int = 2_000_000,
) -> Manifest:
    """The experiment's package at the stopping point, built once (see the module docstring)."""
    try:
        found = get_experiment(job, experiment)
    except KeyError:
        raise PackageError(f"there is no experiment {experiment}") from None
    if found.state not in _TUNABLE:
        raise PackageError(
            f"experiment {experiment} is {found.state}; only an experiment that has succeeded "
            "can be tuned"
        )
    configuration = found.record.configuration
    engine = configuration.dense_engine
    builder = _BUILDERS.get((engine, stopping_point))
    if builder is None:
        raise PackageError(f"there is no {stopping_point} package for a {engine} experiment")
    run_dir = _run_dir(found)
    try:
        folders = run_folders(run_dir)
    except FileNotFoundError as err:
        raise PackageError(f"experiment {experiment}'s outputs cannot be found: {err}") from None
    absent = [n for n in builder.nodes if n not in folders]
    if absent:
        raise PackageError(
            f"experiment {experiment} ran {configuration.stage}, which stops before the "
            f"{stopping_point} stopping point (its run has no {', '.join(absent)})"
        )
    budgets = {"max_points": max_points, "max_faces": max_faces}
    identity = {
        "scheme": SCHEME,
        "stopping_point": stopping_point,
        "engine": engine,
        "folders": {n: str(folders[n]) for n in builder.nodes},
        "budgets": {builder.budget: budgets[builder.budget]},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    knobs = knobs_for(engine, stopping_point)
    catalogue = load_catalogue(configuration.engine_version)
    context = _Context(
        experiment=experiment,
        stopping_point=stopping_point,
        configuration=configuration,
        folders=folders,
        knobs=knobs,
        digest=digest,
        budget=budgets[builder.budget],
        stocks={k.id: stock_value(k, configuration, catalogue) for k in knobs},
    )
    path = run_dir / PACKAGE_DIR / f"{stopping_point}-{digest}.json"
    # Held before the folders are checked, so a prune cannot start between check and read.
    with tuning_build_lock(job):
        existing = _reusable(path, digest)
        if existing is not None:
            return existing
        problems = [
            f"{n} is {state}"
            for n in builder.nodes
            if (state := node_status(n, NODES[n].type, folders[n]).state) != SUCCESS
        ]
        if problems:
            raise context.missing("; ".join(problems))
        built = builder.build(context)
        return _write(path, context, engine, built)


def _run_dir(found: Experiment) -> Path:
    if found.run is None:
        raise PackageError(f"experiment {found.id} never ran, so it has no outputs")
    return Path(found.run.run_dir)


def _reusable(path: Path, digest: str) -> Manifest | None:
    manifest_file, data_file = package_paths(path)
    try:
        manifest = read_manifest(manifest_file)
        size = data_file.stat().st_size
    except (OSError, ValueError, ValidationError):
        return None
    end = max(
        (a.offset + a.count * a.width * np.dtype(a.dtype).itemsize for a in manifest.arrays),
        default=0,
    )
    return manifest if manifest.digest == digest and size >= end else None


def _write(path: Path, context: _Context, engine: DenseEngine, built: _Built) -> Manifest:
    parts: list[bytes] = []
    entries = []
    offset = 0
    for name, array in built.arrays:
        array = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        entries.append(
            PackageArray(
                name=name,
                dtype=array.dtype.name,  # type: ignore[arg-type]
                offset=offset,
                count=len(array),
                width=array.shape[1] if array.ndim == 2 else 1,
            )
        )
        data = array.tobytes()
        padding = -len(data) % _ALIGN
        parts.extend((data, bytes(padding)))
        offset += len(data) + padding
    shown = entries[0].count if entries else 0
    manifest = Manifest(
        digest=context.digest,
        experiment=context.experiment,
        engine=engine,
        stopping_point=context.stopping_point,
        kind=built.kind,
        items_full=built.items_full,
        items_shown=shown,
        thinned=shown < built.items_full,
        notes=built.notes,
        knobs=built.knobs,
        arrays=tuple(entries),
    )
    manifest_file, data_file = package_paths(path)
    # The manifest goes last: a package is only reused once both files are complete.
    write_atomic(data_file, b"".join(parts))
    write_atomic(manifest_file, manifest.model_dump_json(indent=1).encode())
    return manifest


def _thin(count: int, budget: int, digest: str) -> np.ndarray | None:
    """Sorted indices of a uniform random subset of `budget` items, or None to keep all."""
    if count <= budget:
        return None
    rng = np.random.default_rng(int(digest, 16))
    return np.sort(rng.choice(count, size=budget, replace=False))


def _thinning_note(shown: int, full: int, noun: str) -> tuple[str, ...]:
    if shown == full:
        return ()
    return (
        f"Shows {shown:,} of {full:,} {noun}, a uniform random sample. Each knob's counts are "
        f"over all {full:,}; the count for all knobs together is a share of those shown.",
    )


def _integer_thresholds(knob: Knob) -> range:
    return range(int(knob.minimum), int(knob.maximum) + 1)


def _info(
    context: _Context,
    knob: Knob,
    histogram: Sequence[tuple[float, int]],
    data_range: tuple[float, float] | None = None,
) -> KnobInfo:
    """The knob as the viewer offers it: its static range, or `data_range` where the data
    sets it."""
    minimum, maximum = (knob.minimum, knob.maximum) if data_range is None else data_range
    return KnobInfo(
        knob=knob.id,
        stock=context.stocks[knob.id],
        minimum=minimum,
        maximum=maximum,
        histogram=tuple((float(t), int(n)) for t, n in histogram),
    )


# --- Meshroom dense cloud -------------------------------------------------------------------


def _exr(context: _Context, path: Path) -> np.ndarray:
    if not path.is_file():
        raise context.missing(f"{path} is missing")
    try:
        (channel,) = read_exr_channels(path, ("Y",))
    except ExportError as err:
        raise context.missing(str(err)) from None
    return channel


def _nmod(context: _Context, path: Path) -> np.ndarray:
    if not path.is_file():
        raise context.missing(f"{path} is missing")
    try:
        with Image.open(path) as image:
            values = np.asarray(image)
    except OSError as err:
        raise context.missing(f"{path} is not a readable image: {err}") from None
    return np.clip(values, 0, 255).astype(np.uint8)


def _meshroom_cloud(context: _Context) -> _Built:
    folders = context.folders
    try:
        sfm = read_sfm_json(folders[SFM_JSON_NODE] / "sfm.json")
    except OutputFormatError as err:
        raise context.missing(str(err)) from None
    depth_dir = folders[UNFILTERED_NODE]
    views = sfm.registered
    if not views:
        raise context.missing("the solve has no registered views")
    absent = [v.view_id for v in views if not (depth_dir / f"{v.view_id}{DEPTH_SUFFIX}").is_file()]
    if absent:
        raise context.missing(f"no depth map in {depth_dir} for view {', '.join(absent)}")

    sims, nmods, counts = [], [], []
    for view in views:
        depth = _exr(context, depth_dir / f"{view.view_id}{DEPTH_SUFFIX}")
        sim = _exr(context, depth_dir / f"{view.view_id}{SIM_SUFFIX}")
        nmod = _nmod(context, folders[FILTER_NODE] / f"{view.view_id}{NMOD_SUFFIX}")
        if not depth.shape == sim.shape == nmod.shape:
            raise context.missing(
                f"view {view.view_id}'s maps differ in size (depth {depth.shape}, similarity "
                f"{sim.shape}, consistent cameras {nmod.shape})"
            )
        valid = np.isfinite(depth) & (depth > 0)
        if not np.isfinite(sim[valid]).all():
            raise PackageError(
                f"view {view.view_id}'s similarity map holds non-finite values where it has a "
                "depth; the package cannot rank those pixels"
            )
        sims.append(sim[valid])
        nmods.append(nmod[valid])
        counts.append(int(valid.sum()))
    sim, nmod = np.concatenate(sims), np.concatenate(nmods)
    full = len(sim)
    if full == 0:
        raise context.missing(f"the depth maps in {depth_dir} hold no depths")

    chosen = _thin(full, context.budget, context.digest)
    positions, colours = [], []
    start = 0
    for view, count in zip(views, counts, strict=True):
        depth = _exr(context, depth_dir / f"{view.view_id}{DEPTH_SUFFIX}")
        if chosen is not None:
            local = chosen[(chosen >= start) & (chosen < start + count)] - start
            rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
            kept = np.zeros_like(depth)
            kept[rows[local], cols[local]] = depth[rows[local], cols[local]]
            depth_shape, depth = depth.shape, kept
        else:
            depth_shape = depth.shape
        start += count
        camera = DepthCamera.scaled(
            sfm.intrinsic(view.intrinsic_id), sfm.poses[view.pose_id], depth_shape[1]
        )
        points, pixels = back_project(depth, camera)
        try:
            # view_colours greys a missing image; here the image is a checked source.
            image = folders[IMAGES_NODE] / f"{view.view_id}.exr"
            if not image.is_file():
                raise context.missing(f"{image} is missing")
            colours.append(view_colours(folders[IMAGES_NODE], view.view_id, pixels, depth_shape))
        except FusionError as err:
            raise context.missing(str(err)) from None
        positions.append(points.astype(np.float32))

    shown_sim = sim if chosen is None else sim[chosen]
    shown_nmod = nmod if chosen is None else nmod[chosen]
    position = np.concatenate(positions)
    return _Built(
        kind="points",
        items_full=full,
        arrays=(
            ("position", position),
            ("color", np.concatenate(colours)),
            ("nmod", shown_nmod),
            ("sim", shown_sim.astype(np.float32)),
        ),
        knobs=_meshroom_knobs(context, sim, nmod),
        notes=(
            "The points are depth-map pixels before DepthMapFilter. The preview is exact about "
            "which of them the filter keeps, not about how Meshing then fuses them.",
            *_thinning_note(len(position), full, "points"),
        ),
    )


def _meshroom_knobs(context: _Context, sim: np.ndarray, nmod: np.ndarray) -> tuple[KnobInfo, ...]:
    full = len(sim)
    by_id = {k.id: k for k in context.knobs}
    cams, low = by_id["min-consistent-cams"], by_id["min-consistent-cams-low-sim"]
    cams_stock, low_stock = int(context.stocks[cams.id] or 0), int(context.stocks[low.id] or 0)
    max_sim = by_id["max-sim"]
    ordered = np.sort(sim.astype(np.float64))
    lowest, highest = float(ordered[0]), float(ordered[-1])
    thresholds = np.unique(np.linspace(lowest, highest, SIM_THRESHOLDS))
    removed_above = full - np.searchsorted(ordered, thresholds, side="right")
    return (
        _info(
            context,
            cams,
            [
                (t, full - int(filter_keeps(sim, nmod, t, low_stock).sum()))
                for t in _integer_thresholds(cams)
            ],
        ),
        _info(
            context,
            low,
            [
                (t, full - int(filter_keeps(sim, nmod, cams_stock, t).sum()))
                for t in _integer_thresholds(low)
            ],
        ),
        _info(
            context,
            max_sim,
            list(zip(thresholds, removed_above, strict=True)),
            data_range=(lowest, highest),
        ),
    )


# --- OpenMVS dense cloud --------------------------------------------------------------------


def _openmvs_cloud(context: _Context) -> _Built:
    ply = context.folders[OPENMVS_CLOUD_NODE] / "scene_dense.ply"
    if not ply.is_file():
        raise context.missing(f"{ply} is missing")
    try:
        cloud = read_ply_points(ply)
        views = read_ply_view_counts(ply)
    except OutputFormatError as err:
        raise context.missing(str(err)) from None
    full = len(cloud.points)
    if full == 0:
        raise context.missing(f"{ply} holds no points")
    colours = cloud.colors
    if colours is None:
        colours = np.full((full, 3), 128, dtype=np.uint8)
    chosen = _thin(full, context.budget, context.digest)
    pick = slice(None) if chosen is None else chosen
    (knob,) = context.knobs
    shown = len(cloud.points[pick])
    return _Built(
        kind="points",
        items_full=full,
        arrays=(
            ("position", cloud.points[pick].astype(np.float32)),
            ("color", colours[pick]),
            ("views", np.minimum(views[pick], 255).astype(np.uint8)),
        ),
        knobs=(
            _info(
                context,
                knob,
                [(t, int((views < t).sum())) for t in _integer_thresholds(knob)],
            ),
        ),
        notes=_thinning_note(shown, full, "points"),
    )


_BUILDERS: dict[tuple[DenseEngine, StoppingPoint], _Builder] = {
    ("meshroom", "dense-cloud"): _Builder(
        nodes=(UNFILTERED_NODE, FILTER_NODE, IMAGES_NODE, SFM_JSON_NODE),
        budget="max_points",
        build=_meshroom_cloud,
    ),
    ("openmvs", "dense-cloud"): _Builder(
        nodes=(OPENMVS_CLOUD_NODE,), budget="max_points", build=_openmvs_cloud
    ),
}
