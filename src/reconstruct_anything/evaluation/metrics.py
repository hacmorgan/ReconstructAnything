"""Stage metrics from engine outputs, with deltas from the parent experiment (spec 5.1, 5.2).

Every metric is computed over all the data, server-side. `Metrics.headline()` flattens them to
the `(name, value)` pairs an `Evaluation` records; the names:

S1 (sparse), from the SfM node's `stats.json` and the SfM JSON:
- `cameras_total`, `cameras_registered`, `registered_share`: views, posed views, their ratio
  (which views failed is in `SparseMetrics.unregistered`).
- `reprojection_error_px`: the SfM's residual (`stats.json`).
- `sparse_points`: landmark count (`stats.json`).
- `track_length_mean`, `_median`, `_p90`, `_max`: observations per landmark, from the SfM
  JSON. `stats.json`'s `observationsHistogram` is not used: it stops at 4 observations (on the
  mini6 run it left out all 119 longer tracks).
- `focal_px.<intrinsic id>`: each intrinsic's solved focal length in pixels (along the long
  image side, so portrait and landscape agree);
  `focal_change.<intrinsic id>`: solved over initial focal length, minus 1, when an initial
  one was known. The initial value is estimated from EXIF and the sensor database, so a large
  change (+0.40 on the xylophone) means that guess was poor, not necessarily a bad solve.
- `sparse_on_object_share`: landmarks inside the object region.

S2/S3 (dense), from Meshing's dense cloud and MeshFiltering's mesh:
- `dense_points`, `dense_on_object_share`.
- `mesh_triangles`, `mesh_vertices`, `mesh_components` (vertex-connected),
  `mesh_largest_component_share` (its share of the triangles), `mesh_holes` (boundary loops;
  an open scan has at least one, its rim).
- Proportions of the largest component (floaters would distort a whole-mesh box): with a
  box-shaped Object Frame, `mesh_frame_extent_0/1/2`, its extent along each frame axis over the
  largest; otherwise `mesh_proportion_mid`, `mesh_proportion_min` along principal axes.

S4 (texture), from Texturing's mesh and texture:
- `untextured_face_share`: faces whose texel at their UV centroid is pure black, which is how
  AliceVision leaves surface no camera saw (fillHoles off), so a truly black surface counts too.
- `texture_coverage`: the textured share of the surface area.

On-object shares need an object region: an Object Frame (any box with `centre`, `axes` and
`half_extents`) or anything with `contains(points)` (a Mask Set). Without one they are reported
in `Metrics.absent`, as is anything else a reached stage should have but could not be computed:
an unreadable or empty output never aborts the evaluation. A region's `version` (when it has
one) is recorded with its `region_kind` and suffixes the on-object names
(`sparse_on_object_share.object-frame-2`, `dense_on_object_share.mask-set-1`), so deltas only
ever compare shares measured against the same region, kind and version.
"""

from __future__ import annotations

import math
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, NonNegativeInt, field_validator

from ..engine.meshroom_api import MeshroomInstall
from ..experiments.experiment import Evaluation, Experiment, HypothesisHeld, get_experiment
from ..job import Job
from .outputs import (
    ConversionError,
    Mesh,
    OutputFormatError,
    Run,
    RunOutputs,
    SfmData,
    SfmStats,
    convert_dense_cloud,
    locate_outputs,
    read_dense_cloud,
    read_mtl_textures,
    read_obj,
    read_ply_points,
    read_sfm_json,
    read_sfm_stats,
    read_texture,
    run_folders,
)

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")

NO_REGION = "no Object Frame or Mask Set yet"
EVALUATION_DIR = "evaluation"
DENSE_PLY = "densePointCloud.ply"


# --- object regions -------------------------------------------------------------------------


@runtime_checkable
class ObjectBox(Protocol):
    """An Object Frame as metrics see it: an oriented box in the SfM frame."""

    @property
    def centre(self) -> Sequence[float]: ...

    # Rows are the box axes as world unit vectors.
    @property
    def axes(self) -> Sequence[Sequence[float]]: ...

    @property
    def half_extents(self) -> Sequence[float]: ...


@runtime_checkable
class PointRegion(Protocol):
    """Any other object region, such as a Mask Set voting over solved cameras."""

    def contains(self, points: np.ndarray) -> np.ndarray: ...


ObjectRegion = ObjectBox | PointRegion


def in_region(region: ObjectRegion, points: np.ndarray) -> np.ndarray:
    """Which of the (N, 3) SfM-frame points lie in the region."""
    if isinstance(region, ObjectBox):
        axes = np.asarray(region.axes, dtype=np.float64)
        local = (points - np.asarray(region.centre, dtype=np.float64)) @ axes.T
        return np.all(np.abs(local) <= np.asarray(region.half_extents, dtype=np.float64), axis=1)
    return np.asarray(region.contains(points), dtype=bool)


def default_region_version(region: ObjectRegion) -> str | None:
    """`<region_kind>-<version>` (`object-frame-3`, `mask-set-2`) for a versioned region.

    The kind keeps Object Frame 3 and Mask Set 3 shares from comparing as one, so a region
    with a `version` must say what kind it is.
    """
    version = getattr(region, "version", None)
    if version is None:
        return None
    kind = getattr(region, "region_kind", None)
    if not kind:
        raise ValueError(f"a versioned region needs a region_kind: {type(region).__name__}")
    return f"{kind}-{version}"


def _share(mask: np.ndarray) -> float | None:
    return float(mask.mean()) if mask.size else None


# --- metric records -------------------------------------------------------------------------


class FocalEstimate(BaseModel):
    model_config = _MODEL_CONFIG

    intrinsic_id: str
    cameras: NonNegativeInt
    focal_px: float
    initial_focal_px: float | None = None

    @property
    def change(self) -> float | None:
        if self.initial_focal_px is None:
            return None
        return self.focal_px / self.initial_focal_px - 1.0


class SparseMetrics(BaseModel):
    model_config = _MODEL_CONFIG

    cameras_total: NonNegativeInt
    cameras_registered: NonNegativeInt
    # Image paths of the views SfM left without a pose (needs the SfM JSON).
    unregistered: tuple[str, ...] = ()
    reprojection_error_px: float
    points: NonNegativeInt
    track_length_mean: float | None = None
    track_length_median: float | None = None
    track_length_p90: float | None = None
    track_length_max: int | None = None
    focal: tuple[FocalEstimate, ...] = ()
    on_object_share: float | None = None

    @property
    def registered_share(self) -> float:
        return self.cameras_registered / self.cameras_total if self.cameras_total else 0.0


class MeshMetrics(BaseModel):
    model_config = _MODEL_CONFIG

    triangles: NonNegativeInt
    vertices: NonNegativeInt
    components: NonNegativeInt
    largest_component_share: float
    holes: NonNegativeInt
    proportions: tuple[float, float, float]
    proportions_basis: Literal["object-frame", "principal-axes"]


class DenseMetrics(BaseModel):
    model_config = _MODEL_CONFIG

    points: NonNegativeInt | None = None
    on_object_share: float | None = None
    mesh: MeshMetrics | None = None


class TextureMetrics(BaseModel):
    model_config = _MODEL_CONFIG

    faces: NonNegativeInt
    untextured_face_share: float
    texture_coverage: float


class Metrics(BaseModel):
    model_config = _MODEL_CONFIG

    sparse: SparseMetrics | None = None
    dense: DenseMetrics | None = None
    texture: TextureMetrics | None = None
    # (metric or output, why it is absent), for what a reached stage could not report.
    absent: tuple[tuple[str, str], ...] = ()
    # The version of the object region the on-object shares were measured against.
    region_version: str | None = None

    def _on_object(self, name: str) -> str:
        return name if self.region_version is None else f"{name}.{self.region_version}"

    def headline(self) -> tuple[tuple[str, float], ...]:
        """Every metric as sorted, finite `(name, value)` pairs; the module docstring names them."""
        values: dict[str, float | None] = {}
        if (s := self.sparse) is not None:
            values |= {
                "cameras_total": s.cameras_total,
                "cameras_registered": s.cameras_registered,
                "registered_share": s.registered_share,
                "reprojection_error_px": s.reprojection_error_px,
                "sparse_points": s.points,
                "track_length_mean": s.track_length_mean,
                "track_length_median": s.track_length_median,
                "track_length_p90": s.track_length_p90,
                "track_length_max": s.track_length_max,
                self._on_object("sparse_on_object_share"): s.on_object_share,
            }
            for focal in s.focal:
                values[f"focal_px.{focal.intrinsic_id}"] = focal.focal_px
                values[f"focal_change.{focal.intrinsic_id}"] = focal.change
        if (d := self.dense) is not None:
            values |= {
                "dense_points": d.points,
                self._on_object("dense_on_object_share"): d.on_object_share,
            }
            if (m := d.mesh) is not None:
                values |= {
                    "mesh_triangles": m.triangles,
                    "mesh_vertices": m.vertices,
                    "mesh_components": m.components,
                    "mesh_largest_component_share": m.largest_component_share,
                    "mesh_holes": m.holes,
                }
                if m.proportions_basis == "object-frame":
                    values |= {f"mesh_frame_extent_{i}": p for i, p in enumerate(m.proportions)}
                else:
                    values["mesh_proportion_mid"] = m.proportions[1]
                    values["mesh_proportion_min"] = m.proportions[2]
        if (t := self.texture) is not None:
            values["untextured_face_share"] = t.untextured_face_share
            values["texture_coverage"] = t.texture_coverage
        return tuple(
            sorted((k, float(v)) for k, v in values.items() if v is not None and math.isfinite(v))
        )


# --- S1 -------------------------------------------------------------------------------------


def sparse_metrics(
    stats: SfmStats, sfm: SfmData | None, region: ObjectRegion | None = None
) -> SparseMetrics:
    if sfm is None:
        return SparseMetrics(
            cameras_total=stats.views,
            cameras_registered=stats.poses,
            reprojection_error_px=stats.residual_px,
            points=stats.points,
        )
    tracks = sfm.track_lengths
    registered = sfm.registered
    cameras: dict[str, int] = {}
    for view in registered:
        cameras[view.intrinsic_id] = cameras.get(view.intrinsic_id, 0) + 1
    focal = tuple(
        FocalEstimate(
            intrinsic_id=i.intrinsic_id,
            cameras=cameras.get(i.intrinsic_id, 0),
            focal_px=i.focal_px,
            initial_focal_px=i.initial_focal_px,
        )
        for i in sfm.intrinsics
    )
    has_tracks = tracks.size > 0
    return SparseMetrics(
        cameras_total=stats.views,
        cameras_registered=len(registered),
        unregistered=tuple(v.path for v in sfm.unregistered),
        reprojection_error_px=stats.residual_px,
        points=stats.points,
        track_length_mean=float(tracks.mean()) if has_tracks else None,
        track_length_median=float(np.median(tracks)) if has_tracks else None,
        track_length_p90=float(np.percentile(tracks, 90)) if has_tracks else None,
        track_length_max=int(tracks.max()) if has_tracks else None,
        focal=focal,
        on_object_share=None if region is None else _share(in_region(region, sfm.landmarks)),
    )


# --- S2/S3 ----------------------------------------------------------------------------------


def _components(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each node's component label (its smallest member) over the edges `a[i]-b[i]`.

    Vectorised union-find: hook every edge's larger root onto the smaller, then pointer-jump
    until every node points at its root; a few rounds even for large meshes.
    """
    parent = np.arange(count)
    while True:
        ra, rb = parent[a], parent[b]
        differ = ra != rb
        if not differ.any():
            return parent
        lo, hi = np.minimum(ra[differ], rb[differ]), np.maximum(ra[differ], rb[differ])
        np.minimum.at(parent, hi, lo)
        while True:
            jumped = parent[parent]
            if np.array_equal(jumped, parent):
                break
            parent = jumped


def _boundary_edges(faces: np.ndarray) -> np.ndarray:
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    return unique[counts == 1]


def _proportions(
    points: np.ndarray, axes: np.ndarray | None
) -> tuple[tuple[float, float, float], Literal["object-frame", "principal-axes"]]:
    centred = points - points.mean(axis=0)
    if axes is not None:
        extents = np.ptp(centred @ axes.T, axis=0)
        basis: Literal["object-frame", "principal-axes"] = "object-frame"
    else:
        sample = centred[:: max(1, len(centred) // 200_000)]
        _, _, principal = np.linalg.svd(sample, full_matrices=False)
        extents = np.sort(np.ptp(centred @ principal.T, axis=0))[::-1]
        basis = "principal-axes"
    largest = extents.max()
    ratios = extents / largest if largest > 0 else np.zeros(3)
    return (float(ratios[0]), float(ratios[1]), float(ratios[2])), basis


def mesh_metrics(mesh: Mesh, axes: np.ndarray | None = None) -> MeshMetrics:
    faces, vertices = mesh.faces, mesh.vertices
    if len(faces) == 0:
        raise OutputFormatError("the mesh has no triangles")
    labels = _components(
        len(vertices), np.concatenate([faces[:, 0], faces[:, 1]]), faces[:, 1:3].T.ravel()
    )
    face_labels = labels[faces[:, 0]]
    names, sizes = np.unique(face_labels, return_counts=True)
    largest = names[np.argmax(sizes)]
    boundary = _boundary_edges(faces)
    holes = 0
    if len(boundary):
        loop_labels = _components(len(vertices), boundary[:, 0], boundary[:, 1])
        holes = len(np.unique(loop_labels[np.unique(boundary)]))
    kept = np.unique(faces[face_labels == largest])
    proportions, basis = _proportions(vertices[kept], axes)
    return MeshMetrics(
        triangles=len(faces),
        vertices=len(vertices),
        components=len(names),
        largest_component_share=float(sizes.max() / len(faces)),
        holes=holes,
        proportions=proportions,
        proportions_basis=basis,
    )


def _box_axes(region: ObjectRegion | None) -> np.ndarray | None:
    if isinstance(region, ObjectBox):
        return np.asarray(region.axes, dtype=np.float64)
    return None


def dense_metrics(
    points: np.ndarray | None, mesh: Mesh | None, region: ObjectRegion | None = None
) -> DenseMetrics:
    """Raises OutputFormatError for a mesh with no triangles."""
    share = None
    if points is not None and region is not None:
        share = _share(in_region(region, points))
    return DenseMetrics(
        points=None if points is None else len(points),
        on_object_share=share,
        mesh=None if mesh is None else mesh_metrics(mesh, _box_axes(region)),
    )


# --- S4 -------------------------------------------------------------------------------------


def texture_metrics(mesh: Mesh, textures: Mapping[str, np.ndarray]) -> TextureMetrics:
    """Sample each face's texel at its UV centroid in its material's texture (UDIM tiles wrap)."""
    if mesh.uvs is None or mesh.face_uvs is None:
        raise OutputFormatError("the textured mesh has no texture coordinates")
    faces = len(mesh.faces)
    untextured = np.ones(faces, dtype=bool)
    centroids = mesh.uvs[mesh.face_uvs].mean(axis=1) % 1.0
    if mesh.face_materials is None:
        if not textures:
            raise OutputFormatError("the textured mesh's material library names no texture")
        materials = np.zeros(faces, dtype=np.int64)
        names: Sequence[str] = (next(iter(textures)),)
    else:
        materials, names = mesh.face_materials, mesh.materials
        if (materials < 0).any():
            raise OutputFormatError("some textured faces come before any material")
    for index, name in enumerate(names):
        image = textures.get(name)
        chosen = materials == index
        if not chosen.any():
            continue
        if image is None:
            # Faces would otherwise count as untextured, which reads as a texturing failure.
            raise OutputFormatError(f"material {name!r} has no colour texture (map_Kd)")
        height, width = image.shape[:2]
        u, v = centroids[chosen, 0], centroids[chosen, 1]
        # OBJ v runs up from the bottom row of the image.
        col = np.clip((u * width).astype(np.int64), 0, width - 1)
        row = np.clip(((1.0 - v) * height).astype(np.int64), 0, height - 1)
        texels = image[row, col][..., :3]
        untextured[chosen] = np.all(texels == 0, axis=-1)
    corners = mesh.vertices[mesh.faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    total = areas.sum()
    return TextureMetrics(
        faces=faces,
        untextured_face_share=float(untextured.mean()),
        texture_coverage=float(areas[~untextured].sum() / total) if total > 0 else 0.0,
    )


def _load_textures(obj: Path, mesh: Mesh) -> dict[str, np.ndarray]:
    if mesh.mtllib is None:
        raise OutputFormatError(f"{obj.name} names no material library")
    return {
        name: read_texture(path)
        for name, path in read_mtl_textures(obj.parent / mesh.mtllib).items()
    }


# --- from a run's outputs -------------------------------------------------------------------


def compute_metrics(
    outputs: RunOutputs,
    work_dir: Path,
    *,
    region: ObjectRegion | None = None,
    region_version: str | None = None,
    install: MeshroomInstall | None = None,
    run: Run = subprocess.run,
) -> Metrics:
    """Every metric the located outputs allow; the converted dense cloud goes in `work_dir`.

    `region_version` defaults to the region's kind and its own `version` attribute, when it has
    one (`default_region_version`). A region with a `version` but no `region_kind` is a
    programming error and raises ValueError rather than being reported absent.
    """
    absent: list[tuple[str, str]] = list(outputs.unavailable)
    sparse = dense = texture = None
    sfm = stats = None
    if region_version is None and region is not None:
        region_version = default_region_version(region)
    if outputs.sfm_json is not None:
        try:
            sfm = read_sfm_json(outputs.sfm_json)
        except OutputFormatError as err:
            absent.append(("sfm_json", str(err)))
    if outputs.sfm_stats is not None:
        try:
            stats = read_sfm_stats(outputs.sfm_stats)
        except OutputFormatError as err:
            absent.append(("sparse", str(err)))
    if stats is not None:
        sparse = sparse_metrics(stats, sfm, region)
        if sfm is None:
            absent.append(("track_length", "no SfM JSON"))
            absent.append(("focal_px", "no SfM JSON"))
        if region is None or sfm is None:
            why = NO_REGION if region is None else "no SfM JSON"
            absent.append(("sparse_on_object_share", why))
    if (
        outputs.dense_cloud_abc is not None
        or outputs.dense_cloud_ply is not None
        or outputs.mesh is not None
    ):
        points = None
        if outputs.dense_cloud_ply is not None:
            try:
                points = read_ply_points(outputs.dense_cloud_ply).points
            except OutputFormatError as err:
                absent.append(("dense_points", str(err)))
        elif outputs.dense_cloud_abc is not None:
            try:
                ply = convert_dense_cloud(
                    outputs.dense_cloud_abc, work_dir / DENSE_PLY, install, run=run
                )
                centres = sfm.camera_centres() if sfm is not None else None
                points = read_dense_cloud(ply, centres)
            except (ConversionError, OutputFormatError) as err:
                absent.append(("dense_points", str(err)))
        mesh = None
        if outputs.mesh is not None:
            try:
                mesh = mesh_metrics(
                    read_obj(outputs.mesh, frame=outputs.mesh_frame), _box_axes(region)
                )
            except OutputFormatError as err:
                absent.append(("mesh", str(err)))
        dense = dense_metrics(points, None, region).model_copy(update={"mesh": mesh})
        if region is None and points is not None:
            absent.append(("dense_on_object_share", NO_REGION))
    if outputs.textured_mesh is not None:
        try:
            textured = read_obj(outputs.textured_mesh, frame=outputs.mesh_frame)
            texture = texture_metrics(textured, _load_textures(outputs.textured_mesh, textured))
        except (OSError, OutputFormatError) as err:
            absent.append(("texture", str(err)))
    return Metrics(
        sparse=sparse,
        dense=dense,
        texture=texture,
        absent=tuple(absent),
        region_version=region_version if region is not None else None,
    )


# --- deltas ---------------------------------------------------------------------------------


class MetricDelta(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    value: float
    parent_value: float

    @property
    def delta(self) -> float:
        return self.value - self.parent_value


class MetricDeltas(BaseModel):
    """This experiment's metrics against its parent's, by name."""

    model_config = _MODEL_CONFIG

    parent: int
    changes: tuple[MetricDelta, ...] = ()
    # Metrics only one side has (a stage the other did not reach, a region it lacked).
    only_here: tuple[str, ...] = ()
    only_parent: tuple[str, ...] = ()

    @field_validator("changes")
    @classmethod
    def _sorted(cls, changes: tuple[MetricDelta, ...]) -> tuple[MetricDelta, ...]:
        return tuple(sorted(changes, key=lambda c: c.name))


def metric_deltas(
    metrics: Iterable[tuple[str, float]], parent_metrics: Iterable[tuple[str, float]], parent: int
) -> MetricDeltas:
    here, there = dict(metrics), dict(parent_metrics)
    return MetricDeltas(
        parent=parent,
        changes=tuple(
            MetricDelta(name=n, value=here[n], parent_value=there[n]) for n in here if n in there
        ),
        only_here=tuple(sorted(set(here) - set(there))),
        only_parent=tuple(sorted(set(there) - set(here))),
    )


# --- for an experiment ----------------------------------------------------------------------


class ExperimentMetrics(BaseModel):
    """What evaluating an experiment's outputs gives: its metrics and the change from its parent."""

    model_config = _MODEL_CONFIG

    experiment: int
    metrics: Metrics
    deltas: MetricDeltas | None = None
    # Why there are no deltas, when the experiment has a parent.
    deltas_absent: str | None = None
    # The run's own warnings (a low share of views registered), for evaluation to weigh.
    warnings: tuple[str, ...] = ()

    def evaluation(self, hypothesis_held: HypothesisHeld | None = None) -> Evaluation:
        return Evaluation(metrics=self.metrics.headline(), hypothesis_held=hypothesis_held)


def run_metrics(
    run_dir: Path,
    *,
    region: ObjectRegion | None = None,
    install: MeshroomInstall | None = None,
    run: Run = subprocess.run,
) -> Metrics:
    """Metrics from the outputs of the run in `run_dir`, located through its resolved folders."""
    outputs = locate_outputs(run_folders(run_dir))
    return compute_metrics(
        outputs, run_dir / EVALUATION_DIR, region=region, install=install, run=run
    )


def _parent_metrics(
    job: Job, experiment: Experiment, **kwargs: Any
) -> tuple[tuple[tuple[str, float], ...] | None, str | None]:
    if experiment.parent is None:
        return None, None
    parent = get_experiment(job, experiment.parent)
    if parent.evaluation is not None and parent.evaluation.metrics:
        return parent.evaluation.metrics, None
    if parent.run is None:
        return None, f"parent experiment {parent.id} never ran"
    try:
        return run_metrics(Path(parent.run.run_dir), **kwargs).headline(), None
    except (OSError, ValueError, ConversionError) as err:
        # OutputFormatError is a ValueError; so is an unreadable run plan.
        return None, f"parent experiment {parent.id}'s outputs are unreadable: {err}"


def evaluate_experiment(
    job: Job,
    experiment_id: int,
    *,
    region: ObjectRegion | None = None,
    install: MeshroomInstall | None = None,
    run: Run = subprocess.run,
) -> ExperimentMetrics:
    """Metrics for a run experiment and their deltas from its parent; record with `.evaluation()`.

    The parent's recorded metrics are used when it was evaluated, else they are computed from
    its outputs with the same region.
    """
    experiment = get_experiment(job, experiment_id)
    if experiment.run is None:
        raise ValueError(f"experiment {experiment_id} has not run, so it has no outputs")
    metrics = run_metrics(Path(experiment.run.run_dir), region=region, install=install, run=run)
    parent_metrics, why = _parent_metrics(job, experiment, region=region, install=install, run=run)
    deltas = None
    if parent_metrics is not None and experiment.parent is not None:
        deltas = metric_deltas(metrics.headline(), parent_metrics, experiment.parent)
    return ExperimentMetrics(
        experiment=experiment_id,
        metrics=metrics,
        deltas=deltas,
        deltas_absent=why,
        warnings=experiment.result.warnings if experiment.result else (),
    )
