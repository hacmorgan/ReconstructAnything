"""Mesh tuning packages (see `package` for the format).

**Meshroom mesh.** The Meshing node's own mesh (`Meshing_1/mesh.obj`), before MeshFiltering,
flipped from Meshroom's OBJ frame to the SfM frame. Each face has its `edge_ratio` (what
MeshFiltering's large-triangle factor cuts) and its `cloud_distance` to the tool's fused cloud
with the experiment's committed max_sim, the cloud a cut measures against. The cloud file is
read when `fuse_run` has made it; otherwise the cloud is fused in memory and nothing is written.

**OpenMVS mesh.** RefineMesh's `refined.obj` (already in the SfM frame), with each face's
`cloud_distance` to DensifyPointCloud's `scene_dense.ply`.

**Simplification.** Scores and histograms are computed on the full mesh. Above the face budget
the mesh is decimated with `fast_simplification`, and each kept face takes the highest score of
the original faces whose centroids are nearest its own. Where decimation stops short of the
budget, faces are dropped at random to reach it, and a note says how many.
"""

from __future__ import annotations

from pathlib import Path

import fast_simplification
import numpy as np
from scipy.spatial import cKDTree

from ..alicevision import Mesh, MeshFrame, OutputFormatError, read_obj, read_ply_points
from ..engine.stages import DenseEngine
from ..evaluation.dense_cloud import DEPTH_NODE as FUSED_DEPTH_NODE
from ..evaluation.dense_cloud import IMAGES_NODE, FusionError, fused_points
from ..evaluation.dense_cloud import SIM_NODE as FUSED_SIM_NODE
from ..evaluation.outputs import (
    MESHING_NODE,
    OPENMVS_CLOUD_NODE,
    OPENMVS_MESH_NODE,
    SFM_JSON_NODE,
    locate_outputs,
)
from .knobs import Knob, StoppingPoint
from .package import KnobInfo, PackageError, _Builder, _Built, _Context, _info, _thin
from .scores import cloud_distance, edge_ratio

THRESHOLDS = 200
GREY = 128
# Original faces whose highest score each simplified face takes.
NEIGHBOURS = 4
SIMPLIFIED_NOTE = "the mesh shown is simplified; face counts come from the full mesh"
NEIGHBOUR_MAX_NOTE = (
    "Each face of the simplified mesh takes the highest score of the nearest full-mesh faces, "
    "so the preview may show slightly more removed than the full mesh would lose; the counts "
    "are exact."
)
MESHING_NOTE = (
    "The faces shown are Meshing's mesh, before MeshFiltering. A cut applies cloud distance to "
    "the run's filtered or textured mesh, so it may remove a little differently."
)


def _read_mesh(context: _Context, path: Path, frame: MeshFrame) -> Mesh:
    try:
        mesh = read_obj(path, texture_coords=False, frame=frame)
    except OutputFormatError as err:
        raise context.missing(str(err)) from None
    if len(mesh.faces) == 0:
        raise context.missing(f"{path} holds no faces")
    return mesh


def _meshroom_mesh(context: _Context) -> _Built:
    path = context.folders[MESHING_NODE] / "mesh.obj"
    if not path.is_file():
        raise context.missing(f"{path} is missing")
    mesh = _read_mesh(context, path, "meshroom_obj")
    try:
        # The cloud the cut measures against: fused with the committed max_sim, if any.
        cloud, where = fused_points(context.run_dir, context.folders, max_sim=context.max_sim)
    except (FusionError, OutputFormatError) as err:
        raise PackageError(
            f"cannot build the mesh package of experiment {context.experiment}: its fused cloud, "
            f"the reference for cloud distance, cannot be had: {err}"
        ) from None
    if len(cloud) == 0:
        raise PackageError(
            f"cannot build the mesh package of experiment {context.experiment}: {where} has no "
            "points to measure cloud distance from"
        )
    notes = [MESHING_NOTE]
    if context.max_sim is not None:
        notes.append(
            f"Cloud distance is measured to the fused cloud with the committed max_sim "
            f"{context.max_sim:g}, the cloud the cut uses."
        )
    return _mesh_package(context, mesh, cloud, with_edge_ratio=True, notes=tuple(notes))


def _openmvs_mesh(context: _Context) -> _Built:
    # Only the OpenMVS nodes: a Meshroom mesh in the same run would also be a `mesh` output.
    nodes = (OPENMVS_MESH_NODE, OPENMVS_CLOUD_NODE)
    outputs = locate_outputs({n: context.folders[n] for n in nodes})
    if outputs.mesh is None or outputs.dense_cloud_ply is None:
        raise context.missing("; ".join(reason for _, reason in outputs.unavailable))
    mesh = _read_mesh(context, outputs.mesh, outputs.mesh_frame)
    try:
        cloud = read_ply_points(outputs.dense_cloud_ply).points
    except OutputFormatError as err:
        raise context.missing(str(err)) from None
    if len(cloud) == 0:
        raise context.missing(f"{outputs.dense_cloud_ply} holds no points")
    return _mesh_package(context, mesh, cloud, with_edge_ratio=False)


def _mesh_package(
    context: _Context,
    mesh: Mesh,
    cloud: np.ndarray,
    *,
    with_edge_ratio: bool,
    notes: tuple[str, ...] = (),
) -> _Built:
    vertices, faces = mesh.vertices, mesh.faces
    full = len(faces)
    # float32 from the start, so the histograms count the values the browser thresholds.
    scores: dict[str, np.ndarray] = {}
    try:
        if with_edge_ratio:
            scores["edge_ratio"] = edge_ratio(vertices, faces).astype(np.float32)
        distance = cloud_distance(vertices, faces, cloud.astype(np.float64))
    except ValueError as err:
        raise PackageError(
            f"cannot build the mesh package of experiment {context.experiment}: {err}"
        ) from None
    scores["cloud_distance"] = distance.astype(np.float32)
    knobs = tuple(_mesh_knob(context, knob, scores[knob.score]) for knob in context.knobs)

    if full > context.budget:
        shown_vertices, shown_faces, dropped = _simplify(context, vertices, faces)
        scores = _carry_scores(vertices, faces, shown_vertices, shown_faces, scores)
        notes = (*notes, SIMPLIFIED_NOTE, NEIGHBOUR_MAX_NOTE)
        if dropped:
            notes = (
                *notes,
                f"Decimation stopped short of the {context.budget:,}-face budget, so "
                f"{dropped:,} of its faces were dropped at random; the mesh shown has holes "
                "there.",
            )
    else:
        shown_vertices, shown_faces = vertices, faces
    return _Built(
        kind="mesh",
        items_full=full,
        items_shown=len(shown_faces),
        arrays=(
            ("position", shown_vertices.astype(np.float32)),
            ("color", np.full((len(shown_vertices), 3), GREY, dtype=np.uint8)),
            ("index", shown_faces.astype(np.uint32)),
            *((name, values.astype(np.float32)) for name, values in scores.items()),
        ),
        knobs=knobs,
        notes=notes,
    )


def _mesh_knob(context: _Context, knob: Knob, values: np.ndarray) -> KnobInfo:
    """The knob over every face of the full mesh. Thresholds run from 0 to the 99.9th
    percentile, so a few extreme faces do not squash the slider."""
    # Compared as doubles, as the browser compares a float32 score with a slider value.
    ordered = np.sort(values.astype(np.float64))
    top = float(np.percentile(ordered, 99.9))
    full = len(ordered)
    if knob.keep == "below":
        stock = context.stocks[knob.id]
        thresholds = np.linspace(0.0, top, THRESHOLDS)
        if stock is not None:
            thresholds = np.append(thresholds, stock)
        thresholds = np.unique(thresholds)
        # A face goes at factor f > 0 when its score is f or more; factor 0 is off.
        removed = full - np.searchsorted(ordered, thresholds, side="left")
        removed[thresholds <= 0] = 0
        return _info(context, knob, list(zip(thresholds, removed, strict=True)))
    if knob.keep != "at-most":
        raise ValueError(
            f"mesh knob {knob.id} keeps {knob.keep}; mesh packages handle below and at-most"
        )
    maximum = top if top > 0 else knob.maximum
    thresholds = np.unique(np.linspace(0.0, maximum, THRESHOLDS))
    removed = full - np.searchsorted(ordered, thresholds, side="right")
    return _info(
        context, knob, list(zip(thresholds, removed, strict=True)), data_range=(0.0, maximum)
    )


def _simplify(
    context: _Context, vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """The mesh decimated to at most the face budget, and how many of the decimated faces
    were then dropped at random to reach it."""
    reduction = 1.0 - context.budget / len(faces)
    points, triangles = fast_simplification.simplify(
        points=vertices.astype(np.float32),
        triangles=faces.astype(np.int32),
        target_reduction=reduction,
    )
    # Decimation stops short of the target on a mesh it cannot collapse further.
    chosen = _thin(len(triangles), context.budget, context.digest)
    dropped = 0
    if chosen is not None:
        dropped = len(triangles) - len(chosen)
        triangles = triangles[chosen]
    return np.asarray(points, dtype=np.float64), np.asarray(triangles, dtype=np.int64), dropped


def _carry_scores(
    vertices: np.ndarray,
    faces: np.ndarray,
    shown_vertices: np.ndarray,
    shown_faces: np.ndarray,
    scores: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    original = vertices[faces].mean(axis=1)
    kept = shown_vertices[shown_faces].mean(axis=1)
    k = min(NEIGHBOURS, len(original))
    _, nearest = cKDTree(original).query(kept, k=k, workers=-1)
    nearest = nearest.reshape(len(kept), k)
    # The highest, not the mean: a junk face must still look like junk once simplified.
    return {name: values[nearest].max(axis=1) for name, values in scores.items()}


MESH_BUILDERS: dict[tuple[DenseEngine, StoppingPoint], _Builder] = {
    ("meshroom", "mesh"): _Builder(
        # The fused cloud's sources too: they decide the cloud distances.
        nodes=(MESHING_NODE, FUSED_DEPTH_NODE, IMAGES_NODE, SFM_JSON_NODE),
        budget="max_faces",
        build=_meshroom_mesh,
        uses_max_sim=True,
        max_sim_nodes=(FUSED_SIM_NODE,),
    ),
    ("openmvs", "mesh"): _Builder(
        nodes=(OPENMVS_MESH_NODE, OPENMVS_CLOUD_NODE),
        budget="max_faces",
        build=_openmvs_mesh,
    ),
}
