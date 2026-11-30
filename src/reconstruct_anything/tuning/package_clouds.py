"""Dense-cloud tuning packages (see `package` for the format).

**Meshroom dense cloud.** Every unfiltered depth pixel with a depth above 0 (`DepthMap_1`),
back-projected as `evaluation.dense_cloud` does, with its unfiltered similarity (`DepthMap_1`)
and its consistent-camera count (`DepthMapFilter_1`'s nmod map), which together decide exactly
what DepthMapFilter keeps (`depth_filter.filter_keeps`).

**OpenMVS dense cloud.** DensifyPointCloud's points with the number of views of each.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..alicevision import OutputFormatError, read_ply_points, read_ply_view_counts, read_sfm_json
from ..engine.openmvs.export import ExportError, read_exr_channels
from ..engine.stages import DenseEngine
from ..evaluation.dense_cloud import (
    DEPTH_SUFFIX,
    DepthCamera,
    FusionError,
    back_project,
    view_colours,
)
from ..evaluation.outputs import OPENMVS_CLOUD_NODE, SFM_JSON_NODE
from .depth_filter import filter_keeps
from .knobs import StoppingPoint
from .package import (
    KnobInfo,
    PackageError,
    _Builder,
    _Built,
    _Context,
    _info,
    _integer_thresholds,
    _thin,
    _thinning_note,
)

UNFILTERED_NODE = "DepthMap_1"
FILTER_NODE = "DepthMapFilter_1"
IMAGES_NODE = "PrepareDenseScene_1"
SIM_SUFFIX = "_simMap.exr"
NMOD_SUFFIX = "_nmodMap.png"
SIM_THRESHOLDS = 200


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
    # A mismatch would pair points with other pixels' scores, so the preview would lie.
    if not len(position) == len(shown_nmod) == len(shown_sim):
        raise PackageError(
            f"cannot build the dense-cloud package of experiment {context.experiment}: it has "
            f"{len(position):,} positions but {len(shown_nmod):,} consistent-camera counts and "
            f"{len(shown_sim):,} similarities"
        )
    return _Built(
        kind="points",
        items_full=full,
        items_shown=len(position),
        arrays=(
            ("position", position),
            ("color", np.concatenate(colours)),
            ("nmod", shown_nmod),
            ("sim", shown_sim.astype(np.float32)),
        ),
        knobs=_meshroom_knobs(context, sim, nmod),
        notes=(
            "The points are depth-map pixels before DepthMapFilter. The preview is exact about "
            "which of them the filter keeps, not about how Meshing then fuses them. max-sim is "
            "exact about which depth samples enter the tool's fused cloud; the fusion then "
            "keeps only voxels that min_views depth maps reach, so the fused cloud has fewer "
            "points than the preview keeps.",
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
    grey: tuple[str, ...] = ()
    if colours is None:
        colours = np.full((full, 3), 128, dtype=np.uint8)
        grey = (f"{ply.name} has no colours, so its points are shown grey.",)
    chosen = _thin(full, context.budget, context.digest)
    pick = slice(None) if chosen is None else chosen
    (knob,) = context.knobs
    shown = len(cloud.points[pick])
    return _Built(
        kind="points",
        items_full=full,
        items_shown=shown,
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
        notes=(*grey, *_thinning_note(shown, full, "points")),
    )


CLOUD_BUILDERS: dict[tuple[DenseEngine, StoppingPoint], _Builder] = {
    ("meshroom", "dense-cloud"): _Builder(
        nodes=(UNFILTERED_NODE, FILTER_NODE, IMAGES_NODE, SFM_JSON_NODE),
        budget="max_points",
        build=_meshroom_cloud,
        # The committed max_sim is the max-sim knob's stock.
        uses_max_sim=True,
    ),
    ("openmvs", "dense-cloud"): _Builder(
        nodes=(OPENMVS_CLOUD_NODE,), budget="max_points", build=_openmvs_cloud
    ),
}
