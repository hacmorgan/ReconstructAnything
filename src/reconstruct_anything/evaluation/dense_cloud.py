"""The fused dense cloud: Meshroom's filtered depth maps as one coloured point cloud (Task 32).

On the xylophone captures this kept thin, weakly seen parts (a vibraphone's short resonator
tubes) that both Meshroom's Meshing and OpenMVS lost, so it is an output in its own right.

**Depth convention.** DepthMapFilter writes `<viewId>_depthMap.exr`, channel `Y`, at the depth
maps' resolution (the image size over DepthMap.downscale). A value is the **Euclidean distance
from the camera centre along the pixel's ray**, not the camera-z depth: on the redux capture the
ray reading put a view's points a median 5 mm from the sparse points, the z reading 58 mm.
Pixels without a depth hold 0 or less.

**Back-projection.** Each depth map is a pinhole camera at its own resolution: the solved
camera scaled by `width / intrinsic width` (focal length and principal point alike), pixel
centres at `(x + 0.5, y + 0.5)` (the full-resolution convention the export to OpenMVS uses).
The undistorted images PrepareDenseScene wrote give each point its colour (linear light, encoded
as sRGB).

**Fusion.** Points are merged on a voxel grid: a voxel's point is the mean of its samples, and
it is kept only when at least `min_views` different depth maps put a sample in it. Three (the
default) keeps the redux capture's thin legs and tubes; two left a halo of floaters around the
instruments (docs/devtools/spikes/2026-10-openmvs.md). The default voxel is 1.5 depth-map
pixels at the median depth.

**Highest similarity cost.** With `max_sim` (a tuning commit's fused-cloud setting), a sample
is dropped before merging when its similarity cost in DepthMap's unfiltered `<viewId>_simMap.exr`
(channel `Y`, on the filtered maps' pixel grid) is above `max_sim`. Lower costs are better
matches. A non-finite cost counts as above.

The cloud of a run is written once next to the run's other evaluation files and named by the
digest of what made it (the node folders, voxel, support and any `max_sim`), so it is reused
while they are. Without `max_sim` the digest is the one clouds had before the setting existed.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .._files import write_atomic
from ..alicevision import (
    PointCloud,
    SfmData,
    SfmIntrinsic,
    SfmPose,
    read_ply_points,
    read_sfm_json,
)
from ..engine.openmvs.export import ExportError, linear_to_srgb8, read_exr_channels
from ..engine.stages import NODES
from ..experiments.node_status import SUCCESS, node_status
from ..job import Job
from .evidence import Artefact
from .outputs import OutputFormatError, run_folders

DEPTH_SUFFIX = "_depthMap.exr"
SIM_SUFFIX = "_simMap.exr"
FUSED_DIR = "evaluation"
DEFAULT_MIN_VIEWS = 3
DEFAULT_VOXEL_PIXELS = 1.5
FUSION_SCHEME = 1
DEPTH_NODE = "DepthMapFilter_1"
SIM_NODE = "DepthMap_1"
IMAGES_NODE = "PrepareDenseScene_1"
SFM_NODE = "ConvertSfMFormat_1"

_BITS = 21
_OFFSET = 1 << (_BITS - 1)
_MASK = (1 << _BITS) - 1


class FusionError(ValueError):
    """The depth maps cannot be fused; the message says why."""


@dataclass(frozen=True)
class DepthCamera:
    """A solved camera at a depth map's resolution."""

    rotation_c2w: np.ndarray
    centre: np.ndarray
    f: float
    cx: float
    cy: float

    @classmethod
    def scaled(cls, intrinsic: SfmIntrinsic, pose: SfmPose, width: int) -> DepthCamera:
        s = width / intrinsic.width
        return cls(
            rotation_c2w=np.asarray(pose.rotation_c2w, dtype=np.float64),
            centre=np.asarray(pose.centre, dtype=np.float64),
            f=intrinsic.focal_px * s,
            cx=(intrinsic.width / 2 + intrinsic.principal_point[0]) * s,
            cy=(intrinsic.height / 2 + intrinsic.principal_point[1]) * s,
        )


def back_project(depth: np.ndarray, camera: DepthCamera) -> tuple[np.ndarray, np.ndarray]:
    """World points of a depth map's valid pixels, and their `(row, column)` indices.

    `depth` is the distance along each pixel's ray (see the module docstring).
    """
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
    distance = depth[rows, cols].astype(np.float64)
    rays = np.stack(
        [
            (cols + 0.5 - camera.cx) / camera.f,
            (rows + 0.5 - camera.cy) / camera.f,
            np.ones_like(distance),
        ],
        axis=1,
    )
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    points = camera.centre + (rays * distance[:, None]) @ camera.rotation_c2w.T
    return points, np.stack([rows, cols], axis=1)


@dataclass(frozen=True)
class FusedCloud:
    points: np.ndarray  # (N, 3) float64, SfM frame
    colors: np.ndarray  # (N, 3) uint8
    samples: int
    views: int
    voxel: float
    min_views: int
    view_ids: tuple[str, ...] = ()

    def cloud(self) -> PointCloud:
        return PointCloud(self.points, self.colors)


def _pack(index: np.ndarray) -> np.ndarray:
    shifted = index + _OFFSET
    return (shifted[:, 0] << (2 * _BITS)) | (shifted[:, 1] << _BITS) | shifted[:, 2]


def voxel_merge(
    points: np.ndarray,
    colors: np.ndarray,
    views: np.ndarray,
    voxel: float,
    min_views: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean point and colour per voxel seen by at least `min_views` distinct views."""
    if voxel <= 0:
        raise FusionError(f"voxel size must be positive, got {voxel}")
    if len(points) == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.uint8)
    index = np.floor(points / voxel).astype(np.int64)
    inside = np.all(np.abs(index) < _OFFSET, axis=1)
    keys = _pack(index[inside])
    points, colors, views = points[inside], colors[inside], views[inside]
    order = np.lexsort((views, keys))
    keys, views = keys[order], views[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    new_view = np.r_[True, (keys[1:] != keys[:-1]) | (views[1:] != views[:-1])]
    distinct = np.add.reduceat(new_view.astype(np.int64), starts)
    counts = np.diff(np.r_[starts, len(keys)])
    sums = np.add.reduceat(points[order].astype(np.float64), starts, axis=0)
    colour_sums = np.add.reduceat(colors[order].astype(np.float64), starts, axis=0)
    keep = distinct >= min_views
    mean = sums[keep] / counts[keep, None]
    colour = np.clip(colour_sums[keep] / counts[keep, None] + 0.5, 0, 255).astype(np.uint8)
    return mean, colour


def _depth_views(sfm: SfmData, depth_folder: Path) -> list:
    return [v for v in sfm.registered if (depth_folder / f"{v.view_id}{DEPTH_SUFFIX}").is_file()]


def default_voxel(
    sfm: SfmData, depth_folder: Path, *, pixels: float = DEFAULT_VOXEL_PIXELS
) -> float:
    """`pixels` depth-map pixels at the median depth, over a sample of the depth maps."""
    views = _depth_views(sfm, depth_folder)
    if not views:
        raise FusionError(f"no depth maps in {depth_folder}")
    footprints = []
    for view in views[:: max(1, len(views) // 8)]:
        (depth,) = _read(depth_folder / f"{view.view_id}{DEPTH_SUFFIX}", ("Y",))
        valid = depth[np.isfinite(depth) & (depth > 0)]
        if valid.size:
            camera = DepthCamera.scaled(
                sfm.intrinsic(view.intrinsic_id), sfm.poses[view.pose_id], depth.shape[1]
            )
            footprints.append(float(np.median(valid)) / camera.f)
    if not footprints:
        raise FusionError(f"the depth maps in {depth_folder} hold no depths")
    return pixels * float(np.median(footprints))


def _read(path: Path, names: Sequence[str]) -> list[np.ndarray]:
    try:
        return read_exr_channels(path, names)
    except ExportError as err:
        raise FusionError(str(err)) from None


def view_colours(
    images_folder: Path, view_id: str, pixels: np.ndarray, depth_shape: tuple[int, ...]
) -> np.ndarray:
    """The sRGB colour of each depth-map pixel `(row, column)` from the view's undistorted
    image, or mid grey when PrepareDenseScene wrote none."""
    image = images_folder / f"{view_id}.exr"
    if not image.is_file():
        return np.full((len(pixels), 3), 128, dtype=np.uint8)
    rgb = np.stack(_read(image, ("R", "G", "B")), axis=2)
    sy, sx = rgb.shape[0] / depth_shape[0], rgb.shape[1] / depth_shape[1]
    rows = np.minimum((pixels[:, 0] * sy + sy / 2).astype(np.int64), rgb.shape[0] - 1)
    cols = np.minimum((pixels[:, 1] * sx + sx / 2).astype(np.int64), rgb.shape[1] - 1)
    return linear_to_srgb8(rgb[rows, cols])


def _within_sim(depth: np.ndarray, sim_path: Path, max_sim: float) -> np.ndarray:
    """`depth` with every pixel whose similarity cost is above `max_sim` cleared."""
    if not sim_path.is_file():
        raise FusionError(f"{sim_path} is missing: a highest similarity cost needs DepthMap's maps")
    (sim,) = _read(sim_path, ("Y",))
    if sim.shape != depth.shape:
        raise FusionError(
            f"{sim_path} is {sim.shape[1]}x{sim.shape[0]} but its filtered depth map is "
            f"{depth.shape[1]}x{depth.shape[0]}"
        )
    # In float64, as the viewer and the package histograms compare: numpy would otherwise cast
    # max_sim to float32 and keep a cost a hair above it.
    return np.where(sim.astype(np.float64) <= max_sim, depth, 0.0)


def fuse_depth_maps(
    sfm: SfmData,
    depth_folder: Path,
    images_folder: Path,
    *,
    voxel: float | None = None,
    min_views: int = DEFAULT_MIN_VIEWS,
    max_sim: float | None = None,
    sim_folder: Path | None = None,
) -> FusedCloud:
    """Fuse every registered view's filtered depth map (see the module docstring); with
    `max_sim`, only samples whose similarity cost in `sim_folder` is at most `max_sim`."""
    views = _depth_views(sfm, depth_folder)
    if not views:
        raise FusionError(f"no depth maps for the solve's registered views in {depth_folder}")
    if max_sim is not None and sim_folder is None:
        raise FusionError("a highest similarity cost needs the folder of DepthMap's maps")
    voxel = default_voxel(sfm, depth_folder) if voxel is None else voxel
    all_points, all_colors, all_views = [], [], []
    for k, view in enumerate(views):
        (depth,) = _read(depth_folder / f"{view.view_id}{DEPTH_SUFFIX}", ("Y",))
        if max_sim is not None:
            assert sim_folder is not None
            depth = _within_sim(depth, sim_folder / f"{view.view_id}{SIM_SUFFIX}", max_sim)
        camera = DepthCamera.scaled(
            sfm.intrinsic(view.intrinsic_id), sfm.poses[view.pose_id], depth.shape[1]
        )
        points, pixels = back_project(depth, camera)
        colors = view_colours(images_folder, view.view_id, pixels, depth.shape)
        all_points.append(points.astype(np.float32))
        all_colors.append(colors)
        all_views.append(np.full(len(points), k, dtype=np.int32))
    points = np.concatenate(all_points)
    merged, colors = voxel_merge(
        points, np.concatenate(all_colors), np.concatenate(all_views), voxel, min_views
    )
    return FusedCloud(
        points=merged,
        colors=colors,
        samples=len(points),
        views=len(views),
        voxel=voxel,
        min_views=min_views,
        view_ids=tuple(v.view_id for v in views),
    )


def write_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    """A binary little-endian PLY of coloured vertices, written atomically."""
    record = np.empty(
        len(points),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    record["x"], record["y"], record["z"] = np.asarray(points, dtype=np.float64).T
    record["red"], record["green"], record["blue"] = np.asarray(colors).T
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".ply")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header.encode("ascii"))
            f.write(record.tobytes())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


@dataclass(frozen=True)
class FusedOutput:
    path: Path
    points: int
    voxel: float
    min_views: int
    reused: bool


def fused_cloud_path(
    run_dir: Path,
    folders: dict[str, Path],
    voxel: float | None,
    min_views: int,
    *,
    max_sim: float | None = None,
) -> Path:
    nodes = (DEPTH_NODE, IMAGES_NODE, SFM_NODE)
    identity: dict[str, object] = {
        "scheme": FUSION_SCHEME,
        "folders": {n: str(folders[n]) for n in nodes},
        "voxel": voxel,
        "min_views": min_views,
    }
    # Added only when set: clouds fused before max_sim existed keep their digest and are reused.
    if max_sim is not None:
        identity["folders"] = {n: str(folders[n]) for n in (*nodes, SIM_NODE)}
        identity["max_sim"] = max_sim
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    return run_dir / FUSED_DIR / f"fused_dense_cloud-{digest}.ply"


def fuse_run(
    run_dir: Path,
    *,
    voxel: float | None = None,
    min_views: int = DEFAULT_MIN_VIEWS,
    max_sim: float | None = None,
) -> FusedOutput:
    """The fused cloud of the run in `run_dir`, made once; FusionError if it cannot be made.

    The node folders are the run's own (its plan) and must be SUCCESS: a cancelled or failed
    DepthMapFilter leaves a partial set of maps, and a cloud of those must never be kept. With
    `max_sim`, DepthMap's folder must be SUCCESS too. A cloud is reused only while the views
    that have depth maps are the ones it was fused from.
    """
    folders = run_folders(run_dir)
    problems = []
    nodes = (DEPTH_NODE, IMAGES_NODE, SFM_NODE)
    for node in nodes if max_sim is None else (*nodes, SIM_NODE):
        if node not in folders:
            problems.append(f"no {node}")
            continue
        state = node_status(node, NODES[node].type, folders[node]).state
        if state != SUCCESS:
            problems.append(f"{node} is {state}")
    if problems:
        raise FusionError(
            f"cannot fuse the run in {run_dir}: {'; '.join(problems)} (fusing needs a finished "
            "Meshroom dense run)"
        )
    try:
        sfm = read_sfm_json(folders[SFM_NODE] / "sfm.json")
    except OutputFormatError as err:
        raise FusionError(str(err)) from None
    path = fused_cloud_path(run_dir, folders, voxel, min_views, max_sim=max_sim)
    reused = _reusable(path, sfm, folders, min_views)
    if reused is not None:
        return reused
    fused = fuse_depth_maps(
        sfm,
        folders[DEPTH_NODE],
        folders[IMAGES_NODE],
        voxel=voxel,
        min_views=min_views,
        max_sim=max_sim,
        sim_folder=folders.get(SIM_NODE),
    )
    write_ply(path, fused.points, fused.colors)
    record: dict[str, object] = {
        "points": len(fused.points),
        "samples": fused.samples,
        "views": fused.views,
        "view_ids": list(fused.view_ids),
        "voxel": fused.voxel,
        "min_views": min_views,
        "scheme": FUSION_SCHEME,
    }
    if max_sim is not None:
        record["max_sim"] = max_sim
    write_atomic(path.with_suffix(".json"), json.dumps(record).encode())
    return FusedOutput(path, len(fused.points), fused.voxel, min_views, reused=False)


def _reusable(
    path: Path, sfm: SfmData, folders: dict[str, Path], min_views: int
) -> FusedOutput | None:
    """The cloud at `path` if it was fused from the views that now have depth maps."""
    meta = path.with_suffix(".json")
    if not (path.is_file() and meta.is_file()):
        return None
    present = tuple(v.view_id for v in _depth_views(sfm, folders[DEPTH_NODE]))
    try:
        known = json.loads(meta.read_text())
        if tuple(known["view_ids"]) == present:
            return FusedOutput(
                path, int(known["points"]), float(known["voxel"]), min_views, reused=True
            )
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def fused_points(
    run_dir: Path, folders: dict[str, Path], *, max_sim: float | None = None
) -> tuple[np.ndarray, str]:
    """The points of the run's fused cloud at the default voxel and support, and where they
    came from. Reads the cloud `fuse_run` made, if it is there and current; otherwise fuses
    in memory with the same parameters and writes nothing. The caller checks the folders are
    SUCCESS. FusionError or OutputFormatError if it cannot be had."""
    try:
        sfm = read_sfm_json(folders[SFM_NODE] / "sfm.json")
    except OutputFormatError as err:
        raise FusionError(str(err)) from None
    path = fused_cloud_path(run_dir, folders, None, DEFAULT_MIN_VIEWS, max_sim=max_sim)
    if _reusable(path, sfm, folders, DEFAULT_MIN_VIEWS) is not None:
        return read_ply_points(path).points, f"its fused cloud {path}"
    fused = fuse_depth_maps(
        sfm,
        folders[DEPTH_NODE],
        folders[IMAGES_NODE],
        max_sim=max_sim,
        sim_folder=folders.get(SIM_NODE),
    )
    # float32, as the cloud file holds them, so both routes give the same distances.
    return fused.points.astype(np.float32), "its fused cloud (fused in memory)"


def fused_artefact(job: Job, output: FusedOutput) -> Artefact:
    """The fused cloud as an evidence artefact (`fused_dense_cloud:meshroom`), for
    `evidence.collect_evidence`."""
    return Artefact.of(job, "fused_dense_cloud", output.path, engine="meshroom")
