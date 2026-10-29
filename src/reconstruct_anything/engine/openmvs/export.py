"""Meshroom's solve as a COLMAP dense workspace, the input OpenMVS's `InterfaceCOLMAP` reads.

The workspace holds `images/<viewId>.jpg` (PrepareDenseScene's undistorted EXRs, linear light,
encoded as sRGB JPEGs) and the text model in `sparse/`:

- `cameras.txt`: one `PINHOLE` camera per intrinsic. The images are undistorted, so the
  intrinsic's distortion is gone and only `fx = fy = focal_px` (the long image side spans the
  long sensor side; `alicevision.SfmIntrinsic.focal_px`) and the principal point remain. The
  principal point is AliceVision's offset from the image centre added to `(w/2, h/2)`, the same
  pixel convention the renderer uses for solved cameras (`render.cameras`).
- `images.txt`: per registered view, its world-to-camera rotation as a unit quaternion
  `(qw, qx, qy, qz)` and translation `t = -R C`, its camera and file name; then its 2D points.
  Each 2D point is its landmark projected into the undistorted pinhole camera, not the
  observation AliceVision stored (that is in distorted pixels, which these images no longer
  are); OpenMVS reads only which images see a point.
- `points3D.txt`: each landmark seen by at least two registered views, its colour and its track.

Coordinates stay in the SfM frame, so everything OpenMVS writes back is in the SfM frame too.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import OpenEXR
from PIL import Image

from ...alicevision import OutputFormatError, SfmData, SfmIntrinsic, SfmPose, sfm_from_json

IMAGES_DIR = "images"
SPARSE_DIR = "sparse"
JPEG_QUALITY = 95


class ExportError(ValueError):
    """The solve or its undistorted images cannot be written as a COLMAP workspace."""


@dataclass(frozen=True)
class ExportSummary:
    images: int
    points: int
    # (viewId, why) for registered views left out.
    skipped: tuple[tuple[str, str], ...] = ()


def rotation_to_quaternion(r: np.ndarray) -> tuple[float, float, float, float]:
    """`(w, x, y, z)` of a proper rotation matrix, with `w >= 0` (COLMAP's convention)."""
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0:
        s = 2.0 * math.sqrt(1.0 + trace)
        q = (s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s)
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = ((r[2, 1] - r[1, 2]) / s, s / 4, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s)
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = ((r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, s / 4, (r[1, 2] + r[2, 1]) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = ((r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, s / 4)
    norm = math.sqrt(sum(v * v for v in q))
    sign = -1.0 if q[0] < 0 else 1.0
    w, x, y, z = (sign * v / norm for v in q)
    return w, x, y, z


def quaternion_to_rotation(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _n(value: float) -> str:
    return repr(float(value))


def pinhole(intrinsic: SfmIntrinsic) -> tuple[float, float, float, float]:
    """`(fx, fy, cx, cy)` of an undistorted intrinsic, in full-resolution pixels."""
    if intrinsic.pixel_ratio != 1.0:
        raise ExportError(
            f"intrinsic {intrinsic.intrinsic_id}: pixelRatio {intrinsic.pixel_ratio} is not "
            "supported"
        )
    f = intrinsic.focal_px
    return (
        f,
        f,
        intrinsic.width / 2 + intrinsic.principal_point[0],
        intrinsic.height / 2 + intrinsic.principal_point[1],
    )


def world_to_camera(pose: SfmPose) -> tuple[np.ndarray, np.ndarray]:
    """`(R, t)` with `X_cam = R X_world + t`."""
    r = np.asarray(pose.rotation_c2w, dtype=np.float64).T
    return r, -r @ np.asarray(pose.centre, dtype=np.float64)


def linear_to_srgb8(rgb: np.ndarray) -> np.ndarray:
    """Linear-light floats to 8-bit sRGB."""
    v = np.clip(np.nan_to_num(rgb, nan=0.0), 0.0, 1.0)
    v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(v, 1 / 2.4) - 0.055)
    return (v * 255 + 0.5).astype(np.uint8)


def read_exr_channels(path: Path, names: Sequence[str]) -> list[np.ndarray]:
    """The named float channels of an EXR, each (H, W) float32."""
    try:
        with OpenEXR.File(str(path), separate_channels=True) as f:
            channels = f.channels()
            return [np.asarray(channels[n].pixels, dtype=np.float32) for n in names]
    except KeyError as err:
        raise ExportError(f"{path} has no channel {err}") from None
    except Exception as err:  # OpenEXR raises bare RuntimeError/OSError subclasses
        raise ExportError(f"{path} is not a readable EXR: {err}") from None


def _structure(raw: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    structure = raw.get("structure", [])
    if not isinstance(structure, list):
        raise ExportError("the SfM JSON's structure is not a list")
    return structure


def write_colmap_model(
    sfm: SfmData, structure: Sequence[Mapping[str, Any]], sparse: Path, views: Sequence[str]
) -> int:
    """Write `cameras.txt`, `images.txt` and `points3D.txt` for `views`; the point count."""
    sparse.mkdir(parents=True, exist_ok=True)
    chosen = [v for v in sfm.registered if v.view_id in set(views)]
    camera_ids: dict[str, int] = {}
    lines = ["# Camera list: CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]"]
    for view in chosen:
        if view.intrinsic_id in camera_ids:
            continue
        intrinsic = sfm.intrinsic(view.intrinsic_id)
        camera_ids[view.intrinsic_id] = len(camera_ids) + 1
        fx, fy, cx, cy = pinhole(intrinsic)
        lines.append(
            f"{camera_ids[view.intrinsic_id]} PINHOLE {intrinsic.width} {intrinsic.height} "
            f"{_n(fx)} {_n(fy)} {_n(cx)} {_n(cy)}"
        )
    (sparse / "cameras.txt").write_text("\n".join(lines) + "\n")

    image_ids = {v.view_id: k for k, v in enumerate(chosen, 1)}
    cameras = {
        v.view_id: (*world_to_camera(sfm.poses[v.pose_id]), pinhole(sfm.intrinsic(v.intrinsic_id)))
        for v in chosen
    }
    points_2d: dict[str, list[tuple[float, float, int]]] = {v.view_id: [] for v in chosen}
    tracks: list[tuple[int, np.ndarray, tuple[int, int, int], list[tuple[int, int]]]] = []
    for index, landmark in enumerate(structure):
        x = sfm.landmarks[index]
        seen = []
        for observation in landmark.get("observations", ()):
            view_id = str(observation.get("observationId"))
            if view_id not in cameras or view_id in (s for s, _, _ in seen):
                continue
            r, t, (fx, fy, cx, cy) = cameras[view_id]
            cam = r @ x + t
            if cam[2] <= 0:
                continue
            seen.append((view_id, fx * cam[0] / cam[2] + cx, fy * cam[1] / cam[2] + cy))
        if len(seen) < 2:
            continue
        point_id = len(tracks) + 1
        track = []
        for view_id, u, v in seen:
            track.append((image_ids[view_id], len(points_2d[view_id])))
            points_2d[view_id].append((u, v, point_id))
        colour = (128, 128, 128)
        if sfm.landmark_colors is not None:
            colour = tuple(int(c) for c in sfm.landmark_colors[index])  # type: ignore[assignment]
        tracks.append((point_id, x, colour, track))

    lines = ["# Image list: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME, then POINTS2D[]"]
    for view in chosen:
        r, t, _ = cameras[view.view_id]
        q = rotation_to_quaternion(r)
        lines.append(
            f"{image_ids[view.view_id]} {' '.join(_n(v) for v in q)} "
            f"{' '.join(_n(v) for v in t)} {camera_ids[view.intrinsic_id]} "
            f"{view.view_id}.jpg"
        )
        lines.append(" ".join(f"{_n(u)} {_n(v)} {p}" for u, v, p in points_2d[view.view_id]))
    (sparse / "images.txt").write_text("\n".join(lines) + "\n")

    lines = ["# 3D point list: POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)"]
    for point_id, x, (red, green, blue), track in tracks:
        pairs = " ".join(f"{i} {k}" for i, k in track)
        lines.append(f"{point_id} {_n(x[0])} {_n(x[1])} {_n(x[2])} {red} {green} {blue} 0 {pairs}")
    (sparse / "points3D.txt").write_text("\n".join(lines) + "\n")
    return len(tracks)


def export_workspace(sfm_json: Path, undistorted: Path, workspace: Path) -> ExportSummary:
    """Write `workspace` from an SfM JSON and PrepareDenseScene's `<viewId>.exr` folder.

    Every registered view needs its undistorted image at its intrinsic's size; one without is
    left out and reported. Fewer than two usable views is an error.
    """
    try:
        raw = json.loads(sfm_json.read_text())
        sfm = sfm_from_json(raw, str(sfm_json))
    except (OSError, ValueError) as err:
        if isinstance(err, OutputFormatError):
            raise ExportError(str(err)) from None
        raise ExportError(f"{sfm_json} is not readable SfM JSON: {err}") from None
    images = workspace / IMAGES_DIR
    images.mkdir(parents=True, exist_ok=True)
    used: list[str] = []
    skipped: list[tuple[str, str]] = []
    for view in sfm.registered:
        source = undistorted / f"{view.view_id}.exr"
        if not source.is_file():
            skipped.append((view.view_id, f"no undistorted image {source.name}"))
            continue
        rgb = np.stack(read_exr_channels(source, ("R", "G", "B")), axis=2)
        intrinsic = sfm.intrinsic(view.intrinsic_id)
        if rgb.shape[:2] != (intrinsic.height, intrinsic.width):
            skipped.append(
                (
                    view.view_id,
                    f"undistorted image is {rgb.shape[1]}x{rgb.shape[0]}, its intrinsic "
                    f"{intrinsic.width}x{intrinsic.height}",
                )
            )
            continue
        Image.fromarray(linear_to_srgb8(rgb)).save(
            images / f"{view.view_id}.jpg", quality=JPEG_QUALITY
        )
        used.append(view.view_id)
    if len(used) < 2:
        raise ExportError(
            f"not enough views: only {len(used)} registered view(s) have undistorted images in "
            f"{undistorted}; OpenMVS needs at least two"
        )
    points = write_colmap_model(sfm, _structure(raw), workspace / SPARSE_DIR, used)
    return ExportSummary(images=len(used), points=points, skipped=tuple(skipped))
