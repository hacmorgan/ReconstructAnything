"""AliceVision cameras and the convention that maps them onto rendered pixels (Spike 3).

Built from `..alicevision.SfmData` (the one SfM JSON parser):

- `pose.transform.rotation` read row-major is camera-to-world; world-to-camera is its transpose.
- `X_cam = R @ (X_world - C)` with OpenCV camera axes: x right, y down, z forward.
- `fx = SfmIntrinsic.focal_px`: the image's long side spans the sensor's long side (the sensor
  is stored landscape, also for portrait images). The principal point is an offset in pixels
  from the image centre.
- `radialk3` scales the normalised coordinates by `1 + k1 r² + k2 r⁴ + k3 r⁶`.
- Pixels are on the stored grid: EXIF orientation is never applied.

`project` is the numpy twin of the GLSL `project()` in `renderer.py`; keep the two in step.
"""

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Self

import numpy as np
from pydantic import BaseModel, ConfigDict, PositiveInt, model_validator

from ..alicevision import SfmData, SfmIntrinsic, SfmPose, SfmView, read_sfm_json

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

SUPPORTED_INTRINSIC_TYPES = frozenset({"pinhole"})
# Distortion type -> how many leading radial coefficients it carries.
SUPPORTED_DISTORTIONS: Mapping[str, int] = {"none": 0, "radialk1": 1, "radialk3": 3}
# Distortion is held constant past this many image diagonals (in normalised units): the k3
# polynomial folds back at large radii and would pull far-off geometry into the frame.
DISTORTION_RADIUS_LIMIT = 1.5
_ORTHONORMAL_TOLERANCE = 1e-4


class UnsupportedCameraModelError(ValueError):
    """An intrinsic this renderer cannot reproduce exactly (fisheye, brown, ...)."""


class Camera(BaseModel):
    """A posed pinhole camera at its full image resolution.

    Solved cameras come from `load_cameras`; synthetic ones (fixed views) from `look_at`.
    """

    model_config = _MODEL_CONFIG

    name: str
    width: PositiveInt
    height: PositiveInt
    # World to camera; rows are the camera's right, down and forward axes in world coordinates.
    rotation: Mat3
    centre: Vec3
    fx: float
    fy: float
    cx: float
    cy: float
    radial_k3: Vec3 = (0.0, 0.0, 0.0)
    image_path: str | None = None

    @model_validator(mode="after")
    def _proper_rotation(self) -> Self:
        r = np.array(self.rotation)
        if not np.allclose(r @ r.T, np.eye(3), atol=_ORTHONORMAL_TOLERANCE):
            raise ValueError(f"camera {self.name}: rotation is not orthonormal")
        if np.linalg.det(r) < 0:
            raise ValueError(f"camera {self.name}: rotation is a reflection")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError(f"camera {self.name}: focal lengths must be positive")
        return self

    @property
    def rotation_matrix(self) -> np.ndarray:
        return np.array(self.rotation, dtype=np.float64)

    @property
    def centre_vector(self) -> np.ndarray:
        return np.array(self.centre, dtype=np.float64)

    @property
    def forward(self) -> np.ndarray:
        return self.rotation_matrix[2]

    @property
    def r2_limit(self) -> float:
        """Squared normalised radius past which distortion stops growing."""
        corner = math.hypot(self.width, self.height) / self.fx
        return (DISTORTION_RADIUS_LIMIT * corner) ** 2

    def scaled_size(self, scale: float) -> tuple[int, int]:
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        return max(1, round(self.width * scale)), max(1, round(self.height * scale))


def project(camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full-resolution pixel coordinates `(N, 2)` and camera depth `(N,)` of world points.

    Points at or behind the camera (depth <= 0) get NaN pixel coordinates.
    """
    world = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cam = (world - camera.centre_vector) @ camera.rotation_matrix.T
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = cam[:, :2] / z[:, None]
    r2 = np.minimum((xy**2).sum(axis=1), camera.r2_limit)
    k1, k2, k3 = camera.radial_k3
    xy = xy * (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3)))[:, None]
    uv = xy * (camera.fx, camera.fy) + (camera.cx, camera.cy)
    uv[z <= 0] = np.nan
    return uv, z


def look_at(
    name: str,
    eye: Iterable[float],
    target: Iterable[float],
    up: Iterable[float],
    *,
    width: int,
    height: int,
    vertical_fov_deg: float,
) -> Camera:
    """A distortion-free camera at `eye` aimed at `target`, with `up` towards the image top."""
    eye_v = np.asarray(tuple(eye), dtype=np.float64)
    forward = np.asarray(tuple(target), dtype=np.float64) - eye_v
    if np.linalg.norm(forward) == 0:
        raise ValueError(f"camera {name}: eye and target coincide")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(tuple(up), dtype=np.float64))
    if np.linalg.norm(right) < 1e-9:
        raise ValueError(f"camera {name}: up is parallel to the viewing direction")
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    if not 0 < vertical_fov_deg < 180:
        raise ValueError(f"vertical field of view must be in (0, 180), got {vertical_fov_deg}")
    f = height / 2 / math.tan(math.radians(vertical_fov_deg) / 2)
    return Camera(
        name=name,
        width=width,
        height=height,
        rotation=as_mat3(np.stack([right, down, forward])),
        centre=as_vec3(eye_v),
        fx=f,
        fy=f,
        # Pixel centres at integer coordinates: the image centre is at (w - 1) / 2.
        cx=(width - 1) / 2,
        cy=(height - 1) / 2,
    )


def load_cameras(sfm_path: Path) -> tuple[Camera, ...]:
    """Every posed view of an AliceVision SfM JSON, in file order; unposed views are skipped."""
    return cameras_from_sfm(read_sfm_json(sfm_path))


def cameras_from_sfm(sfm: SfmData) -> tuple[Camera, ...]:
    return tuple(
        _camera(view, sfm.intrinsic(view.intrinsic_id), sfm.poses[view.pose_id])
        for view in sfm.registered
    )


def _camera(view: SfmView, intr: SfmIntrinsic, pose: SfmPose) -> Camera:
    where = f"view {view.view_id} (intrinsic {intr.intrinsic_id})"
    kind, distortion = intr.model, intr.distortion_type
    if kind not in SUPPORTED_INTRINSIC_TYPES or distortion not in SUPPORTED_DISTORTIONS:
        raise UnsupportedCameraModelError(
            f"{where}: camera model {kind!r} with distortion {distortion!r} is not supported; "
            f"supported: {sorted(SUPPORTED_INTRINSIC_TYPES)} with distortion "
            f"{sorted(SUPPORTED_DISTORTIONS)}"
        )
    if intr.pixel_ratio != 1.0:
        # Spike 3 only saw ratio 1, so whether fy = fx / ratio or fx * ratio is unverified.
        raise UnsupportedCameraModelError(
            f"{where}: pixelRatio {intr.pixel_ratio} is not supported"
        )
    count = SUPPORTED_DISTORTIONS[distortion]
    params = list(intr.distortion_params)
    if len(params) < count:
        raise ValueError(f"{where}: {distortion} needs {count} parameters, got {len(params)}")
    k = (params[:count] + [0.0, 0.0, 0.0])[:3]
    rotation_c2w = np.array(pose.rotation_c2w)
    fx = intr.focal_px
    return Camera(
        name=view.view_id,
        width=intr.width,
        height=intr.height,
        rotation=as_mat3(rotation_c2w.T),
        centre=pose.centre,
        fx=fx,
        fy=fx,
        cx=intr.width / 2 + intr.principal_point[0],
        cy=intr.height / 2 + intr.principal_point[1],
        radial_k3=(k[0], k[1], k[2]),
        image_path=view.path,
    )


def as_vec3(v: np.ndarray) -> Vec3:
    return (float(v[0]), float(v[1]), float(v[2]))


def as_mat3(m: np.ndarray) -> Mat3:
    return (as_vec3(m[0]), as_vec3(m[1]), as_vec3(m[2]))
