"""Does a dense cloud run out of the frame? Pure: a frame and points in, a verdict out.

A face is flagged when enough points that link to the object lie beyond it, within the box's
extent on the other two axes. The check never flags the bottom face: the floor lies beyond it.
"""

import math

import numpy as np
from pydantic import BaseModel, PositiveInt

from .derive import voxel_components
from .model import FACES, MODEL_CONFIG, Face, FaceAdjustment, FrameGeometry

MAX_CHECK_POINTS = 2_000_000
# A face is flagged when its linked points beyond reach this share of the points just inside it.
SHARE = 0.02
MIN_POINTS = 50
# The inner band is this share of the box's extent across the face, as a share of each half.
INNER_BAND = 0.1
# Percentile of the outward reach that sets the proposed face.
REACH_PERCENTILE = 99.9


class FaceCheck(BaseModel):
    """What the cloud does at one face."""

    model_config = MODEL_CONFIG

    face: Face
    # Linked points beyond the face, and region points in the band just inside it.
    beyond: int
    inner: int
    share: float
    # The outward move as a share of the box's extent across the face; None when not flagged.
    fraction: float | None
    # The same move in model units.
    move: float | None


class FrameCheck(BaseModel):
    """The verdict on one frame and one dense cloud, with the thresholds it used."""

    model_config = MODEL_CONFIG

    frame_version: PositiveInt | None
    # Artefact key of the cloud.
    cloud: str
    points_checked: int
    share_threshold: float
    min_points: int
    inner_band: float
    faces: tuple[FaceCheck, ...]
    proposed_version: PositiveInt | None = None

    @property
    def grown(self) -> bool:
        return any(f.fraction is not None for f in self.faces)

    def adjustments(self) -> tuple[FaceAdjustment, ...]:
        """The flagged faces as adjustments, in `FACES` order."""
        return tuple(
            FaceAdjustment(face=f.face, fraction=f.fraction)
            for f in self.faces
            if f.fraction is not None
        )


def check_frame(
    frame: FrameGeometry,
    points: np.ndarray,
    *,
    cloud: str,
    frame_version: int | None = None,
) -> FrameCheck:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) > MAX_CHECK_POINTS:
        pts = pts[:: math.ceil(len(pts) / MAX_CHECK_POINTS)]
    pts = pts[np.isfinite(pts).all(axis=1)]
    pts = pts[frame.floor.heights(pts) > frame.floor.band]

    axes = np.array(frame.axes)
    half = np.array(frame.half_extents)
    local = pts @ axes.T - axes @ np.array(frame.centre)
    region = np.all(np.abs(local) <= 2 * half, axis=1)
    local = local[region]

    connected = np.zeros(len(local), dtype=bool)
    if len(local):
        link = frame.params.link * frame.convergence.ring_radius
        labels = voxel_components(pts[region], link)
        inside = np.all(np.abs(local) <= half, axis=1)
        connected = np.isin(labels, np.unique(labels[inside]))

    checks = []
    for face, (axis, side) in FACES.items():
        if face == "bottom":
            checks.append(
                FaceCheck(face=face, beyond=0, inner=0, share=0.0, fraction=None, move=None)
            )
            continue
        others = [i for i in range(3) if i != axis]
        lateral = np.all(np.abs(local[:, others]) <= half[others], axis=1)
        out = side * local[:, axis]
        beyond = connected & lateral & (out > half[axis])
        inner = lateral & (out >= half[axis] - 2 * INNER_BAND * half[axis]) & (out <= half[axis])
        n_beyond, n_inner = int(beyond.sum()), int(inner.sum())
        fraction = move = None
        if n_beyond >= max(MIN_POINTS, math.ceil(SHARE * n_inner)):
            reach = float(np.percentile(out[beyond], REACH_PERCENTILE))
            fraction = (reach - half[axis]) / (2 * half[axis]) + frame.params.padding
            move = fraction * 2 * float(half[axis])
        checks.append(
            FaceCheck(
                face=face,
                beyond=n_beyond,
                inner=n_inner,
                share=n_beyond / max(n_inner, 1),
                fraction=fraction,
                move=move,
            )
        )
    return FrameCheck(
        frame_version=frame_version,
        cloud=cloud,
        points_checked=len(pts),
        share_threshold=SHARE,
        min_points=MIN_POINTS,
        inner_band=INNER_BAND,
        faces=tuple(checks),
    )
