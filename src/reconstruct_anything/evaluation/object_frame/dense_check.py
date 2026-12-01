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
# The checked region reaches this many half extents from the centre on every axis.
REGION = 2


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
    # The points beyond reach the edge of the checked region, so the cloud may run on further.
    capped: bool = False

    @property
    def flagged(self) -> bool:
        return self.fraction is not None


class FrameCheck(BaseModel):
    """The verdict on one frame and one dense cloud, with the thresholds it used."""

    model_config = MODEL_CONFIG

    frame_version: PositiveInt | None
    # Artefact key of the cloud.
    cloud: str
    points_checked: int
    # Checked points within the region around the box; None in checks recorded before it was.
    region_points: int | None = None
    # Every this-many-th point of the cloud was checked.
    sampled_stride: PositiveInt = 1
    share_threshold: float
    min_points: int
    inner_band: float
    faces: tuple[FaceCheck, ...]
    proposed_version: PositiveInt | None = None

    @property
    def grown(self) -> bool:
        return any(f.flagged for f in self.faces)

    @property
    def degenerate(self) -> bool:
        """Too few points fall near the box for the verdict to mean anything."""
        return self.region_points is not None and self.region_points < self.min_points

    def adjustments(self) -> tuple[FaceAdjustment, ...]:
        """The flagged faces as adjustments, in `FACES` order."""
        return tuple(
            FaceAdjustment(face=f.face, fraction=f.fraction) for f in self.faces if f.flagged
        )


def check_frame(
    frame: FrameGeometry,
    points: np.ndarray,
    *,
    cloud: str,
    frame_version: int | None = None,
) -> FrameCheck:
    """Check whether a dense cloud runs out of the frame's box, face by face.

    - A cloud of more than `MAX_CHECK_POINTS` points is sampled: every n-th point is kept.
    - Only points above the floor band, within `REGION` half extents of the centre on every
      axis, are looked at (the region).
    - Points link when they fall in neighbouring voxels of the frame's link size. Points that
      link to a point inside the box count as the object's.
    - Points within one link of the floor band are left out of the seeds inside the box and of
      the side faces' counts: a noisy floor would otherwise link the object to floor points
      beyond every side face.
    - A face is flagged when the object's points beyond it, within the box's extent on the
      other two axes, reach `SHARE` of the region points in the band just inside it, and at
      least `MIN_POINTS`. The bottom face is never flagged: the floor lies beyond it.
    - A flagged face's fraction moves it to the `REACH_PERCENTILE` of those points, plus the
      frame's padding. Both are shares of the box's extent across the face, which already
      holds the derivation's padding, so the padding adds a little more here than there.
    """
    pts = np.asarray(points).reshape(-1, 3)
    stride = max(1, math.ceil(len(pts) / MAX_CHECK_POINTS))
    pts = pts[::stride].astype(np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    heights = frame.floor.heights(pts)
    above = heights > frame.floor.band
    pts, heights = pts[above], heights[above]

    axes = np.array(frame.axes)
    half = np.array(frame.half_extents)
    link = frame.params.link * frame.convergence.ring_radius
    local = pts @ axes.T - axes @ np.array(frame.centre)
    region = np.all(np.abs(local) <= REGION * half, axis=1)
    local = local[region]
    clear = heights[region] > frame.floor.band + link

    connected = np.zeros(len(local), dtype=bool)
    if len(local):
        labels = voxel_components(pts[region], link)
        inside = np.all(np.abs(local) <= half, axis=1)
        connected = np.isin(labels, np.unique(labels[inside & clear]))

    checks = []
    for face, (axis, side) in FACES.items():
        if face == "bottom":
            checks.append(
                FaceCheck(face=face, beyond=0, inner=0, share=0.0, fraction=None, move=None)
            )
            continue
        others = [i for i in range(3) if i != axis]
        lateral = np.all(np.abs(local[:, others]) <= half[others], axis=1)
        if axis != 2:
            lateral &= clear
        out = side * local[:, axis]
        beyond = connected & lateral & (out > half[axis])
        inner = lateral & (out >= half[axis] - 2 * INNER_BAND * half[axis]) & (out <= half[axis])
        n_beyond, n_inner = int(beyond.sum()), int(inner.sum())
        fraction = move = None
        capped = False
        if n_beyond >= max(MIN_POINTS, math.ceil(SHARE * n_inner)):
            reach = float(np.percentile(out[beyond], REACH_PERCENTILE))
            capped = reach >= REGION * half[axis] - link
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
                capped=capped,
            )
        )
    return FrameCheck(
        frame_version=frame_version,
        cloud=cloud,
        points_checked=len(pts),
        region_points=len(local),
        sampled_stride=stride,
        share_threshold=SHARE,
        min_points=MIN_POINTS,
        inner_band=INNER_BAND,
        faces=tuple(checks),
    )
