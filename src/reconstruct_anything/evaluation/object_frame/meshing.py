"""An Object Frame as Meshing's bounding box (AliceVision 3.3.0 `fuseCut::BoundingBox`).

Meshing reconstructs inside `T · R · S` applied to the cube [-1, 1]³, in the SfM frame (the
frame its own SfM-estimated box is in; `main_meshing.cpp` uses the hexahedron as given):

- translation `T`: the box centre;
- scale `S`: the box's half-extents, not its full sizes;
- rotation `R`: Euler degrees `(x, y, z)` composed as `R = Ry(y) · Rx(x) · Rz(z)`, Qt's
  `QQuaternion::fromEulerAngles` order, which `BoundingBox::modelMatrix()` reproduces and
  Meshroom's viewer uses. R's columns are the box's own axes in the world. The viewer flips
  its display to `(x, -y, -z)` but undoes that before storing, so stored values are SfM-frame.
"""

import math
from collections.abc import Sequence

import numpy as np

from ...engine.pipeline_config import ObjectFrameBounds
from ...render.cameras import Vec3, as_vec3
from .model import FrameGeometry, ObjectFrame


def meshing_bounds(frame: FrameGeometry, name: str | None = None) -> ObjectFrameBounds:
    """The frame as Meshing's bounding box, named after the frame version unless `name` says.

    The bottom face goes down to the floor band, whatever the frame's own box does: the
    underside of a floor-standing object is object or air, and a box stopping short (no sparse
    points on the legs) must not cut away legs the dense stage may still find. The frame's own
    box and `points_reach_floor` stay as derived. A bottom face placed by an adjustment
    (`bottom_fixed`) is deliberate (an object on a plinth to leave out) and is kept.
    """
    if name is None:
        if not isinstance(frame, ObjectFrame):
            raise ValueError("an unrecorded frame needs a name for Meshing's bounds")
        name = frame.name
    axes = np.array(frame.axes, dtype=np.float64)
    centre = axes @ np.array(frame.centre)
    low, high = centre - frame.half_extents, centre + frame.half_extents
    if not frame.bottom_fixed:
        low[2] = min(low[2], frame.floor.level - frame.floor.band)
    return ObjectFrameBounds(
        frame=name,
        translation=as_vec3(((low + high) / 2) @ axes),
        rotation=euler_yxz_degrees(axes.T),
        scale=as_vec3((high - low) / 2),
    )


def euler_yxz_degrees(rotation: np.ndarray) -> Vec3:
    """`(x, y, z)` degrees with `rotation == Ry(y) @ Rx(x) @ Rz(z)`."""
    r = np.asarray(rotation, dtype=np.float64)
    sin_x = float(np.clip(-r[1, 2], -1.0, 1.0))
    x = math.asin(sin_x)
    if abs(sin_x) < 1 - 1e-9:
        y = math.atan2(r[0, 2], r[2, 2])
        z = math.atan2(r[1, 0], r[1, 1])
    else:
        # Gimbal lock: only y ± z is defined; put it all in y.
        y = math.atan2(-r[2, 0], r[0, 0])
        z = 0.0
    return (math.degrees(x), math.degrees(y), math.degrees(z))


def rotation_from_euler_yxz(degrees: Sequence[float]) -> np.ndarray:
    """`Ry(y) @ Rx(x) @ Rz(z)` for `(x, y, z)` degrees: the inverse of `euler_yxz_degrees`."""
    x, y, z = (math.radians(d) for d in degrees)
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return ry @ rx @ rz
