"""Two synthetic objects on a floor, with an Object Frame drawn up by hand around them.

Both objects are boxes yawed by the same angle; the second sits beyond the first's front face
(its local +x) at a chosen gap. The frame's axes are the world's, so each target's box is its
object's axis-aligned bounds: with a small gap the boxes overlap in plan view although a line
along the yaw separates the footprints; with a large one they do not overlap at all; at zero gap
the objects touch. Points are sampled on the sides and tops; the floor is a noisy grid.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from reconstruct_anything.alicevision import OBJ_TO_SFM
from reconstruct_anything.evaluation.object_frame import (
    Cluster,
    Convergence,
    FloorPlane,
    FrameParams,
    Neighbour,
    ObjectFrame,
    SfmIdentity,
)

YAW_DEG = 30.0
A_SIZE = np.array([0.6, 1.0, 0.7])
B_SIZE = np.array([0.3, 0.5, 0.4])
RED = (220, 40, 40)
BLUE = (40, 40, 220)
FLOOR_GREY = (120, 120, 120)
FLOOR_BAND = 0.005
TOP_DENSITY = 2.5
# Plan cells for these scenes: a few top points per cell (the default suits dense clouds).
CELLS_ACROSS = 128
SFM = SfmIdentity(node="ConvertSfMFormat/" + "c" * 40, sha256="3" * 64)


def _rotation(deg: float) -> np.ndarray:
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])


def box_surface(size: np.ndarray, centre_xy: np.ndarray, spacing: float, lift: float = 0.0):
    """Points on the four sides and the top of a yawed box standing at `lift` above z = 0;
    the top is sampled more finely, as a reconstruction seen from above is denser there."""
    hx, hy, h = size[0] / 2, size[1] / 2, size[2]
    pts = []
    xs = np.arange(-hx, hx + 1e-9, spacing)
    ys = np.arange(-hy, hy + 1e-9, spacing)
    zs = np.arange(lift, lift + h + 1e-9, spacing)
    for x in (-hx, hx):
        yy, zz = np.meshgrid(ys, zs)
        pts.append(np.stack([np.full(yy.size, x), yy.ravel(), zz.ravel()], 1))
    for y in (-hy, hy):
        xx, zz = np.meshgrid(xs, zs)
        pts.append(np.stack([xx.ravel(), np.full(xx.size, y), zz.ravel()], 1))
    fine = spacing / TOP_DENSITY
    xx, yy = np.meshgrid(np.arange(-hx, hx + 1e-9, fine), np.arange(-hy, hy + 1e-9, fine))
    pts.append(np.stack([xx.ravel(), yy.ravel(), np.full(xx.size, lift + h)], 1))
    local = np.concatenate(pts)
    return local @ _rotation(YAW_DEG).T + np.array([centre_xy[0], centre_xy[1], 0.0])


def box_corners(size: np.ndarray, centre_xy: np.ndarray, lift: float) -> np.ndarray:
    hx, hy, h = size[0] / 2, size[1] / 2, size[2]
    local = np.array([(x, y, z) for x in (-hx, hx) for y in (-hy, hy) for z in (lift, lift + h)])
    return local @ _rotation(YAW_DEG).T + np.array([centre_xy[0], centre_xy[1], 0.0])


# Corner order of `box_corners`: index = 4 * (x > 0) + 2 * (y > 0) + (z top).
BOX_FACES = np.array(
    [
        [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6],  # -x, +x
        [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],  # -y, +y
        [1, 3, 7], [1, 7, 5], [0, 4, 6], [0, 6, 2],  # top, bottom
    ]
)  # fmt: skip


@dataclass(frozen=True)
class TwoObjects:
    points: np.ndarray
    colors: np.ndarray
    # 0 floor, 1 object A, 2 object B
    labels: np.ndarray
    a_centre: np.ndarray
    b_centre: np.ndarray
    frame: ObjectFrame


def _bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return points.min(axis=0), points.max(axis=0)


def two_objects(gap: float, spacing: float = 0.01, seed: int = 0) -> TwoObjects:
    """Object A at the origin; B beyond A's front face (along A's yawed +x) by `gap`."""
    rng = np.random.default_rng(seed)
    direction = _rotation(YAW_DEG)[:2, 0]
    a_centre = np.zeros(2)
    b_centre = direction * (A_SIZE[0] / 2 + gap + B_SIZE[0] / 2)
    a = box_surface(A_SIZE, a_centre, spacing)
    b = box_surface(B_SIZE, b_centre, spacing)
    xs = np.arange(-1.5, 2.0, spacing * 2)
    xx, yy = np.meshgrid(xs, xs)
    floor = np.stack([xx.ravel(), yy.ravel(), rng.normal(0, 0.001, xx.size)], 1)
    points = np.concatenate([floor, a, b])
    labels = np.concatenate([np.zeros(len(floor)), np.ones(len(a)), np.full(len(b), 2)])
    colors = np.array([FLOOR_GREY, RED, BLUE], dtype=np.uint8)[labels.astype(int)]

    params = FrameParams()
    a_low, a_high = _bounds(a)
    pad = params.padding * (a_high - a_low)
    low, high = a_low - pad, a_high + pad
    low[2] = -FLOOR_BAND
    b_low, b_high = _bounds(b)
    frame = ObjectFrame(
        centre=tuple((low + high) / 2),
        axes=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        half_extents=tuple((high - low) / 2),
        convergence=Convergence(
            centre=(0.0, 0.0, 0.3), ring_radius=2.0, rays_used=8, rays_total=8, median_miss=0.01
        ),
        floor=FloorPlane(
            normal=(0.0, 0.0, 1.0),
            point=(0.0, 0.0, 0.0),
            inliers=len(floor),
            band=FLOOR_BAND,
            noise=0.001,
        ),
        object=Cluster(
            points=len(a), centre=tuple(a.mean(axis=0)), low=tuple(a_low), high=tuple(a_high)
        ),
        neighbours=(
            Neighbour(
                points=len(b),
                centre=tuple(b.mean(axis=0)),
                low=tuple(b_low),
                high=tuple(b_high),
                id=1,
                sample=tuple(tuple(p) for p in b[:: max(1, len(b) // 64)]),
                gap=gap,
                inside_share=0.0,
                side="front",
            ),
        ),
        points_floor_gap=0.0,
        points_reach_floor=True,
        params=params,
        version=1,
        sfm=SFM,
        derived_from="a hand-made frame",
    )
    return TwoObjects(points, colors, labels, a_centre, b_centre, frame)


def write_box_meshes(
    path: Path, scene: TwoObjects, *, lift: float, meshroom: bool, texture: str | None
) -> None:
    """Both objects as one OBJ of two closed boxes, lifted off the floor by `lift`; Meshroom's
    flipped frame when `meshroom`; with UVs, two materials and an MTL (OpenMVS's `Tr 1`) when
    `texture` names an image beside it."""
    verts = np.concatenate(
        [
            box_corners(A_SIZE, scene.a_centre, lift),
            box_corners(B_SIZE, scene.b_centre, lift),
        ]
    )
    if meshroom:
        verts = verts * OBJ_TO_SFM
    lines = []
    if texture:
        lines.append(f"mtllib {path.stem}.mtl")
    lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    if texture:
        lines += ["vt 0.25 0.25", "vt 0.75 0.25", "vt 0.75 0.75", "vt 0.1 0.9"]
    for box, material in ((0, "red_paint"), (1, "blue_paint")):
        if texture:
            lines.append(f"usemtl {material}")
        for k, face in enumerate(BOX_FACES + 8 * box):
            a, b, c = face + 1
            if texture:
                t = (k % 3) + 1
                lines.append(f"f {a}/{t} {b}/{t + 1} {c}/4")
            else:
                lines.append(f"f {a} {b} {c}")
    path.write_text("\n".join(lines) + "\n")
    if texture:
        (path.parent / f"{path.stem}.mtl").write_text(
            "newmtl red_paint\nKa 1 1 1\nKd 1 1 1\nTr 1.000000\nillum 1\n"
            f"map_Kd {texture}\n\n"
            "newmtl blue_paint\nKd 1 1 1\nTr 1.000000\nmap_Kd other_texture.png\n"
        )


def contained(spacing: float = 0.01) -> TwoObjects:
    """A small box B in an empty corner of A's yawed footprint's axis-aligned bounds: B's
    whole box is inside A's in plan view, yet a line separates their footprints."""
    scene = two_objects(gap=1.2, spacing=spacing)
    frame = scene.frame
    low = np.array(frame.centre) - np.array(frame.half_extents)
    b_centre = low[:2] + 0.08
    b = box_surface(np.array([0.06, 0.06, 0.2]), b_centre, spacing / 2)
    keep = scene.labels != 2
    points = np.concatenate([scene.points[keep], b])
    labels = np.concatenate([scene.labels[keep], np.full(len(b), 2)])
    colors = np.array([FLOOR_GREY, RED, BLUE], dtype=np.uint8)[labels.astype(int)]
    b_low, b_high = _bounds(b)
    neighbour = frame.neighbours[0].model_copy(
        update={
            "points": len(b),
            "centre": tuple(b.mean(axis=0)),
            "low": tuple(b_low),
            "high": tuple(b_high),
            "sample": tuple(tuple(p) for p in b[:: max(1, len(b) // 64)]),
            "inside_share": 1.0,
        }
    )
    return TwoObjects(
        points,
        colors,
        labels,
        scene.a_centre,
        b_centre,
        frame.model_copy(update={"neighbours": (neighbour,)}),
    )
