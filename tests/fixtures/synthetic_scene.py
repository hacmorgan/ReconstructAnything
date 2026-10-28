"""A seeded object-on-floor scene, standing in for a sparse reconstruction (Task 22).

A floor plane, a box-shaped body on four thin legs, optionally a second object beside it, and a
ring of cameras aimed at the body, all in a frame whose up is a tilted axis (as in an SfM frame,
where nothing is level). Scene units are arbitrary: sizes are in metres for readability, then
the whole scene is scaled by `scale`, as an SfM solve's units are.
"""

from dataclasses import dataclass, field

import numpy as np

from reconstruct_anything.render.cameras import Camera, look_at

UP = np.array([0.2, -0.95, 0.24])
UP = UP / np.linalg.norm(UP)
_A = np.cross(UP, [1.0, 0.0, 0.0])
_A = _A / np.linalg.norm(_A)
_B = np.cross(UP, _A)
ORIGIN = np.array([0.4, 1.1, -0.7])


@dataclass(frozen=True)
class SyntheticScene:
    points: np.ndarray  # (N, 3), every point in the scene
    cameras: tuple[Camera, ...]
    up: np.ndarray
    # A point on the floor and the floor's horizontal axes (the body's long side is along b).
    floor_point: np.ndarray
    a: np.ndarray
    b: np.ndarray
    scale: float
    # In scene units: the body's top height and half sizes along a and b, and the leg length.
    body_top: float
    body_half: tuple[float, float]
    leg_length: float
    # Index ranges into `points` by part.
    parts: dict[str, slice] = field(default_factory=dict)

    def at(self, u: np.ndarray, v: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Scene points at floor coordinates (u along a, v along b) and height h, unscaled."""
        return self.floor_point + self.scale * (
            np.outer(u, self.a) + np.outer(v, self.b) + np.outer(h, self.up)
        )

    @property
    def body_centre(self) -> np.ndarray:
        return self.at(np.zeros(1), np.zeros(1), np.array([self.body_top / 2]))[0]


def synthetic_scene(
    *,
    seed: int = 0,
    legs: bool = True,
    neighbour: bool = False,
    neighbour_gap: float = 0.25,
    scale: float = 0.37,
    yaw_deg: float = 20.0,
    cameras: int = 16,
    floor_noise: float = 0.003,
    floor_points: int = 6000,
    key_bed_points: int = 0,
    neighbour_points: int = 1500,
    leg_fragments: int = 1,
    mirrored_legs: bool = False,
    body_height: float = 0.15,
    camera_height: float = 1.5,
    aim_height: float | None = None,
    shelf_overhang: float | None = None,
) -> SyntheticScene:
    """The scene, with leg points or without (spec test 7), with or without a neighbour.

    The body is 1.2 x 0.5 x 0.15 on legs 0.75 long (a vibraphone-like table shape), yawed by
    `yaw_deg` from the floor axes. `key_bed_points` adds a flat layer on the body's top (a plane
    that can outnumber the floor's points). The neighbour, when present, stands `neighbour_gap`
    beyond the body's +b end.

    `leg_fragments` breaks each leg into that many pieces with gaps between them (a sparse
    cloud's legs); `mirrored_legs` adds the legs' reflection below the floor (a shiny floor).
    `shelf_overhang` adds a shelf between the legs, at height 0.3, with that share of its depth
    sticking out past the body's +a side.
    Cameras orbit at radius 1.6 and `camera_height`, aimed at `aim_height` on the body's axis
    (its top by default): a level or upward-looking rig, or an object taller than the cameras.
    """
    rng = np.random.default_rng(seed)
    yaw = np.radians(yaw_deg)
    a = np.cos(yaw) * _A + np.sin(yaw) * _B
    b = np.cross(UP, a)
    leg_length = 0.75
    half_u, half_v = 0.25, 0.6
    top = leg_length + body_height
    scene = SyntheticScene(
        points=np.empty((0, 3)),
        cameras=(),
        up=UP,
        floor_point=ORIGIN,
        a=a,
        b=b,
        scale=scale,
        body_top=top,
        body_half=(half_u, half_v),
        leg_length=leg_length,
    )

    parts: dict[str, np.ndarray] = {}
    n = floor_points
    parts["floor"] = scene.at(
        rng.uniform(-2.5, 2.5, n), rng.uniform(-2.5, 2.5, n), rng.normal(0, floor_noise, n)
    )
    # Denser than the floor, as a textured object is, and as dense whatever its height.
    n = int(20000 * body_height)
    parts["body"] = scene.at(
        rng.uniform(-half_u, half_u, n),
        rng.uniform(-half_v, half_v, n),
        rng.uniform(leg_length, top, n),
    )
    if key_bed_points:
        n = key_bed_points
        parts["key_bed"] = scene.at(
            rng.uniform(-half_u, half_u, n), rng.uniform(-half_v, half_v, n), np.full(n, top)
        )
    if legs:
        per_leg, gap = 120, 0.1
        piece = leg_length / leg_fragments
        legs_points, mirrored = [], []
        for su in (-1, 1):
            for sv in (-1, 1):
                along = rng.uniform(0.0, piece - (gap if leg_fragments > 1 else 0), per_leg)
                h = along + piece * rng.integers(0, leg_fragments, per_leg)
                u = su * (half_u - 0.04) + rng.normal(0, 0.008, per_leg)
                v = sv * (half_v - 0.04) + rng.normal(0, 0.008, per_leg)
                legs_points.append(scene.at(u, v, h))
                mirrored.append(scene.at(u, v, -h))
        parts["legs"] = np.vstack(legs_points)
        if mirrored_legs:
            parts["mirrored_legs"] = np.vstack(mirrored)
    if shelf_overhang is not None:
        n, back = 800, -0.2
        front = (half_u - back * shelf_overhang) / (1 - shelf_overhang)
        parts["shelf"] = scene.at(
            rng.uniform(back, front, n), rng.uniform(-0.45, 0.45, n), rng.uniform(0.29, 0.31, n)
        )
    if neighbour:
        n = neighbour_points
        start = half_v + neighbour_gap
        parts["neighbour"] = scene.at(
            rng.uniform(-0.3, 0.3, n), rng.uniform(start, start + 0.8, n), rng.uniform(0, 0.8, n)
        )

    aim_at = top if aim_height is None else aim_height
    target = scene.at(np.zeros(1), np.zeros(1), np.array([aim_at]))[0]
    rig = []
    for k in range(cameras):
        theta = 2 * np.pi * k / cameras + 0.1
        eye = scene.at(
            np.array([1.6 * np.cos(theta)]),
            np.array([1.6 * np.sin(theta)]),
            np.array([camera_height]),
        )[0]
        aim = target + scale * 0.02 * rng.normal(size=3)
        rig.append(look_at(f"{k}", eye, aim, UP, width=640, height=480, vertical_fov_deg=50))

    slices, start_index = {}, 0
    for name, block in parts.items():
        slices[name] = slice(start_index, start_index + len(block))
        start_index += len(block)
    return SyntheticScene(
        points=np.vstack(list(parts.values())),
        cameras=tuple(rig),
        up=UP,
        floor_point=ORIGIN,
        a=a,
        b=b,
        scale=scale,
        body_top=top,
        body_half=(half_u, half_v),
        leg_length=leg_length,
        parts=slices,
    )
