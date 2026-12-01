"""The Object Frame's records: derivation settings, the derived geometry and its versions."""

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from ...alicevision import SfmData
from ...render.cameras import Camera, Mat3, Vec3, as_vec3

MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

# What a mask, clip or goal is about: the frame's object, or one of its neighbours by id.
Target = Literal["object"] | PositiveInt
Face = Literal["front", "back", "left", "right", "top", "bottom"]
# Face -> (frame axis, side).
FACES: dict[Face, tuple[int, int]] = {
    "front": (0, 1),
    "back": (0, -1),
    "right": (1, 1),
    "left": (1, -1),
    "top": (2, 1),
    "bottom": (2, -1),
}
# What metrics prefix a frame's on-object shares with, and the name Meshing's bounds carry.
REGION_KIND = "object-frame"


def and_list(words: Sequence[str]) -> str:
    """Words in a sentence: "top", "front and top", "front, back and top"."""
    if len(words) < 2:
        return "".join(words)
    return f"{', '.join(words[:-1])} and {words[-1]}"


def frame_version_from_name(name: str) -> int | None:
    """The version in a frame's name (`ObjectFrame.name`), or None when it is not one."""
    prefix, _, version = name.rpartition("-")
    if prefix != REGION_KIND or not version.isdecimal() or int(version) < 1:
        return None
    return int(version)


class ObjectFrameError(ValueError):
    """The reconstruction does not support an Object Frame (and why)."""


class FrameParams(BaseModel):
    """Derivation settings. Lengths are shares of the camera ring radius unless stated."""

    model_config = MODEL_CONFIG

    seed: int = 0
    ransac_iterations: PositiveInt = 2000
    # The second and third point of each RANSAC sample come from the first one's cell of this
    # size: a floor's points are near each other, so local triples find it far more often.
    ransac_cell: float = Field(default=0.25, gt=0)
    # Planes are fitted to points within this distance of the centre.
    floor_region: float = Field(default=1.5, gt=0)
    floor_threshold: float = Field(default=0.01, gt=0)
    # Most a floor's normal may lean from the camera ring's axis, degrees.
    max_floor_tilt_deg: float = Field(default=60, gt=0, le=90)
    # A plane with more points this far below it (in thresholds), relative to its inliers, is
    # a surface on the object (a table top, a key bed), not the floor.
    max_below_share: float = Field(default=0.5, ge=0)
    below_margin: float = Field(default=3.0, gt=0)
    # The floor band reaches as high as all but this share of the floor's noise reaches below
    # it, and no higher than `max_floor_band`. A point more than 3 noise deviations below the
    # floor is structure (a reflection), not noise, when its cell of the link size holds at
    # least `reflection_points` such points (itself and two others, by default).
    floor_tail_share: float = Field(default=0.005, ge=0, lt=1)
    max_floor_band: float = Field(default=0.05, gt=0)
    reflection_points: PositiveInt = 3
    # Most the cameras may miss the centre by, in median misses, before an axis is dropped.
    ray_outlier_factor: float = Field(default=3.0, gt=1)
    # Points further than this from the centre, horizontally, are outside the ring: not
    # clustered. Points higher than this above the highest camera are not clustered either.
    cluster_radius: float = Field(default=1.0, gt=0)
    ceiling: float = Field(default=1.0, ge=0)
    # Voxel size of the cluster grid: points in neighbouring voxels link.
    link: float = Field(default=0.02, gt=0)
    min_cluster_points: PositiveInt = 30
    # The object is the cluster most cameras aim nearest: the angle off each optical axis
    # within which a cluster has this many points.
    aim_points: PositiveInt = 5
    # A cluster with at least `support_share` of its points under the object's footprint, and
    # its top no higher than the lowest `support_below` share of the object's own points, is a
    # support (legs, a stand, a shelf between legs) and joins it.
    support_share: float = Field(default=0.8, gt=0, le=1)
    support_below: float = Field(default=0.1, ge=0, le=1)
    # Near-floor parts are re-admitted above this share of the floor band.
    near_floor_share: float = Field(default=0.5, gt=0, le=1)
    # Outermost points ignored per face, so a stray point does not stretch the box.
    trim_points: int = Field(default=3, ge=0)
    # Each face moves out by this share of the box's extent.
    padding: float = Field(default=0.05, ge=0)
    # The object reaches the floor when its lowest points are within this share of its
    # height (or two floor bands, whichever is more).
    reach_share: float = Field(default=0.05, ge=0)
    # A footprint whose long side over its short side is below this has no clear yaw; the
    # previous accepted frame's yaw is kept when there is one.
    min_yaw_aspect: float = Field(default=1.2, ge=1)
    # The object reaching this share of the cluster radius from the centre may be the whole
    # scene linked into one cluster.
    fills_ring_share: float = Field(default=0.9, gt=0, le=1)
    max_neighbours: PositiveInt = 6


class Convergence(BaseModel):
    """Where the cameras' optical axes meet."""

    model_config = MODEL_CONFIG

    centre: Vec3
    ring_radius: float
    rays_used: int
    rays_total: int
    # Median distance from the centre to the axes used, model units.
    median_miss: float


class FloorPlane(BaseModel):
    """The floor: heights are `(p - point) · normal`, with the normal towards the cameras."""

    model_config = MODEL_CONFIG

    normal: Vec3
    # The convergence centre's foot on the floor.
    point: Vec3
    inliers: int
    # Points within this height of the floor are floor, model units.
    band: float
    noise: float

    @property
    def level(self) -> float:
        """The floor's height along its normal: `p · normal` for any point on it."""
        return float(np.array(self.point) @ np.array(self.normal))

    def heights(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points, dtype=np.float64) - self.point) @ np.array(self.normal)


class Cluster(BaseModel):
    """A connected group of points above the floor, bounded along the frame axes."""

    model_config = MODEL_CONFIG

    points: int
    centre: Vec3
    # Extremes of `p · axis` for each frame axis (absolute, not relative to the box), less the
    # outermost few points.
    low: Vec3
    high: Vec3


class Neighbour(Cluster):
    """A cluster beside the object, placed relative to the current box."""

    # 1, 2, ... by size, stable across adjustments of a frame.
    id: PositiveInt
    # Up to `NEIGHBOUR_SAMPLE` of its points, to place it against an adjusted box.
    sample: tuple[Vec3, ...]
    # Nearest distance from its points to the box, model units; 0 when some are inside it.
    gap: float
    # Share of its points inside the box.
    inside_share: float
    # The box face it lies beyond.
    side: Face


NEIGHBOUR_SAMPLE = 128

NoteKind = Literal[
    "stops_short",
    "box_above_floor",
    "supports",
    "loose_parts",
    "fills_ring",
    "neighbour",
    "overhang",
]


class SfmIdentity(BaseModel):
    """Which SfM output a frame was derived from: frames are in that solve's arbitrary frame,
    so a frame, mask or bound from another solve does not apply to it."""

    model_config = MODEL_CONFIG

    # The producing node's cache key, `<node type>/<uid>`, when the file is in a cache folder.
    node: str | None
    sha256: str

    @classmethod
    def of_file(cls, path: Path) -> Self:
        """The file's hash, and its node key when it sits at `<node type>/<uid>/<file>`."""
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        parent = path.resolve().parent
        uid, node_type = parent.name, parent.parent.name
        node = f"{node_type}/{uid}" if _UID.fullmatch(uid) and node_type else None
        return cls(node=node, sha256=digest)


_UID = re.compile(r"[0-9a-f]{40}")


class Note(BaseModel):
    """Something the agent should know about a frame; `warn` ones are shown in red."""

    model_config = MODEL_CONFIG

    kind: NoteKind
    text: str
    warn: bool = False


class FaceAdjustment(BaseModel):
    """Move a face out (positive) or in (negative) by a share of the box's extent across it."""

    model_config = MODEL_CONFIG

    kind: Literal["face"] = "face"
    face: Face
    fraction: float = Field(gt=-1)

    @model_validator(mode="after")
    def _moves(self) -> Self:
        if self.fraction == 0 or not math.isfinite(self.fraction):
            raise ValueError("a face adjustment must move the face")
        return self


class IncludeNeighbour(BaseModel):
    """Grow the box to take in a reported neighbour."""

    model_config = MODEL_CONFIG

    kind: Literal["include"] = "include"
    neighbour: PositiveInt


class ReachFloor(BaseModel):
    """Lower the bottom face to the floor."""

    model_config = MODEL_CONFIG

    kind: Literal["reach_floor"] = "reach_floor"


Adjustment = Annotated[FaceAdjustment | IncludeNeighbour | ReachFloor, Field(discriminator="kind")]


class FrameGeometry(BaseModel):
    """A derived frame before it is recorded: everything but its version and history."""

    model_config = MODEL_CONFIG

    centre: Vec3
    # Rows: x (out of the front face), y, z (up, the floor normal).
    axes: Mat3
    half_extents: Vec3
    convergence: Convergence
    floor: FloorPlane
    # The object's points, supports included.
    object: Cluster
    # Clusters under the object taken into it (legs, a stand), in its axes.
    supports: tuple[Cluster, ...] = ()
    # Small clusters in the object's footprint, touching its box, taken into it (a shiny part's
    # fragments), in its axes; and the faces they moved.
    loose_parts: tuple[Cluster, ...] = ()
    loose_faces: tuple[Face, ...] = ()
    neighbours: tuple[Neighbour, ...]
    # Height of the object's lowest points above the floor, model units: the sparse evidence
    # for whether the object stands on it, unchanged by adjustments.
    points_floor_gap: float
    points_reach_floor: bool
    # The object's points reach this share of the cluster radius from the centre: possibly
    # the whole scene linked into one cluster.
    fills_ring: bool = False
    # An adjustment has placed the bottom face deliberately; Meshing's bounds keep it there.
    bottom_fixed: bool = False
    params: FrameParams

    @model_validator(mode="after")
    def _box(self) -> Self:
        axes = np.array(self.axes)
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6) or np.linalg.det(axes) < 0:
            raise ValueError("frame axes must be right-handed and orthonormal")
        if min(self.half_extents) <= 0:
            raise ValueError("frame half extents must be positive")
        return self

    @property
    def dimensions(self) -> Vec3:
        """Full extents along x (depth), y (width) and z (height), model units."""
        h = self.half_extents
        return (2 * h[0], 2 * h[1], 2 * h[2])

    @property
    def box_floor_gap(self) -> float:
        """Height of the box's bottom face above the floor (negative when below it)."""
        bottom = np.array(self.centre) - self.half_extents[2] * np.array(self.axes[2])
        return float(self.floor.heights(bottom[None])[0])

    @property
    def box_top_above_floor(self) -> float:
        """Height of the box's top face above the floor, model units."""
        return self.box_floor_gap + self.dimensions[2]

    @property
    def points_top_above_floor(self) -> float:
        """Height of the object's highest points above the floor: its standing height, which
        dimensional goals compare (once a scale is known), rather than the box's."""
        return self.object.high[2] - self.floor.level

    def corners(self) -> np.ndarray:
        """The eight corners, (8, 3), x varying fastest."""
        signs = np.array([[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])
        return np.array(self.centre) + (signs * self.half_extents) @ np.array(self.axes)

    def notes(self) -> tuple[Note, ...]:
        notes = []
        if not self.points_reach_floor:
            height = self.points_top_above_floor
            share = self.points_floor_gap / height if height > 0 else 1.0
            notes.append(
                Note(
                    kind="stops_short",
                    warn=True,
                    text=f"the object's sparse points stop {self.points_floor_gap:.3g} above "
                    f"the floor ({share:.0%} of its height): nothing was reconstructed below "
                    "them (legs, stand?); photograph the lower part if it matters",
                )
            )
        elif self.box_floor_gap > self.floor.band:
            notes.append(
                Note(
                    kind="box_above_floor",
                    text=f"the box's bottom is {self.box_floor_gap:.3g} above the floor",
                )
            )
        if self.supports:
            points = sum(s.points for s in self.supports)
            notes.append(
                Note(
                    kind="supports",
                    text=f"{len(self.supports)} cluster(s) under the object ({points} points: "
                    "legs, a stand?) were taken into it",
                )
            )
        if self.loose_parts:
            points = sum(p.points for p in self.loose_parts)
            text = f"took in {len(self.loose_parts)} small fragment(s) ({points} points)"
            if self.loose_faces:
                faces = and_list(self.loose_faces)
                text += f"; the {faces} face(s) moved out to reach them: a shiny or thin part?"
            notes.append(Note(kind="loose_parts", text=text))
        if self.fills_ring:
            notes.append(
                Note(
                    kind="fills_ring",
                    warn=True,
                    text="the object reaches the edge of the camera ring: it may be the whole "
                    "scene linked into one cluster; re-derive with a smaller link",
                )
            )
        for n in self.neighbours:
            if n.inside_share:
                # The box's faces come from the object's own points, so a neighbour inside it
                # is under (or over) the object: it overhangs, or is overhung.
                notes.append(
                    Note(
                        kind="overhang",
                        warn=True,
                        text=f"neighbour #{n.id} ({n.points} points) is under the object's "
                        f"overhang on the {n.side} side: {n.inside_share:.0%} of it is inside "
                        "the box; shrink that face to leave it out",
                    )
                )
            else:
                notes.append(
                    Note(
                        kind="neighbour",
                        text=f"neighbour #{n.id} ({n.points} points) is {n.gap:.3g} beyond the "
                        f"{n.side} face",
                    )
                )
        return tuple(notes)


class ObjectFrame(FrameGeometry):
    """A recorded Object Frame version."""

    version: PositiveInt
    sfm: SfmIdentity
    # In words, for the agent: e.g. "experiment 3's sparse reconstruction".
    derived_from: str
    # The version this was adjusted from, and the adjustments applied to it.
    parent: PositiveInt | None = None
    adjustments: tuple[Adjustment, ...] = ()

    @property
    def region_kind(self) -> str:
        return REGION_KIND

    @property
    def name(self) -> str:
        return f"{REGION_KIND}-{self.version}"


class CameraRays(BaseModel):
    """Camera names, centres and optical axes (unit vectors), in the SfM frame."""

    model_config = MODEL_CONFIG

    names: tuple[str, ...]
    centres: tuple[Vec3, ...]
    forwards: tuple[Vec3, ...]

    @model_validator(mode="after")
    def _matching(self) -> Self:
        if not len(self.names) == len(self.centres) == len(self.forwards):
            raise ValueError("names, centres and forwards must have one entry per camera")
        return self

    @classmethod
    def from_cameras(cls, cameras: Sequence[Camera]) -> Self:
        return cls(
            names=tuple(c.name for c in cameras),
            centres=tuple(c.centre for c in cameras),
            forwards=tuple(as_vec3(c.forward) for c in cameras),
        )

    @classmethod
    def from_sfm(cls, sfm: SfmData) -> Self:
        """Every registered view; any camera model, since only poses are needed."""
        views = sfm.registered
        poses = [sfm.poses[v.pose_id] for v in views]
        return cls(
            names=tuple(v.view_id for v in views),
            centres=tuple(p.centre for p in poses),
            # Camera-to-world: its third column is the camera's z (forward) axis in the world.
            forwards=tuple(as_vec3(np.array(p.rotation_c2w)[:, 2]) for p in poses),
        )
