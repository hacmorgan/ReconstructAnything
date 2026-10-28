"""The fixed viewpoint set and its contact sheet (spec 5.3, tier 2 of 5.1).

Eight views, framed on an oriented box: top, front, back, left, right, two high obliques and a
low oblique at leg height. The views are defined in the box's own axes, so the same frame gives
the same cameras for every experiment of a Job, and parent and child renders compare directly.

The box is the Object Frame (Task 22) when there is one. Without it, `robust_core_frame` frames
the sparse points' robust core: scenes include floor and neighbours, so the bounds are taken
between percentiles, over points inside the camera ring. Experiments reconstruct different
points, so that fallback is derived once per Job, from the first reconstruction framed, and
recorded (`job_fallback_frame`); every later experiment reuses it.

Frame axes: `x` points out of the front face, `z` is up, `y = z × x`. Left and right are as seen
by someone looking at the front, so the right view is taken from the `+y` side.

Renders stay in memory; only the composited sheet is encoded, as one budgeted sample.
"""

import hashlib
import math
from collections.abc import Sequence
from typing import Literal, Protocol, Self

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from ..alicevision import Mesh, PointCloud
from ..capture.sampling import (
    DEFAULT_MAX_SIDE,
    DEFAULT_QUALITY,
    MAX_QUALITY,
    SampleResult,
    deliver_sample,
)
from ..job import DocumentStore, Job
from ..render.cameras import Camera, Mat3, Vec3, as_mat3, as_vec3, look_at
from ..render.renderer import ClipBox, Render, SceneRenderer

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

RenderKind = Literal["mesh", "points"]
FrameSource = Literal["object_frame", "robust_core"]
KIND_TITLES: dict[RenderKind, str] = {"mesh": "mesh", "points": "point cloud"}

_ORTHONORMAL_TOLERANCE = 1e-4
_MIN_HALF_EXTENT = 1e-9
# Fallback framing: points below this many (or this share of all) means the camera-ring filter
# removed too much, and every point is used instead.
_MIN_CORE_POINTS = 20
_MIN_CORE_SHARE = 0.1
# The cameras' mean position, seen from the core, gives the front when it is at least this share
# of the ring radius off-centre (a partial orbit); a full ring falls back to a named view.
_MIN_FRONT_OFFSET = 0.25
# Cameras whose centres are this close to a line give no ring plane to take "up" from.
_MIN_RING_FLATNESS = 0.2

_GUTTER = 4
_LABEL_PAD = 3
_BACKGROUND = (24, 24, 24)
_TEXT = (235, 235, 235)
_TITLE = (255, 200, 80)
_EMPTY = (255, 110, 110)


class OrientedBox(Protocol):
    """What framing needs from an Object Frame: a box with orthonormal axes, the last one up."""

    @property
    def centre(self) -> Vec3: ...

    # Rows: x (out of the front face), y, z (up), as world unit vectors.
    @property
    def axes(self) -> Mat3: ...

    @property
    def half_extents(self) -> Vec3: ...


class ViewFrame(BaseModel):
    """The box the fixed views are framed on, and where it came from."""

    model_config = _MODEL_CONFIG

    centre: Vec3
    axes: Mat3
    half_extents: Vec3
    source: FrameSource

    @model_validator(mode="after")
    def _right_handed_orthonormal(self) -> Self:
        axes = np.array(self.axes)
        if not np.allclose(axes @ axes.T, np.eye(3), atol=_ORTHONORMAL_TOLERANCE):
            raise ValueError("frame axes must be orthonormal")
        if np.linalg.det(axes) < 0:
            raise ValueError("frame axes must be right-handed (y = z × x)")
        if min(self.half_extents) <= 0:
            raise ValueError("frame half extents must be positive")
        return self

    @classmethod
    def from_box(cls, box: OrientedBox, source: FrameSource = "object_frame") -> Self:
        return cls(centre=box.centre, axes=box.axes, half_extents=box.half_extents, source=source)


class FixedView(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    # From +x towards +y (the right side), degrees.
    azimuth_deg: float
    # Above the horizontal, degrees; 90 looks straight down.
    elevation_deg: float = Field(ge=-90, le=90)
    # Height of the aim point within the box: 0 its bottom face, 1 its top face.
    aim_height: float = 0.5


class ViewSet(BaseModel):
    """Everything that fixes the view cameras for a given frame."""

    model_config = _MODEL_CONFIG

    views: tuple[FixedView, ...]
    vertical_fov_deg: float = Field(gt=0, lt=180)
    # The box's bounding sphere fills the narrower field of view up to this share.
    fill: float = Field(gt=0, le=1)
    # Nominal camera size; renders scale it, so sheet size never changes the cameras.
    width: PositiveInt
    height: PositiveInt
    columns: PositiveInt
    # Geometry outside the frame grown by this factor is not drawn, so the room, the floor beyond
    # the object and neighbours cannot hide it; None draws everything.
    clip_padding: float | None = Field(default=1.25, ge=1)

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        names = [v.name for v in self.views]
        if len(set(names)) != len(names):
            raise ValueError("view names must be unique")
        return self


DEFAULT_VIEW_SET = ViewSet(
    views=(
        FixedView(name="top", azimuth_deg=0, elevation_deg=90),
        FixedView(name="front", azimuth_deg=0, elevation_deg=0),
        FixedView(name="back", azimuth_deg=180, elevation_deg=0),
        FixedView(name="left", azimuth_deg=-90, elevation_deg=0),
        FixedView(name="right", azimuth_deg=90, elevation_deg=0),
        FixedView(name="oblique_front_left", azimuth_deg=-45, elevation_deg=35),
        FixedView(name="oblique_back_right", azimuth_deg=135, elevation_deg=35),
        FixedView(name="low_oblique", azimuth_deg=45, elevation_deg=0, aim_height=0.15),
    ),
    vertical_fov_deg=40,
    fill=0.9,
    width=1024,
    height=768,
    columns=4,
)


class ViewTile(BaseModel):
    model_config = _MODEL_CONFIG

    kind: RenderKind
    view: str
    # Share of the tile covered by geometry; 0 means the view shows nothing.
    coverage: float


class ViewSheet(BaseModel):
    model_config = _MODEL_CONFIG

    sample: SampleResult
    frame: ViewFrame
    # Equal digests mean the same cameras: same-view renders of two experiments compare directly.
    views_digest: str
    tiles: tuple[ViewTile, ...]


def views_digest(frame: ViewFrame, view_set: ViewSet = DEFAULT_VIEW_SET) -> str:
    data = frame.model_dump_json(exclude={"source"}) + view_set.model_dump_json()
    return hashlib.sha256(data.encode()).hexdigest()


def view_cameras(frame: ViewFrame, view_set: ViewSet = DEFAULT_VIEW_SET) -> tuple[Camera, ...]:
    """One camera per view, in view-set order, all at the same distance from the box centre."""
    axes = np.array(frame.axes)
    x, y, up = axes
    centre = np.array(frame.centre)
    half = np.array(frame.half_extents)
    aspect = view_set.width / view_set.height
    vfov = math.radians(view_set.vertical_fov_deg)
    narrow = min(vfov, 2 * math.atan(math.tan(vfov / 2) * aspect))
    distance = float(np.linalg.norm(half)) / math.sin(narrow / 2) / view_set.fill
    cameras = []
    for view in view_set.views:
        az, el = math.radians(view.azimuth_deg), math.radians(view.elevation_deg)
        direction = math.cos(el) * (math.cos(az) * x + math.sin(az) * y) + math.sin(el) * up
        aim = centre + (view.aim_height - 0.5) * 2 * half[2] * up
        # Looking straight down, image up is the back, so the front sits at the bottom.
        image_up = -x if abs(view.elevation_deg) == 90 else up
        cameras.append(
            look_at(
                view.name,
                aim + distance * direction,
                aim,
                image_up,
                width=view_set.width,
                height=view_set.height,
                vertical_fov_deg=view_set.vertical_fov_deg,
            )
        )
    return tuple(cameras)


def robust_core_frame(
    points: np.ndarray,
    cameras: Sequence[Camera],
    *,
    percentiles: tuple[float, float] = (2.0, 98.0),
) -> ViewFrame:
    """Frame the robust core of a reconstruction when there is no Object Frame.

    Up is the normal of the plane through the camera centres (an orbit around the object),
    signed so the cameras look down on average. The front faces where the cameras stood on
    average, or, for a full ring, the camera with the smallest view id; neither depends on the
    cameras' order. The box spans the given percentiles of the points inside the camera ring,
    along those axes.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        raise ValueError("no points to frame")
    if not cameras:
        raise ValueError("framing needs at least one camera")
    low_pct, high_pct = percentiles
    if not 0 <= low_pct < high_pct <= 100:
        raise ValueError(f"percentiles must satisfy 0 <= low < high <= 100, got {percentiles}")

    centres = np.array([c.centre for c in cameras])
    up = _up_from_cameras(cameras, points)
    ring_centre = centres.mean(axis=0)
    core = _inside_ring(points, centres, ring_centre, up)
    x = _front_axis(np.median(core, axis=0), cameras, up)
    axes = np.stack([x, np.cross(up, x), up])

    local = core @ axes.T
    low, high = np.percentile(local, [low_pct, high_pct], axis=0)
    half = np.maximum((high - low) / 2, _MIN_HALF_EXTENT)
    centre = ((low + high) / 2) @ axes
    return ViewFrame(
        centre=as_vec3(centre),
        axes=as_mat3(axes),
        half_extents=as_vec3(half),
        source="robust_core",
    )


class RecordedViewFrame(BaseModel):
    """The Job's fallback frame, recorded once so every experiment's views match."""

    model_config = _MODEL_CONFIG

    version: PositiveInt
    frame: ViewFrame
    # What it was derived from, e.g. "experiment 3's sparse reconstruction".
    derived_from: str


VIEW_FRAMES = DocumentStore.versioned(
    kind="view frame",
    model=RecordedViewFrame,
    folder=lambda paths: paths.evidence_dir / "view-frames",
    action="view_frame.recorded",
)


def job_fallback_frame(
    job: Job, points: np.ndarray, cameras: Sequence[Camera], *, derived_from: str
) -> ViewFrame:
    """The Job's recorded fallback frame; derived from these points and recorded if none is.

    `points` and `cameras` are used only the first time, so later experiments, whose
    reconstructions differ, get the same frame and the same views.
    """
    recorded = VIEW_FRAMES.latest(job)
    if recorded is not None:
        return recorded.frame
    frame = robust_core_frame(points, cameras)
    with job.locked():
        # Another handle may have recorded one since; the first recorded frame wins.
        job.check_current()
        recorded = VIEW_FRAMES.latest(job)
        if recorded is not None:
            return recorded.frame
        VIEW_FRAMES.record_next(
            job,
            lambda v: RecordedViewFrame(version=v, frame=frame, derived_from=derived_from),
            actor="server",
            reason=f"fallback view frame from {derived_from} (no Object Frame)",
        )
    return frame


def frame_for(
    job: Job,
    object_frame: OrientedBox | None,
    points: np.ndarray,
    cameras: Sequence[Camera],
    *,
    derived_from: str,
) -> ViewFrame:
    """The Object Frame when there is one, else the Job's recorded fallback frame."""
    if object_frame is not None:
        return ViewFrame.from_box(object_frame)
    return job_fallback_frame(job, points, cameras, derived_from=derived_from)


def view_clip_box(frame: ViewFrame, view_set: ViewSet = DEFAULT_VIEW_SET) -> ClipBox | None:
    if view_set.clip_padding is None:
        return None
    pad = view_set.clip_padding
    return ClipBox(
        centre=frame.centre,
        axes=frame.axes,
        half_extents=(
            frame.half_extents[0] * pad,
            frame.half_extents[1] * pad,
            frame.half_extents[2] * pad,
        ),
    )


def render_views(
    renderer: SceneRenderer,
    kind: RenderKind,
    frame: ViewFrame,
    *,
    view_set: ViewSet = DEFAULT_VIEW_SET,
    scale: float = 1.0,
    point_size: float = 2.0,
) -> dict[str, Render]:
    """In-memory renders of the current geometry of `kind` from every fixed view."""
    clip = view_clip_box(frame, view_set)
    renders = {}
    for camera in view_cameras(frame, view_set):
        if kind == "mesh":
            renders[camera.name] = renderer.render_mesh(camera, scale=scale, clip=clip)
        else:
            renders[camera.name] = renderer.render_points(
                camera, scale=scale, point_size=point_size, clip=clip
            )
    return renders


def render_view_sheet(
    job: Job,
    renderer: SceneRenderer,
    frame: ViewFrame,
    *,
    mesh: Mesh | None = None,
    points: PointCloud | None = None,
    experiment: int | None = None,
    view_set: ViewSet = DEFAULT_VIEW_SET,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    supersample: int = 2,
    point_size: float = 2.0,
    reason: str = "",
) -> ViewSheet:
    """One contact sheet of the fixed views: a block of tiles per geometry given.

    Writes one JPEG under the Job's samples and debits the image budget by one.
    """
    kinds: list[RenderKind] = [k for k, g in (("mesh", mesh), ("points", points)) if g is not None]
    if not kinds:
        raise ValueError("a view sheet needs a mesh, a point cloud or both")
    if supersample < 1:
        raise ValueError(f"supersample must be at least 1, got {supersample}")
    if not 1 <= quality <= MAX_QUALITY:
        raise ValueError(f"JPEG quality must be 1-{MAX_QUALITY}, got {quality}")
    job.check_current()

    font = ImageFont.load_default()
    line = _line_height(font)
    columns = min(view_set.columns, len(view_set.views))
    rows = math.ceil(len(view_set.views) / columns)
    tile_w, tile_h = _tile_size(view_set, columns, rows * len(kinds), len(kinds), line, max_side)
    scale = tile_w / view_set.width

    blocks, tiles = [], []
    for kind in kinds:
        if kind == "mesh":
            assert mesh is not None
            renderer.set_mesh(mesh)
        else:
            assert points is not None
            renderer.set_points(points)
        renders = render_views(
            renderer,
            kind,
            frame,
            view_set=view_set,
            scale=scale * supersample,
            point_size=point_size * supersample,
        )
        blocks.append((kind, renders))
        tiles.extend(
            ViewTile(kind=kind, view=name, coverage=float(r.mask.mean()))
            for name, r in renders.items()
        )

    sheet = _composite(blocks, columns, (tile_w, tile_h), font, line)
    digest = views_digest(frame, view_set)
    labels = tuple(f"{t.kind}:{t.view}" for t in tiles)
    sample = deliver_sample(
        job,
        sheet,
        "views",
        labels,
        quality,
        reason or f"fixed-view sheet ({', '.join(kinds)})",
        {
            "experiment": experiment,
            "views_digest": digest,
            "frame_source": frame.source,
            "kinds": kinds,
            "empty_views": [
                label for label, t in zip(labels, tiles, strict=True) if not t.coverage
            ],
        },
    )
    return ViewSheet(sample=sample, frame=frame, views_digest=digest, tiles=tuple(tiles))


def _up_from_cameras(cameras: Sequence[Camera], points: np.ndarray) -> np.ndarray:
    centres = np.array([c.centre for c in cameras])
    forwards = np.array([c.forward for c in cameras])
    normal = None
    if len(cameras) >= 3:
        _, singular, vt = np.linalg.svd(centres - centres.mean(axis=0))
        # A ring is flat in one direction only: two comparable spreads and a small third.
        if singular[1] > _MIN_RING_FLATNESS * singular[0] and singular[2] < singular[1]:
            normal = vt[2]
    if normal is None:
        # No ring: the cameras' mean image-up. Wrong for photos stored rotated, but only
        # a last resort for one or two cameras or a straight line of them.
        down = np.array([c.rotation_matrix[1] for c in cameras]).mean(axis=0)
        normal = -down / max(np.linalg.norm(down), 1e-12)
        return normal
    tilt = float((forwards @ normal).mean())
    if abs(tilt) > 1e-3:
        return normal if tilt < 0 else -normal
    # Cameras level on average: the scene's points mostly lie below the cameras.
    below = float(np.median((points - centres.mean(axis=0)) @ normal))
    return normal if below <= 0 else -normal


def _inside_ring(
    points: np.ndarray, centres: np.ndarray, ring_centre: np.ndarray, up: np.ndarray
) -> np.ndarray:
    if len(centres) < 3:
        return points

    def horizontal(v: np.ndarray) -> np.ndarray:
        flat = v - np.outer(v @ up, up)
        return np.linalg.norm(flat, axis=1)

    radius = float(np.median(horizontal(centres - ring_centre)))
    core = points[horizontal(points - ring_centre) < radius]
    if len(core) < max(_MIN_CORE_POINTS, _MIN_CORE_SHARE * len(points)):
        return points
    return core


def _front_axis(centre: np.ndarray, cameras: Sequence[Camera], up: np.ndarray) -> np.ndarray:
    def horizontal(v: np.ndarray) -> np.ndarray:
        return v - (v @ up) * up

    centres = np.array([c.centre for c in cameras])
    radius = float(np.median([np.linalg.norm(horizontal(c - centre)) for c in centres]))
    towards = horizontal(centres.mean(axis=0) - centre)
    if np.linalg.norm(towards) <= _MIN_FRONT_OFFSET * radius:
        first = min(cameras, key=_view_order)
        towards = horizontal(first.centre_vector - centre)
    if np.linalg.norm(towards) < 1e-9:
        # Camera straight above the core: any horizontal direction will do, deterministically.
        towards = np.cross(up, np.eye(3)[int(np.argmin(np.abs(up)))])
    return towards / np.linalg.norm(towards)


def _view_order(camera: Camera) -> tuple[int, int | str]:
    # AliceVision view ids are decimal numbers; compare them as numbers.
    name = camera.name
    return (0, int(name)) if name.isdecimal() else (1, name)


def _tile_size(
    view_set: ViewSet, columns: int, rows: int, blocks: int, line: int, max_side: int
) -> tuple[int, int]:
    aspect = view_set.width / view_set.height
    width = (max_side - _GUTTER) // columns - _GUTTER
    height_room = (max_side - _GUTTER - blocks * (line + _GUTTER)) // rows - _GUTTER - line
    width = min(width, int(height_room * aspect))
    height = int(width / aspect)
    if min(width, height) < 16:
        raise ValueError(f"max_side {max_side}px is too small for {rows} rows of view tiles")
    return width, height


def _composite(
    blocks: list[tuple[RenderKind, dict[str, Render]]],
    columns: int,
    tile: tuple[int, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    line: int,
) -> Image.Image:
    tile_w, tile_h = tile
    cell_w, cell_h = tile_w + _GUTTER, tile_h + line + _GUTTER
    rows_per_block = [math.ceil(len(renders) / columns) for _, renders in blocks]
    height = _GUTTER + sum(line + _GUTTER + rows * cell_h for rows in rows_per_block)
    sheet = Image.new("RGB", (_GUTTER + columns * cell_w, height), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    y = _GUTTER
    for (kind, renders), rows in zip(blocks, rows_per_block, strict=True):
        draw.text((_GUTTER, y), KIND_TITLES[kind], _TITLE, font)
        y += line + _GUTTER
        for n, (name, render) in enumerate(renders.items()):
            x = _GUTTER + (n % columns) * cell_w
            top = y + (n // columns) * cell_h
            image = Image.fromarray(render.color).resize(tile, Image.Resampling.LANCZOS)
            sheet.paste(image, (x, top))
            empty = not render.mask.any()
            label = f"{name} (empty)" if empty else name
            draw.text((x, top + tile_h + _LABEL_PAD), label, _EMPTY if empty else _TEXT, font)
        y += rows * cell_h
    return sheet


def _line_height(font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> int:
    _, top, _, bottom = font.getbbox("Ag")
    return int(bottom - top) + _LABEL_PAD
