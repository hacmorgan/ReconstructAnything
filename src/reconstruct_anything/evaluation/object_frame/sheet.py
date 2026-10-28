"""The proposal sheet: one annotated top, front and right render of the frame (spec 3.5.1 step 4).

Points are coloured by role (object, supports, floor, neighbours, the rest), the box is drawn
over them, and the caption carries the dimensions, the floor and the frame's notes. One JPEG,
published as one budgeted sample.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...alicevision import PointCloud
from ...capture.sampling import (
    DEFAULT_MAX_SIDE,
    DEFAULT_QUALITY,
    MAX_QUALITY,
    SampleResult,
    deliver_sample,
)
from ...job import Job
from ...render.cameras import Camera, as_vec3, project
from ...render.renderer import ClipBox, SceneRenderer
from ..views import FixedView, ViewFrame, ViewSet, view_cameras
from .model import Cluster, FrameGeometry, ObjectFrame

SHEET_VIEW_SET = ViewSet(
    views=(
        FixedView(name="top", azimuth_deg=0, elevation_deg=90),
        FixedView(name="front", azimuth_deg=0, elevation_deg=0),
        FixedView(name="right", azimuth_deg=90, elevation_deg=0),
    ),
    vertical_fov_deg=40,
    fill=0.95,
    width=1024,
    height=768,
    columns=3,
    clip_padding=None,
)

# Point roles.
OTHER, FLOOR, OBJECT, SUPPORT, FIRST_NEIGHBOUR = 0, 1, 2, 3, 4

_BOX_COLOUR = (255, 210, 40)
_FLOOR_COLOUR = (90, 90, 90)
_OBJECT_COLOUR = (120, 220, 140)
_SUPPORT_COLOUR = (40, 170, 90)
_OTHER_COLOUR = (150, 150, 150)
_NEIGHBOUR_COLOURS = (
    (90, 160, 255),
    (230, 120, 230),
    (255, 140, 90),
    (120, 230, 230),
    (200, 160, 255),
    (255, 120, 150),
)
_BACKGROUND = (24, 24, 24)
_TEXT = (235, 235, 235)
_WARN = (255, 110, 110)
_GUTTER = 4
# Corner index pairs along x, then y, then z (corners have x varying fastest).
_EDGES = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7))
_EDGES += ((0, 4), (1, 5), (2, 6), (3, 7))


def context_frame(frame: FrameGeometry, margin: float = 0.08, reach: float = 0.25) -> ViewFrame:
    """The box grown over the floor below it, its supports and the neighbours within `reach`
    of its largest dimension, plus a margin: what the sheet's views are framed on, so a
    neighbour the box leaves out is still seen, without far clutter shrinking the object."""
    axes = np.array(frame.axes)
    centre = axes @ np.array(frame.centre)
    low, high = centre - frame.half_extents, centre + frame.half_extents
    near = [n for n in frame.neighbours if n.gap <= reach * max(frame.dimensions)]
    for cluster in [*frame.supports, *near]:
        low, high = np.minimum(low, cluster.low), np.maximum(high, cluster.high)
    low[2] = min(low[2], frame.floor.level)
    pad = margin * (high - low).max()
    low, high = low - pad, high + pad
    return ViewFrame(
        centre=as_vec3(((low + high) / 2) @ axes),
        axes=frame.axes,
        half_extents=as_vec3((high - low) / 2),
        source="object_frame",
    )


def point_roles(frame: FrameGeometry, points: np.ndarray) -> np.ndarray:
    """Per point: `FLOOR`, `FIRST_NEIGHBOUR + k` inside neighbour k+1's bounds, `SUPPORT`,
    `OBJECT` (in the box), else `OTHER`; earlier roles win, so a neighbour reaching into the
    box and the floor under it keep their own colours."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    axes = np.array(frame.axes)
    local = points @ axes.T
    roles = np.full(len(points), OTHER, dtype=np.int64)
    centre = axes @ np.array(frame.centre)
    roles[np.all(np.abs(local - centre) <= frame.half_extents, axis=1)] = OBJECT
    for s in frame.supports:
        roles[_inside(local, s)] = SUPPORT
    for k, n in reversed(list(enumerate(frame.neighbours))):
        roles[_inside(local, n)] = FIRST_NEIGHBOUR + k
    roles[np.abs(frame.floor.heights(points)) <= frame.floor.band] = FLOOR
    return roles


def _inside(local: np.ndarray, cluster: Cluster) -> np.ndarray:
    return np.all((local >= cluster.low) & (local <= cluster.high), axis=1)


def object_frame_sheet(
    job: Job,
    renderer: SceneRenderer,
    frame: ObjectFrame,
    points: PointCloud,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    supersample: int = 2,
    point_size: float = 2.0,
    reason: str = "",
) -> SampleResult:
    """Top, front and right views with the box drawn; one JPEG, one image off the budget."""
    if not 1 <= quality <= MAX_QUALITY:
        raise ValueError(f"JPEG quality must be 1-{MAX_QUALITY}, got {quality}")
    if supersample < 1:
        raise ValueError(f"supersample must be at least 1, got {supersample}")
    job.check_current()
    view_set = SHEET_VIEW_SET
    context = context_frame(frame)
    palette = np.array(
        [_OTHER_COLOUR, _FLOOR_COLOUR, _OBJECT_COLOUR, _SUPPORT_COLOUR]
        + [_neighbour_colour(k) for k in range(len(frame.neighbours))],
        dtype=np.uint8,
    )
    renderer.set_points(PointCloud(points.points, palette[point_roles(frame, points.points)]))
    h = context.half_extents
    clip = ClipBox(
        centre=context.centre, axes=context.axes, half_extents=(h[0] * 1.2, h[1] * 1.2, h[2] * 1.2)
    )

    font = ImageFont.load_default()
    line = _line_height(font)
    caption = _caption(frame)
    tile_w = (max_side - _GUTTER) // len(view_set.views) - _GUTTER
    tile_h = int(tile_w * view_set.height / view_set.width)
    scale = tile_w / view_set.width
    tiles = []
    for camera in view_cameras(context, view_set):
        render = renderer.render_points(
            camera, scale=scale * supersample, point_size=point_size * supersample, clip=clip
        )
        image = Image.fromarray(render.color).resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        _annotate(image, camera, frame, scale, font)
        tiles.append((camera.name, image))

    width = _GUTTER + len(tiles) * (tile_w + _GUTTER)
    height = _GUTTER + tile_h + line + _GUTTER + len(caption) * line + _GUTTER
    sheet = Image.new("RGB", (width, height), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for n, (name, image) in enumerate(tiles):
        x = _GUTTER + n * (tile_w + _GUTTER)
        sheet.paste(image, (x, _GUTTER))
        draw.text((x, _GUTTER + tile_h + 2), name, _TEXT, font)
    y = _GUTTER + tile_h + line + _GUTTER
    for text, warn in caption:
        draw.text((_GUTTER, y), text, _WARN if warn else _TEXT, font)
        y += line
    return deliver_sample(
        job,
        sheet,
        "object-frame",
        tuple(name for name, _ in tiles),
        quality,
        reason or f"object frame {frame.version} sheet",
        {"object_frame": frame.version, "notes": [n.text for n in frame.notes()]},
    )


def _neighbour_colour(k: int) -> tuple[int, int, int]:
    return _NEIGHBOUR_COLOURS[k % len(_NEIGHBOUR_COLOURS)]


def _annotate(
    image: Image.Image,
    camera: Camera,
    frame: FrameGeometry,
    scale: float,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    draw = ImageDraw.Draw(image)
    axes = np.array(frame.axes)
    labelled = [(f"#{n.id}", n, _neighbour_colour(k)) for k, n in enumerate(frame.neighbours)]
    labelled += [("support", s, _SUPPORT_COLOUR) for s in frame.supports]
    for label, cluster, colour in labelled:
        corners = _corners(np.array(cluster.low), np.array(cluster.high), axes)
        _draw_box(draw, camera, corners, scale, colour, 1)
        uv, z = project(camera, np.array([cluster.centre]))
        if z[0] > 0 and label.startswith("#"):
            draw.text(tuple(uv[0] * scale), label, colour, font)
    _draw_box(draw, camera, frame.corners(), scale, _BOX_COLOUR, 2)


def _corners(low: np.ndarray, high: np.ndarray, axes: np.ndarray) -> np.ndarray:
    pick = np.array([[sx, sy, sz] for sz in (0, 1) for sy in (0, 1) for sx in (0, 1)])
    return np.where(pick, high, low) @ axes


def _draw_box(
    draw: ImageDraw.ImageDraw,
    camera: Camera,
    corners: np.ndarray,
    scale: float,
    colour: tuple[int, int, int],
    width: int,
) -> None:
    uv, z = project(camera, corners)
    px = (uv + 0.5) * scale - 0.5
    for i, j in _EDGES:
        if z[i] > 0 and z[j] > 0:
            draw.line([tuple(px[i]), tuple(px[j])], fill=colour, width=width)


def _caption(frame: ObjectFrame) -> list[tuple[str, bool]]:
    d = frame.dimensions
    n = frame.floor.normal
    head = (
        f"object frame v{frame.version}: depth x width x height = "
        f"{d[0]:.3g} x {d[1]:.3g} x {d[2]:.3g} (model units); top {frame.box_top_above_floor:.3g}"
        f" above the floor, normal ({n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f}); yellow box, green "
        "object, dark green supports, grey floor"
    )
    return [(head, False), *((note.text, note.warn) for note in frame.notes())]


def _line_height(font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> int:
    _, top, _, bottom = font.getbbox("Ag")
    return int(bottom - top) + 4
