"""Masking: Mask Sets seeded from the Object Frame, optionally refined by a segmenter (spec 3.2).

**Targets.** A mask set keeps the frame's object, any of its reported neighbours, or both
(`targets`), each as a box in the frame's axes: the frame's own box for the object, a
neighbour's padded bounds for a neighbour. A target's points are the sparse points with its role
(`object_frame.point_roles`), so a neighbour reaching under the object's overhang keeps its own
points. Every other object's points are what a segmenter is told to leave out.

**Masks**, per solved camera, on the stored pixel grid at the image's full size:

- projection: each target box projected into the camera (its silhouette's convex hull), with
  the target's points drawn as discs over it;
- refined: for each target, the segmenter is prompted several ways (`MaskParams.prompts`) and,
  of all its candidate masks clipped to the projected box grown by a margin, the one agreeing
  best with the target's discs is kept; then it is united with the discs. The union is what
  stops refinement dropping reconstructed parts (thin legs a segmenter misses). A target whose
  kept mask still leaves out most of its discs keeps its projected box instead.

**Engine contract** (PrepareDenseScene, AliceVision 3.3): `masksFolders` is searched for
`<viewId>.<maskExtension>`, then `<image stem>.<maskExtension>`; a pixel is masked out where the
mask is 0. A mask whose size is not the image's is ignored with only a log warning, so sizes are
checked here against both the intrinsic and the image file. Masks are named by view id, which is
unique where image stems need not be.

Folders are write-once at `masks/<name>/<digest>` (`pipeline_config.mask_set_folder`); the
records, with provenance and per-view coverage, are versioned documents.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
from PIL import Image, ImageDraw
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    field_validator,
    model_validator,
)

from ..alicevision import read_sfm_json
from ..engine.pipeline_config import (
    MaskSetInput,
    mask_set_digest,
    mask_set_folder,
    mask_set_input,
)
from ..evaluation.object_frame import OBJECT_FRAMES, FrameGeometry, ObjectFrame, SfmIdentity
from ..evaluation.object_frame.sheet import FIRST_NEIGHBOUR, OBJECT, SUPPORT, point_roles
from ..job import NAME_PATTERN, DocumentStore, Job
from ..job.ledger import Actor
from ..render.cameras import Camera, cameras_from_sfm, project
from .curation import load_selection, working_copy_path
from .sampling import DEFAULT_MAX_SIDE, DEFAULT_QUALITY, SampleResult, deliver_sample
from .segmenter import (
    PixelBox,
    Segmenter,
    SegmenterChoice,
    SegmenterInfo,
    SegmenterPrompt,
    segmenter_device,
)

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

# PrepareDenseScene.maskExtension's default, which the pipeline leaves as it is.
MASK_EXTENSION = "png"

Target = Literal["object"] | PositiveInt
Method = Literal["projection", "refined"]
# A segmenter prompt's box: the projected frame box, or the box around the target's visible
# points (tighter when the frame is padded or seen at a slant, but it loses parts the sparse
# cloud has no points on); "clicks" is the points box with clicks on visible target points and
# on other objects' visible points inside it.
PromptKind = Literal["frame", "points", "clicks"]


class MaskingError(ValueError):
    """A mask set cannot be made from these inputs; the message says why."""


class MaskParams(BaseModel):
    """Lengths in pixels are shares of the image's long side."""

    model_config = _MODEL_CONFIG

    # Samples along each box edge, so the silhouette follows lens distortion.
    edge_samples: PositiveInt = 16
    # Radius of the disc each target point is drawn as.
    point_radius: float = Field(default=0.012, gt=0)
    # The segmenter's mask is clipped to the projected box grown by this much.
    box_margin: float = Field(default=0.03, ge=0)
    # How the segmenter is prompted for each target; every candidate mask competes.
    prompts: tuple[PromptKind, ...] = Field(default=("frame", "points", "clicks"), min_length=1)
    # Clicks in a "clicks" prompt: on visible target points, and on visible points of other
    # objects inside the prompt box (away from the target's points).
    positives: NonNegativeInt = 4
    negatives: NonNegativeInt = 4
    # A point is hidden when a point in its cell (this size) is nearer by this share of depth.
    visibility_cell: float = Field(default=0.006, gt=0)
    visibility_tolerance: float = Field(default=0.05, ge=0)
    # A segmenter mask that leaves out more than this share of a target's discs has segmented
    # something else (the floor, a neighbour, the background): that target keeps its projected
    # box in that view. None always keeps the union.
    max_restored: float | None = Field(default=0.6, ge=0, le=1)


class TargetChoice(BaseModel):
    """The candidate mask kept for one target in one view."""

    model_config = _MODEL_CONFIG

    target: str
    kind: PromptKind
    prompt: SegmenterPrompt
    candidate: NonNegativeInt
    # Intersection over union of the clipped candidate with the target's discs.
    agreement: float
    # How many candidate masks it was chosen from.
    tried: PositiveInt
    # Share of the target's discs the kept candidate leaves out; over `MaskParams.max_restored`
    # the target falls back to its projected box.
    restored: float
    fallback: bool = False


class ViewMask(BaseModel):
    """One view's mask: shares are of the image's pixels unless stated."""

    model_config = _MODEL_CONFIG

    view_id: str
    image: str
    width: PositiveInt
    height: PositiveInt
    coverage: float
    box_coverage: float
    points_coverage: float
    # The targets' points that project into the image.
    target_points: NonNegativeInt
    # Refined sets only: the segmenter's raw mask; the share of it outside the grown box (cut
    # off); and the share of the points' discs it left out (put back by the union).
    segmenter_coverage: float | None = None
    clipped: float | None = None
    restored: float | None = None
    # Some target's segmenter mask was rejected (`MaskParams.max_restored`): its projected box
    # is used (`choices` says which).
    fallback: bool = False
    choices: tuple[TargetChoice, ...] = ()


class MaskSet(BaseModel):
    """A recorded Mask Set: its folder, how it was made, and how much of each image it keeps."""

    model_config = _MODEL_CONFIG

    version: PositiveInt
    name: str
    digest: str
    method: Method
    frame_version: PositiveInt
    sfm: SfmIdentity
    targets: tuple[Target, ...]
    selection: str | None = None
    params: MaskParams
    segmenter: SegmenterInfo | None = None
    views: tuple[ViewMask, ...]
    description: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.method == "refined") != (self.segmenter is not None):
            raise ValueError("a refined mask set names its segmenter; a projection one does not")
        if not self.views:
            raise ValueError("a mask set holds at least one view")
        return self

    @property
    def coverage(self) -> tuple[float, float, float]:
        """Least, mean and most share of an image kept."""
        values = [v.coverage for v in self.views]
        return min(values), float(np.mean(values)), max(values)

    def folder(self, job: Job) -> Path:
        return mask_set_folder(job, self.name, self.digest)

    def engine_input(self, job: Job) -> MaskSetInput:
        """What a Pipeline Configuration takes to use these masks."""
        return mask_set_input(job, self.name, self.digest)


MASK_SETS = DocumentStore.versioned(
    kind="mask set",
    model=MaskSet,
    folder=lambda paths: paths.mask_set_records_dir,
    action="mask_set.created",
)


# --- geometry -------------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetRegion:
    """A target's box in the world and its points."""

    label: str
    centre: np.ndarray
    axes: np.ndarray  # rows: the box's axes
    half_extents: np.ndarray
    points: np.ndarray


class _Targets(BaseModel):
    model_config = _MODEL_CONFIG

    targets: tuple[Target, ...] = Field(min_length=1)

    @field_validator("targets")
    @classmethod
    def _distinct(cls, targets: tuple[Target, ...]) -> tuple[Target, ...]:
        if len(set(targets)) != len(targets):
            raise ValueError(f"targets repeat: {targets}")
        return targets


def target_regions(
    frame: FrameGeometry, points: np.ndarray, targets: Sequence[Target]
) -> tuple[tuple[TargetRegion, ...], np.ndarray]:
    """The targets' regions, and the points of every other object (the frame's object and its
    neighbours, less the targets) for negative clicks."""
    targets = _Targets(targets=tuple(targets)).targets
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    roles = point_roles(frame, points)
    axes = np.array(frame.axes)
    index = {n.id: k for k, n in enumerate(frame.neighbours)}
    unknown = [t for t in targets if t != "object" and t not in index]
    if unknown:
        known = sorted(index) or "none"
        raise MaskingError(f"no neighbour {unknown} in object frame; its neighbours: {known}")
    regions = []
    taken = np.zeros(len(points), dtype=bool)
    for target in targets:
        if target == "object":
            members = (roles == OBJECT) | (roles == SUPPORT)
            centre = np.array(frame.centre)
            half = np.array(frame.half_extents)
            label = "object"
        else:
            k = index[target]
            n = frame.neighbours[k]
            low, high = np.array(n.low), np.array(n.high)
            pad = frame.params.padding * (high - low)
            low, high = low - pad, high + pad
            members = roles == FIRST_NEIGHBOUR + k
            centre = ((low + high) / 2) @ axes
            half = (high - low) / 2
            label = f"neighbour {target}"
        taken |= members
        regions.append(TargetRegion(label, centre, axes, half, points[members]))
    objects = (roles == OBJECT) | (roles == SUPPORT) | (roles >= FIRST_NEIGHBOUR)
    return tuple(regions), points[objects & ~taken]


# Corner index pairs along x, then y, then z (corners have x varying fastest).
_EDGES = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7))
_EDGES += ((0, 4), (1, 5), (2, 6), (3, 7))


def _edge_points(region: TargetRegion, samples: int) -> np.ndarray:
    signs = np.array([[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])
    corners = region.centre + (signs * region.half_extents) @ region.axes
    t = np.linspace(0.0, 1.0, samples + 1)[:, None]
    return np.vstack([corners[a] + t * (corners[b] - corners[a]) for a, b in _EDGES])


def box_outline(camera: Camera, region: TargetRegion, samples: int) -> np.ndarray | None:
    """The projected box's silhouette as a convex polygon `(K, 2)`, in pixels; None when the box
    reaches behind the camera (its projection is unbounded: the whole image)."""
    uv, z = project(camera, _edge_points(region, samples))
    if np.any(z <= 0) or not np.all(np.isfinite(uv)):
        return None
    return _convex_hull(uv)


def _convex_hull(flat: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain, counter-clockwise, without repeated end points."""
    pts = np.unique(flat, axis=0)
    if len(pts) < 3:
        return pts

    def half(sequence: np.ndarray) -> list[np.ndarray]:
        chain: list[np.ndarray] = []
        for p in sequence:
            while len(chain) >= 2:
                o, a = chain[-2], chain[-1]
                if (a[0] - o[0]) * (p[1] - o[1]) - (a[1] - o[1]) * (p[0] - o[0]) > 0:
                    break
                chain.pop()
            chain.append(p)
        return chain

    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _polygon_mask(
    size: tuple[int, int], outline: np.ndarray | None, grow: float = 0.0
) -> np.ndarray:
    width, height = size
    if outline is None:
        return np.ones((height, width), dtype=bool)
    canvas = Image.new("L", size, 0)
    if len(outline) >= 3:
        draw = ImageDraw.Draw(canvas)
        polygon = [(float(x), float(y)) for x, y in outline]
        draw.polygon(polygon, fill=255)
        if grow > 0:
            # Thick edges plus a disc at each corner: the polygon dilated by `grow`, corners
            # included (a wide line alone leaves them notched).
            draw.line([*polygon, polygon[0]], fill=255, width=max(1, round(2 * grow)))
            for x, y in polygon:
                draw.ellipse((x - grow, y - grow, x + grow, y + grow), fill=255)
    return np.asarray(canvas) > 0


def _long_side(camera: Camera) -> int:
    return max(camera.width, camera.height)


def _in_image(camera: Camera, uv: np.ndarray, margin: float = 0.0) -> np.ndarray:
    finite = np.all(np.isfinite(uv), axis=1)
    u, v = np.where(finite[:, None], uv, -np.inf).T
    return (
        finite
        & (u >= -margin)
        & (v >= -margin)
        & (u <= camera.width - 1 + margin)
        & (v <= camera.height - 1 + margin)
    )


def points_mask(camera: Camera, points: np.ndarray, radius: float) -> tuple[np.ndarray, int]:
    """Discs of `radius` pixels at the points' projections, and how many points land in view."""
    canvas = Image.new("L", (camera.width, camera.height), 0)
    uv, _ = project(camera, points)
    inside = _in_image(camera, uv, radius)
    seen = int(_in_image(camera, uv).sum())
    if inside.any():
        # Points in the same pixel draw the same disc; a coarser grid would move discs off
        # their points.
        centres = np.unique(np.round(uv[inside]), axis=0)
        draw = ImageDraw.Draw(canvas)
        for x, y in centres:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return np.asarray(canvas) > 0, seen


def visible(
    camera: Camera, points: np.ndarray, occluders: np.ndarray, params: MaskParams
) -> np.ndarray:
    """Per point, in view and not behind a nearer point of `occluders` in its cell: a z-buffer
    over the sparse cloud, good enough to place clicks, never to cut a mask."""
    uv, z = project(camera, points)
    ok = _in_image(camera, uv) & (z > 0)
    cell = max(1.0, params.visibility_cell * _long_side(camera))
    cols = int(np.ceil(camera.width / cell))
    rows = int(np.ceil(camera.height / cell))
    nearest = np.full(cols * rows, np.inf)
    ouv, oz = project(camera, occluders)
    ook = _in_image(camera, ouv) & (oz > 0)
    np.minimum.at(nearest, _cells(ouv[ook], cell, cols, rows), oz[ook])
    result = np.zeros(len(points), dtype=bool)
    here = _cells(uv[ok], cell, cols, rows)
    result[ok] = z[ok] <= nearest[here] * (1 + params.visibility_tolerance)
    return result


def _cells(uv: np.ndarray, cell: float, cols: int, rows: int) -> np.ndarray:
    c = np.clip((uv[:, 0] // cell).astype(np.int64), 0, cols - 1)
    r = np.clip((uv[:, 1] // cell).astype(np.int64), 0, rows - 1)
    return r * cols + c


def _spread(uv: np.ndarray, count: int) -> list[tuple[float, float]]:
    """Up to `count` of the pixels, far apart: the one nearest their middle, then farthest-first."""
    if count == 0 or not len(uv):
        return []
    chosen = [int(np.argmin(np.linalg.norm(uv - np.median(uv, axis=0), axis=1)))]
    gap = np.linalg.norm(uv - uv[chosen[0]], axis=1)
    while len(chosen) < min(count, len(uv)):
        nxt = int(np.argmax(gap))
        if gap[nxt] == 0:
            break
        chosen.append(nxt)
        gap = np.minimum(gap, np.linalg.norm(uv - uv[nxt], axis=1))
    return [(float(uv[k, 0]), float(uv[k, 1])) for k in chosen]


def _clip_box(camera: Camera, x0: float, y0: float, x1: float, y1: float) -> PixelBox | None:
    x0, y0 = max(x0, 0.0), max(y0, 0.0)
    x1, y1 = min(x1, camera.width - 1.0), min(y1, camera.height - 1.0)
    if x1 <= x0 or y1 <= y0:
        return None
    return PixelBox(x0=x0, y0=y0, x1=x1, y1=y1)


def prompt_for(
    camera: Camera,
    region: TargetRegion,
    outline: np.ndarray | None,
    others: np.ndarray,
    target_disc: np.ndarray,
    params: MaskParams,
    kind: PromptKind = "frame",
) -> SegmenterPrompt | None:
    """A segmenter prompt for one target in one view; None when the target is out of view."""
    if outline is None:
        box = _clip_box(camera, 0, 0, camera.width - 1, camera.height - 1)
    else:
        box = _clip_box(camera, *outline.min(axis=0), *outline.max(axis=0))
    if box is None:
        return None
    occluders = np.vstack([region.points, others])
    uv, _ = project(camera, region.points)
    seen = visible(camera, region.points, occluders, params)
    if kind == "frame":
        return SegmenterPrompt(box=box)
    if seen.any():
        radius = params.point_radius * _long_side(camera)
        lo = np.percentile(uv[seen], 1, axis=0) - radius
        hi = np.percentile(uv[seen], 99, axis=0) + radius
        tight = _clip_box(
            camera, max(lo[0], box.x0), max(lo[1], box.y0), min(hi[0], box.x1), min(hi[1], box.y1)
        )
        box = tight or box
    if kind == "points":
        return SegmenterPrompt(box=box)
    positive = _spread(uv[seen], params.positives)
    negative: list[tuple[float, float]] = []
    if params.negatives and len(others):
        ouv, _ = project(camera, others)
        oseen = visible(camera, others, occluders, params)
        x0, y0, x1, y1 = box.as_xyxy()
        inside = oseen & (ouv[:, 0] >= x0) & (ouv[:, 0] <= x1) & (ouv[:, 1] >= y0)
        inside &= ouv[:, 1] <= y1
        candidates = ouv[inside]
        cols = np.clip(candidates[:, 0].astype(np.int64), 0, camera.width - 1)
        rows = np.clip(candidates[:, 1].astype(np.int64), 0, camera.height - 1)
        negative = _spread(candidates[~target_disc[rows, cols]], params.negatives)
    return SegmenterPrompt(box=box, positive=tuple(positive), negative=tuple(negative))


# --- one view -------------------------------------------------------------------------------


def _share(mask: np.ndarray) -> float:
    return float(mask.mean())


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def mask_view(
    camera: Camera,
    regions: Sequence[TargetRegion],
    others: np.ndarray,
    params: MaskParams,
    *,
    image: np.ndarray | None = None,
    segmenter: Segmenter | None = None,
) -> tuple[np.ndarray, ViewMask]:
    """One camera's mask `(H, W)` bool and its record. With a segmenter, `image` is the photo."""
    size = (camera.width, camera.height)
    radius = params.point_radius * _long_side(camera)
    outlines = [box_outline(camera, r, params.edge_samples) for r in regions]
    box = np.zeros((camera.height, camera.width), dtype=bool)
    discs = np.zeros_like(box)
    boxes_by_target = []
    discs_by_target = []
    seen = 0
    for region, outline in zip(regions, outlines, strict=True):
        boxes_by_target.append(_polygon_mask(size, outline))
        box |= boxes_by_target[-1]
        disc, count = points_mask(camera, region.points, radius)
        discs |= disc
        discs_by_target.append(disc)
        seen += count
    record = dict(
        view_id=camera.name,
        image=camera.image_path or "",
        width=camera.width,
        height=camera.height,
        box_coverage=_share(box),
        points_coverage=_share(discs),
        target_points=seen,
    )
    if segmenter is None:
        mask = box | discs
        return mask, ViewMask(coverage=_share(mask), **record)
    if image is None or image.shape[:2] != (camera.height, camera.width):
        raise MaskingError(f"view {camera.name}: the segmenter needs its {size} photo")
    margin = params.box_margin * _long_side(camera)
    tried: list[tuple[int, PromptKind, SegmenterPrompt]] = []
    grown = []
    for t, (region, outline, disc) in enumerate(
        zip(regions, outlines, discs_by_target, strict=True)
    ):
        grown.append(_polygon_mask(size, outline, margin))
        seen_prompts: list[SegmenterPrompt] = []
        for kind in params.prompts:
            prompt = prompt_for(camera, region, outline, others, disc, params, kind)
            if prompt is not None and prompt not in seen_prompts:
                seen_prompts.append(prompt)
                tried.append((t, kind, prompt))
    stacks = segmenter.segment(image, [p for _, _, p in tried]) if tried else []
    best: dict[int, tuple[float, int, int, np.ndarray]] = {}
    counts: dict[int, int] = {}
    if len(stacks) != len(tried):
        raise MaskingError(f"the segmenter answered {len(stacks)} of {len(tried)} prompts")
    for k, ((t, _, _), stack) in enumerate(zip(tried, stacks, strict=True)):
        stack = np.asarray(stack)
        if stack.dtype != bool or stack.ndim != 3 or stack.shape[1:] != box.shape:
            raise MaskingError(
                f"the segmenter's masks for view {camera.name} are {stack.dtype} "
                f"{stack.shape}; expected bool (K, {camera.height}, {camera.width})"
            )
        for c, candidate in enumerate(stack):
            counts[t] = counts.get(t, 0) + 1
            agreement = _iou(candidate & grown[t], discs_by_target[t])
            if t not in best or agreement > best[t][0]:
                best[t] = (agreement, k, c, candidate)
    raw = np.zeros_like(box)
    kept = np.zeros_like(box)
    mask = discs.copy()
    choices = []
    for t, (agreement, k, c, candidate) in sorted(best.items(), key=lambda item: item[0]):
        clipped = candidate & grown[t]
        raw |= candidate
        kept |= clipped
        disc = discs_by_target[t]
        area = disc.sum()
        restored = float((disc & ~clipped).sum() / area) if area else 0.0
        fallback = params.max_restored is not None and restored > params.max_restored
        mask |= boxes_by_target[t] if fallback else clipped
        _, kind, prompt = tried[k]
        choices.append(
            TargetChoice(
                target=regions[t].label,
                kind=kind,
                prompt=prompt,
                candidate=c,
                agreement=agreement,
                tried=counts[t],
                restored=restored,
                fallback=fallback,
            )
        )
    disc_area = discs.sum()
    restored = float((discs & ~kept).sum() / disc_area) if disc_area else 0.0
    return mask, ViewMask(
        coverage=_share(mask),
        segmenter_coverage=_share(raw),
        clipped=_share(raw & ~kept),
        restored=restored,
        fallback=any(choice.fallback for choice in choices),
        choices=tuple(choices),
        **record,
    )


# --- images ---------------------------------------------------------------------------------


def _image_file(camera: Camera) -> Path:
    if not camera.image_path:
        raise MaskingError(f"view {camera.name} has no image path")
    path = Path(camera.image_path)
    if not path.is_file():
        raise MaskingError(f"view {camera.name}: image {path} is missing")
    return path


def check_image_size(camera: Camera) -> Path:
    """The view's photo, checked to be on the camera's pixel grid: PrepareDenseScene ignores a
    mask of any other size with only a log warning."""
    path = _image_file(camera)
    with Image.open(path) as img:
        if img.size != (camera.width, camera.height):
            raise MaskingError(
                f"view {camera.name}: {path} is {img.size[0]}x{img.size[1]} but the solve has "
                f"{camera.width}x{camera.height}; masks must match the stored image exactly"
            )
    return path


def read_photo(camera: Camera) -> np.ndarray:
    """The stored pixels, RGB, with no EXIF orientation applied (the solve's grid)."""
    with Image.open(check_image_size(camera)) as img:
        return np.asarray(img.convert("RGB"))


# --- the Job --------------------------------------------------------------------------------


def _cameras_for(
    job: Job, sfm_json: Path, frame: ObjectFrame, selection: str | None
) -> tuple[tuple[Camera, ...], np.ndarray]:
    identity = SfmIdentity.of_file(sfm_json)
    if identity != frame.sfm:
        raise MaskingError(
            f"object frame {frame.version} was derived from another SfM output "
            f"({frame.derived_from}); derive a frame from {sfm_json} first"
        )
    sfm = read_sfm_json(sfm_json)
    cameras = cameras_from_sfm(sfm)
    if selection is not None:
        chosen = load_selection(job, selection)
        allowed = {str(working_copy_path(job, image)) for image in chosen.included}
        cameras = tuple(c for c in cameras if c.image_path in allowed)
        if not cameras:
            raise MaskingError(f"no solved view of {sfm_json} is in selection '{selection}'")
    if not cameras:
        raise MaskingError(f"{sfm_json} has no solved views")
    return cameras, sfm.landmarks


@dataclass
class _Staging:
    folder: Path

    def write(self, view_id: str, mask: np.ndarray) -> None:
        image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
        image.save(self.folder / f"{view_id}.{MASK_EXTENSION}")


@contextmanager
def _staged(job: Job, name: str) -> Iterator[_Staging]:
    if not NAME_PATTERN.fullmatch(name):
        raise MaskingError(f"mask set name {name!r} must be 1-64 lowercase letters, digits or '-'")
    parent = job.paths.mask_sets_dir / name
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / f".staging-{uuid.uuid4().hex}"
    folder.mkdir()
    try:
        yield _Staging(folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _publish(job: Job, name: str, staging: Path) -> str:
    """Move the staged masks to their write-once folder; the digest names it."""
    digest = mask_set_digest(staging)
    target = mask_set_folder(job, name, digest)
    if not target.exists():
        try:
            staging.rename(target)
            return digest
        except OSError:
            # Another create of the same masks published them first.
            if not target.is_dir():
                raise
    if mask_set_digest(target) != digest:
        raise MaskingError(f"{target} holds other masks than its name says; remove it")
    return digest


def create_mask_set(
    job: Job,
    name: str,
    *,
    frame_version: int,
    sfm_json: Path,
    targets: Sequence[Target] = ("object",),
    params: MaskParams | None = None,
    segmenter: SegmenterChoice | None = None,
    selection: str | None = None,
    description: str = "",
    actor: Actor = "agent",
    reason: str = "",
) -> MaskSet:
    """Make, write and record a mask set for every solved view (of `selection`, if given).

    `sfm_json` must be the SfM output the frame was derived from. With `segmenter`, the masks
    are refined, and the segmenter is built and run inside the GPU gate (`segmenter_device`).
    """
    params = params or MaskParams()
    frame = OBJECT_FRAMES.load(job, frame_version)
    cameras, landmarks = _cameras_for(job, sfm_json, frame, selection)
    regions, others = target_regions(frame, landmarks, targets)
    for camera in cameras:
        check_image_size(camera)
    with _staged(job, name) as staging:
        info, views = _write_masks(staging, cameras, regions, others, params, job, segmenter)
        digest = _publish(job, name, staging.folder)
    document = MASK_SETS.create_next(
        job,
        lambda v: MaskSet(
            version=v,
            name=name,
            digest=digest,
            method="projection" if info is None else "refined",
            frame_version=frame_version,
            sfm=frame.sfm,
            targets=tuple(targets),
            selection=selection,
            params=params,
            segmenter=info,
            views=views,
            description=description,
        ),
        actor=actor,
        reason=reason or f"mask set '{name}' from object frame {frame_version}",
        details={"name": name, "digest": digest, "frame_version": frame_version},
    )
    return document


def _write_masks(
    staging: _Staging,
    cameras: Sequence[Camera],
    regions: Sequence[TargetRegion],
    others: np.ndarray,
    params: MaskParams,
    job: Job,
    choice: SegmenterChoice | None,
) -> tuple[SegmenterInfo | None, tuple[ViewMask, ...]]:
    views = []
    if choice is None:
        for camera in cameras:
            mask, view = mask_view(camera, regions, others, params)
            staging.write(camera.name, mask)
            views.append(view)
        return None, tuple(views)
    with segmenter_device(job, choice.device, vram_bytes=choice.vram_bytes) as grant:
        segmenter = choice.build(grant)
        try:
            for camera in cameras:
                mask, view = mask_view(
                    camera, regions, others, params, image=read_photo(camera), segmenter=segmenter
                )
                staging.write(camera.name, mask)
                views.append(view)
        finally:
            segmenter.close()
        return segmenter.info, tuple(views)


def load_mask_set(job: Job, version: int) -> MaskSet:
    return MASK_SETS.load(job, version)


def read_mask(job: Job, mask_set: MaskSet, view_id: str) -> np.ndarray:
    path = mask_set.folder(job) / f"{view_id}.{MASK_EXTENSION}"
    with Image.open(path) as img:
        return np.asarray(img.convert("L")) > 0


# --- spot check -----------------------------------------------------------------------------


_TILE_GUTTER = 4
_BACKGROUND = (24, 24, 24)
_TEXT = (235, 235, 235)
_OUTLINE = (255, 210, 40)
_BOX = (90, 160, 255)
_POSITIVE = (80, 230, 120)
_NEGATIVE = (255, 90, 90)
_DIM = 0.3


def spot_check_views(mask_set: MaskSet, count: int) -> tuple[str, ...]:
    """`count - 1` views spread through the set, plus its worst: the most restored by the union
    (refined), or the least kept (projection)."""
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    views = mask_set.views
    if count >= len(views):
        return tuple(v.view_id for v in views)
    if mask_set.method == "refined":
        worst = max(views, key=lambda v: v.restored or 0.0)
    else:
        worst = min(views, key=lambda v: v.coverage)
    spread = [views[round(k)] for k in np.linspace(0, len(views) - 1, count)]
    picked = [v for v in spread if v.view_id != worst.view_id][: count - 1]
    return tuple(v.view_id for v in [*picked, worst])


def _overlay(job: Job, mask_set: MaskSet, view: ViewMask, side: int) -> Image.Image:
    with Image.open(view.image) as img:
        photo = img.convert("RGB")
    mask = Image.fromarray(read_mask(job, mask_set, view.view_id).astype(np.uint8) * 255, "L")
    scale = side / max(photo.size)
    size = (max(1, round(photo.width * scale)), max(1, round(photo.height * scale)))
    photo = photo.resize(size, Image.Resampling.BILINEAR)
    small = mask.resize(size, Image.Resampling.NEAREST)
    dim = photo.point(lambda v: int(v * _DIM))
    tile = Image.composite(photo, dim, small)
    edges = np.asarray(small) > 0
    border = edges & ~_eroded(edges)
    pixels = np.array(tile)
    pixels[border] = _OUTLINE
    tile = Image.fromarray(pixels)
    draw = ImageDraw.Draw(tile)
    for prompt in (c.prompt for c in view.choices):
        x0, y0, x1, y1 = (c * scale for c in prompt.box.as_xyxy())
        draw.rectangle((x0, y0, x1, y1), outline=_BOX, width=2)
        for clicks, colour in ((prompt.positive, _POSITIVE), (prompt.negative, _NEGATIVE)):
            for x, y in clicks:
                draw.ellipse((x * scale - 4, y * scale - 4, x * scale + 4, y * scale + 4), colour)
    label = f"{view.view_id}  kept {view.coverage:.0%}"
    if view.restored is not None:
        label += f"  restored {view.restored:.0%}"
    if view.fallback:
        label += "  (projection: segmenter rejected)"
    draw.rectangle((0, 0, draw.textlength(label) + 6, 14), fill=_BACKGROUND)
    draw.text((3, 1), label, fill=_TEXT)
    return tile


def _eroded(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:] &= mask[:-1]
    out[:-1] &= mask[1:]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    return out


def mask_set_spot_check(
    job: Job,
    version: int,
    *,
    views: Sequence[str] = (),
    count: int = 4,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    reason: str = "",
) -> SampleResult:
    """One composited sheet of photos with their masks (outside dimmed, edge outlined, prompts
    drawn): one image off the budget. `views` picks them; else `spot_check_views`."""
    mask_set = MASK_SETS.load(job, version)
    by_id = {v.view_id: v for v in mask_set.views}
    chosen = tuple(views) or spot_check_views(mask_set, count)
    unknown = [v for v in chosen if v not in by_id]
    if unknown:
        raise MaskingError(f"views {unknown} are not in mask set {version}")
    columns = int(np.ceil(np.sqrt(len(chosen))))
    rows = int(np.ceil(len(chosen) / columns))
    side = max(64, (max_side - _TILE_GUTTER * (columns - 1)) // columns)
    tiles = [_overlay(job, mask_set, by_id[v], side) for v in chosen]
    cell_w = max(t.width for t in tiles)
    cell_h = max(t.height for t in tiles)
    width = columns * cell_w + _TILE_GUTTER * (columns - 1)
    height = rows * cell_h + _TILE_GUTTER * (rows - 1)
    sheet = Image.new("RGB", (width, height), _BACKGROUND)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, columns)
        sheet.paste(tile, (c * (cell_w + _TILE_GUTTER), r * (cell_h + _TILE_GUTTER)))
    sheet.thumbnail((max_side, max_side))
    return deliver_sample(
        job,
        sheet,
        "mask-set",
        chosen,
        quality,
        reason or f"spot check of mask set {version} ({mask_set.name})",
        {"mask_set": version},
    )


__all__ = [
    "MASK_EXTENSION",
    "MASK_SETS",
    "MaskParams",
    "MaskSet",
    "MaskingError",
    "PromptKind",
    "Target",
    "TargetChoice",
    "TargetRegion",
    "ViewMask",
    "box_outline",
    "create_mask_set",
    "load_mask_set",
    "mask_set_spot_check",
    "mask_view",
    "points_mask",
    "prompt_for",
    "read_mask",
    "read_photo",
    "spot_check_views",
    "target_regions",
    "visible",
]
