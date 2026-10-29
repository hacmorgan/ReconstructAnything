"""Reprojection: the mesh rendered from every solved camera and compared with its photo (spec 5.4).

**Scores**, with a Mask Set, per camera, on a reduced grid (`ReprojectionParams.max_side`). Both
sides are kept as area coverage, each grid pixel holding the share of it covered: `m` from the
full-resolution mask (the mask set's target) by box filtering, `s` from the model's silhouette
rendered `supersample` times finer and box-filtered the same way. Thresholding either side would
drop thin parts (a leg a few photo pixels wide) from one and not the other; coverage keeps their
true area on both, so the scores approximate a full-resolution comparison:

- `agreement`: silhouette IoU, `Σ min(m, s) / Σ max(m, s)`;
- `missing`: "present in photo, missing in model", `Σ max(m - s, 0) / Σ m` — the direct signal
  for lost legs or keys;
- `extra`: model outside the mask, `Σ max(s - m, 0) / Σ s`.

On binary masks these are the usual `|M ∩ S| / |M ∪ S|`, `|M \\ S| / |M|` and `|S \\ M| / |S|`.

**What counts as model**: the mesh clipped to each target's box (the boxes the masks were made
from), one render per target, united; a neighbour in front of the target hides nothing of it.
Each box is grown by `clip_padding` on its sides and top, but its bottom is raised to the top of
the floor band, so the floor every Meshroom mesh carries never fills in for a missing leg. Where
the grown box reaches into another object's bounds and the two are apart along a frame axis, it is
cut back at that object's near face; where they truly overlap (an object under another's
overhang), the other's geometry there counts as model, and the report notes it (`clip_notes`).

A projection mask is the target box's silhouette, so its `missing` has a floor set by the box's
empty corners: compare it between experiments or cameras, not against zero.

Masks and boxes are in the solve the mask set's Object Frame was derived from, so the cameras
must come from that same SfM output. A mask or photo of the wrong size marks only that camera.

Without masks there are no scores: the model is drawn over the photos (clipped to an Object
Frame when one is given) and the report says it is overlays only.

**Sample**: one composited sheet, debited from the image budget. By default 4 cameras spread
over viewing directions (farthest-first by angle about the target, or about the cameras' axis
convergence without a frame) plus the 2 with the highest `missing`; with no scores, 6 spread
cameras. Missing regions are red, model outside the mask amber, agreement cyan.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator

from ..alicevision import Mesh, read_sfm_json
from ..capture.sampling import (
    DEFAULT_MAX_SIDE,
    DEFAULT_QUALITY,
    MAX_QUALITY,
    SampleResult,
    deliver_sample,
)
from ..job import Job
from ..render.cameras import Camera, as_mat3, as_vec3, cameras_from_sfm
from ..render.renderer import ClipBox, SceneRenderer
from .object_frame import (
    OBJECT_FRAMES,
    CameraRays,
    FrameGeometry,
    ObjectFrameError,
    SfmIdentity,
    Target,
    converge,
)

if TYPE_CHECKING:
    # Imported where used: masking imports the object frame, whose package imports this.
    from ..capture.masking import MaskSet

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

PickReason = Literal["spread", "worst"]

_GUTTER = 4
_BACKGROUND = (24, 24, 24)
_TEXT = (235, 235, 235)
_MISSING = np.array((255, 40, 40))
_EXTRA = np.array((255, 180, 30))
_MODEL = np.array((60, 220, 255))
_HIGHLIGHT_ALPHA = 0.6
_MODEL_ALPHA = 0.35
# A sheet pixel is highlighted where this share of it differs (or, for the model, is covered).
_SHOWN = 0.25
_NO_PHOTO = (60, 60, 60)


class ReprojectionError(ValueError):
    """Reprojection cannot run on these inputs; the message says why."""


class ReprojectionParams(BaseModel):
    model_config = _MODEL_CONFIG

    # Long side of the scoring grid, pixels: a 4000x3000 photo is scored at 640x480.
    max_side: PositiveInt = 640
    # The model is rendered this many times finer than the scoring grid, for its coverage.
    supersample: PositiveInt = 3
    # Target boxes are grown by this share of their size on their sides and top.
    clip_padding: float = Field(default=0.05, ge=0)
    spread: NonNegativeInt = 4
    worst: NonNegativeInt = 2


class MaskSetRef(BaseModel):
    """Which masks scored the cameras, and against which targets."""

    model_config = _MODEL_CONFIG

    version: PositiveInt
    name: str
    digest: str
    method: str
    frame_version: PositiveInt
    targets: tuple[Target, ...]

    @classmethod
    def of(cls, mask_set: "MaskSet") -> Self:
        return cls(
            version=mask_set.version,
            name=mask_set.name,
            digest=mask_set.digest,
            method=mask_set.method,
            frame_version=mask_set.frame_version,
            targets=mask_set.targets,
        )


class SilhouetteScore(BaseModel):
    model_config = _MODEL_CONFIG

    agreement: float
    missing: float
    extra: float
    # Shares of the image covered by the mask and by the model.
    mask_share: float
    model_share: float


class CameraScore(BaseModel):
    model_config = _MODEL_CONFIG

    view_id: str
    image: str | None
    # Share of the image the model covers; set with or without masks.
    model_share: float
    score: SilhouetteScore | None = None
    # Why a camera with masks available has no score.
    unscored: str | None = None


class SamplePick(BaseModel):
    model_config = _MODEL_CONFIG

    view_id: str
    reason: PickReason


class TargetClips(BaseModel):
    """The boxes the model is clipped to, their targets' labels, and what they could not keep
    out."""

    model_config = _MODEL_CONFIG

    boxes: tuple[ClipBox, ...]
    labels: tuple[str, ...]
    notes: tuple[str, ...] = ()


class Reprojection(BaseModel):
    """Per-camera reprojection of one mesh; with `scored` false it carries overlays only."""

    model_config = _MODEL_CONFIG

    experiment: int | None = None
    sfm: SfmIdentity
    mask_set: MaskSetRef | None
    # The clip boxes' labels ("object", "neighbour 1"); empty when the whole mesh is drawn.
    targets: tuple[str, ...]
    # Other objects' geometry the clip boxes could not keep out.
    clip_notes: tuple[str, ...] = ()
    scored: bool
    note: str
    params: ReprojectionParams
    cameras: tuple[CameraScore, ...]
    picks: tuple[SamplePick, ...] = ()
    sample: SampleResult | None = None

    @model_validator(mode="after")
    def _scores_need_masks(self) -> Self:
        if self.scored != (self.mask_set is not None):
            raise ValueError("a reprojection is scored exactly when it has a mask set")
        if not self.scored and any(c.score is not None for c in self.cameras):
            raise ValueError("an overlays-only reprojection carries no scores")
        return self

    @property
    def scores(self) -> dict[str, SilhouetteScore]:
        return {c.view_id: c.score for c in self.cameras if c.score is not None}

    def worst(self, count: int) -> tuple[str, ...]:
        """The `count` scored cameras with the highest `missing`, worst first."""
        scored = [(c.view_id, c.score) for c in self.cameras if c.score is not None]
        scored.sort(key=lambda vs: (-vs[1].missing, vs[1].agreement, _view_order(vs[0])))
        return tuple(view_id for view_id, _ in scored[:count])


# --- scoring --------------------------------------------------------------------------------


def coverage(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """The share of each pixel of a `size` (w, h) grid that a finer binary mask covers."""
    values = np.asarray(mask, dtype=np.float32)
    if (values.shape[1], values.shape[0]) == size:
        return values
    return np.asarray(Image.fromarray(values, "F").resize(size, Image.Resampling.BOX))


def silhouette_score(mask: np.ndarray, model: np.ndarray) -> SilhouetteScore | None:
    """Scores of a model's coverage against a mask's, both in [0, 1] on one grid; None for an
    empty mask. Binary inputs give the set definitions."""
    if mask.shape != model.shape:
        raise ValueError(f"mask {mask.shape} and model {model.shape} differ in size")
    m = np.clip(np.asarray(mask, dtype=np.float64), 0, 1)
    s = np.clip(np.asarray(model, dtype=np.float64), 0, 1)
    in_mask = float(m.sum())
    if in_mask <= 0:
        return None
    in_model = float(s.sum())
    both = float(np.minimum(m, s).sum())
    return SilhouetteScore(
        agreement=both / (in_mask + in_model - both),
        missing=(in_mask - both) / in_mask,
        extra=(in_model - both) / in_model if in_model else 0.0,
        mask_share=in_mask / m.size,
        model_share=in_model / s.size,
    )


def target_clips(
    frame: FrameGeometry, points: np.ndarray, targets: Sequence[Target], padding: float
) -> TargetClips:
    """Clip boxes for the targets: their mask boxes, grown on the sides and top, cut at the floor
    band's top, and cut back from other objects they are apart from (module docstring)."""
    from ..capture.masking import target_regions

    regions, _ = target_regions(frame, points, targets)
    axes = np.array(frame.axes)
    floor_top = float(np.array(frame.floor.point) @ axes[2]) + frame.floor.band
    bounds = {"object": (np.array(frame.object.low), np.array(frame.object.high))}
    labels = {"object": "object"}
    for n in frame.neighbours:
        bounds[n.id] = (np.array(n.low), np.array(n.high))
        labels[n.id] = f"neighbour {n.id}"
    others = [key for key in bounds if key not in targets]
    boxes, notes = [], []
    for target, region in zip(targets, regions, strict=True):
        centre = region.centre @ axes.T
        half = region.half_extents
        low, high = centre - half * (1 + padding), centre + half * (1 + padding)
        low[2] = max(centre[2] - half[2], floor_top)
        own_low, own_high = bounds[target]
        for other in others:
            o_low, o_high = bounds[other]
            if np.any(o_low >= high) or np.any(o_high <= low):
                continue
            # Separated along an axis: cut at the other's near face (never into the target).
            gaps = [(o_low[a] - own_high[a], a, 1) for a in range(3)]
            gaps += [(own_low[a] - o_high[a], a, -1) for a in range(3)]
            gap, a, side = max(gaps)
            if gap <= 0:
                notes.append(
                    f"{labels[other]} overlaps the {region.label}'s box: its geometry there "
                    "counts as model"
                )
            elif side > 0:
                high[a] = min(high[a], o_low[a])
            else:
                low[a] = max(low[a], o_high[a])
        if np.any(high <= low):
            raise ReprojectionError(f"the {region.label}'s box lies wholly below the floor band")
        boxes.append(
            ClipBox(
                centre=as_vec3(((low + high) / 2) @ axes),
                axes=as_mat3(axes),
                half_extents=as_vec3((high - low) / 2),
            )
        )
    return TargetClips(
        boxes=tuple(boxes), labels=tuple(r.label for r in regions), notes=tuple(notes)
    )


def model_coverage(
    renderer: SceneRenderer,
    camera: Camera,
    scale: float,
    clips: Sequence[ClipBox],
    supersample: int = 1,
) -> np.ndarray:
    """The current mesh's coverage of each pixel at `scale`, united over the clip boxes (all of
    it with none), from a render `supersample` times finer."""
    fine = scale * supersample
    if not clips:
        silhouette = renderer.render_mesh(camera, scale=fine).mask
    else:
        silhouette = None
        for clip in clips:
            drawn = renderer.render_mesh(camera, scale=fine, clip=clip).mask
            silhouette = drawn if silhouette is None else silhouette | drawn
        assert silhouette is not None
    return coverage(silhouette, camera.scaled_size(scale))


def scoring_scale(camera: Camera, max_side: int) -> float:
    return min(1.0, max_side / max(camera.width, camera.height))


MaskReader = Callable[[Camera], np.ndarray | None]


def _mask_problem(camera: Camera, mask: np.ndarray) -> str | None:
    if mask.shape == (camera.height, camera.width):
        return None
    return (
        f"its mask is {mask.shape[1]}x{mask.shape[0]} but the camera is "
        f"{camera.width}x{camera.height}"
    )


def score_cameras(
    renderer: SceneRenderer,
    cameras: Sequence[Camera],
    clips: Sequence[ClipBox],
    masks: MaskReader | None,
    params: ReprojectionParams,
) -> tuple[CameraScore, ...]:
    """Every camera's model coverage and, with `masks`, its scores. The mesh must be set.

    `masks` returns a camera's full-resolution mask, or None when it has none.
    """
    results = []
    for camera in cameras:
        scale = scoring_scale(camera, params.max_side)
        model = model_coverage(renderer, camera, scale, clips, params.supersample)
        common: dict[str, Any] = {
            "view_id": camera.name,
            "image": camera.image_path,
            "model_share": float(model.mean()),
        }
        if masks is None:
            results.append(CameraScore(**common))
            continue
        mask = masks(camera)
        if mask is None:
            results.append(CameraScore(**common, unscored="the mask set has no mask for it"))
            continue
        problem = _mask_problem(camera, mask)
        if problem is not None:
            results.append(CameraScore(**common, unscored=problem))
            continue
        score = silhouette_score(coverage(mask, (model.shape[1], model.shape[0])), model)
        if score is None:
            results.append(CameraScore(**common, unscored="its mask is empty"))
        else:
            results.append(CameraScore(**common, score=score))
    return tuple(results)


# --- the sample -----------------------------------------------------------------------------


def spread_cameras(cameras: Sequence[Camera], centre: np.ndarray, count: int) -> tuple[str, ...]:
    """`count` cameras spread over viewing directions about `centre`: farthest-first by angle,
    starting from the lowest view id, so the choice does not depend on the cameras' order."""
    if count <= 0 or not cameras:
        return ()
    ordered = sorted(cameras, key=lambda c: _view_order(c.name))
    directions = np.array([c.centre_vector - centre for c in ordered])
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    chosen = [0]
    nearest = directions @ directions[0]
    while len(chosen) < min(count, len(ordered)):
        nearest[chosen] = np.inf
        # Largest angle to the nearest chosen one: smallest maximum cosine.
        k = int(np.argmin(nearest))
        chosen.append(k)
        nearest = np.maximum(nearest, directions @ directions[k])
    return tuple(ordered[k].name for k in chosen)


def view_centre(cameras: Sequence[Camera], mesh: Mesh) -> np.ndarray:
    """Where the cameras look: their optical axes' convergence (as the Object Frame takes its
    centre), or, when they converge on nothing, the mesh's bounding-box centre."""
    try:
        return np.array(converge(CameraRays.from_cameras(cameras)).centre)
    except ObjectFrameError:
        return (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0)) / 2


def choose_sample(
    report: Reprojection, cameras: Sequence[Camera], centre: np.ndarray
) -> tuple[SamplePick, ...]:
    """The spread cameras, then the worst scorers not already among them; with no scores at
    all, spread cameras in the worst ones' places too."""
    params = report.params
    ranked = report.worst(len(report.cameras))
    spread_count = params.spread if ranked else params.spread + params.worst
    picks = [
        SamplePick(view_id=v, reason="spread")
        for v in spread_cameras(cameras, centre, spread_count)
    ]
    taken = {p.view_id for p in picks}
    worst = [v for v in ranked if v not in taken][: params.worst]
    return tuple(picks + [SamplePick(view_id=v, reason="worst") for v in worst])


def _tile(
    photo: Image.Image,
    model: np.ndarray,
    mask: np.ndarray | None,
    label: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> Image.Image:
    pixels = np.asarray(photo, dtype=np.float64).copy()
    if mask is None:
        shown = model >= _SHOWN
        pixels[shown] = (1 - _MODEL_ALPHA) * pixels[shown] + _MODEL_ALPHA * _MODEL
        pixels[shown & ~_eroded(shown)] = _MODEL
    else:
        agree = np.minimum(mask, model) >= _SHOWN
        extra = model - mask >= _SHOWN
        missing = mask - model >= _SHOWN
        pixels[agree] = (1 - _MODEL_ALPHA) * pixels[agree] + _MODEL_ALPHA * _MODEL
        pixels[extra] = (1 - _HIGHLIGHT_ALPHA) * pixels[extra] + _HIGHLIGHT_ALPHA * _EXTRA
        pixels[missing] = (1 - _HIGHLIGHT_ALPHA) * pixels[missing] + _HIGHLIGHT_ALPHA * _MISSING
    tile = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, draw.textlength(label, font=font) + 6, 14), fill=_BACKGROUND)
    draw.text((3, 1), label, fill=_TEXT, font=font)
    return tile


def _photo(camera: Camera, size: tuple[int, int]) -> tuple[Image.Image, str | None]:
    """The stored pixels at `size` (no EXIF orientation: the solve's grid), or a grey stand-in
    and why."""
    path = Path(camera.image_path) if camera.image_path else None
    if path is None or not path.is_file():
        return Image.new("RGB", size, _NO_PHOTO), "photo missing"
    with Image.open(path) as img:
        if img.size != (camera.width, camera.height):
            problem = (
                f"photo is {img.size[0]}x{img.size[1]}, solve has {camera.width}x{camera.height}"
            )
            return Image.new("RGB", size, _NO_PHOTO), problem
        # JPEG decodes at a reduced scale here, so a 12 MP photo is never held at full size.
        img.draft("RGB", size)
        return img.convert("RGB").resize(size, Image.Resampling.BILINEAR), None


def _eroded(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:] &= mask[:-1]
    out[:-1] &= mask[1:]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    return out


def _label(score: CameraScore, pick: SamplePick, photo_problem: str | None) -> str:
    text = f"{score.view_id} ({pick.reason})"
    if score.score is not None:
        text += f"  missing {score.score.missing:.0%}  IoU {score.score.agreement:.2f}"
    elif score.unscored:
        text += "  unscored"
    if photo_problem:
        text += f"  [{photo_problem}]"
    return text


def _pick_details(pick: SamplePick, score: CameraScore) -> dict[str, Any]:
    return {
        "view_id": pick.view_id,
        "reason": pick.reason,
        "missing": None if score.score is None else score.score.missing,
        "agreement": None if score.score is None else score.score.agreement,
        "unscored": score.unscored,
    }


def reprojection_sheet(
    job: Job,
    renderer: SceneRenderer,
    report: Reprojection,
    cameras: Sequence[Camera],
    clips: Sequence[ClipBox],
    masks: MaskReader | None,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    reason: str = "",
) -> SampleResult:
    """One composited sheet of the picked cameras' photos with the model over them; one image
    off the budget. The mesh must be set."""
    if not report.picks:
        raise ReprojectionError("no cameras were picked for the sample")
    if not 1 <= quality <= MAX_QUALITY:
        raise ValueError(f"JPEG quality must be 1-{MAX_QUALITY}, got {quality}")
    by_id = {c.name: c for c in cameras}
    scores = {c.view_id: c for c in report.cameras}
    font = ImageFont.load_default()
    columns = min(3, len(report.picks))
    rows = -(-len(report.picks) // columns)
    line = 14
    picked = [by_id[p.view_id] for p in report.picks]
    # Cells take the picks' typical aspect; a photo of the other orientation fits inside one.
    aspect = float(np.median([c.width / c.height for c in picked]))
    cell_w = (max_side - _GUTTER * (columns + 1)) / columns
    cell_w = min(cell_w, (max_side - line - _GUTTER * (rows + 2)) / rows * aspect)
    cell_w, cell_h = int(cell_w), int(cell_w / aspect)
    if min(cell_w, cell_h) < 32:
        raise ValueError(f"max_side {max_side}px is too small for {len(report.picks)} tiles")
    tiles, photo_problems = [], {}
    for pick, camera in zip(report.picks, picked, strict=True):
        scale = min(1.0, cell_w / camera.width, cell_h / camera.height)
        model = model_coverage(renderer, camera, scale, clips, report.params.supersample)
        mask = None
        if masks is not None and scores[pick.view_id].score is not None:
            full = masks(camera)
            assert full is not None
            mask = coverage(full, (model.shape[1], model.shape[0]))
        photo, problem = _photo(camera, (model.shape[1], model.shape[0]))
        if problem is not None:
            photo_problems[pick.view_id] = problem
        label = _label(scores[pick.view_id], pick, problem)
        tiles.append(_tile(photo, model, mask, label, font))
    width = _GUTTER + columns * (cell_w + _GUTTER)
    height = line + 2 * _GUTTER + rows * (cell_h + _GUTTER)
    sheet = Image.new("RGB", (width, height), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((_GUTTER, _GUTTER), _legend(report), fill=_TEXT, font=font)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, columns)
        x = _GUTTER + c * (cell_w + _GUTTER) + (cell_w - tile.width) // 2
        y = line + 2 * _GUTTER + r * (cell_h + _GUTTER) + (cell_h - tile.height) // 2
        sheet.paste(tile, (x, y))
    details = {
        "experiment": report.experiment,
        "scored": report.scored,
        "note": report.note,
        "mask_set": None if report.mask_set is None else report.mask_set.model_dump(mode="json"),
        "targets": list(report.targets),
        "clip_notes": list(report.clip_notes),
        "picks": [_pick_details(p, scores[p.view_id]) for p in report.picks],
        "photo_problems": photo_problems,
    }
    return deliver_sample(
        job,
        sheet,
        "reprojection",
        tuple(p.view_id for p in report.picks),
        quality,
        reason or f"reprojection sample ({'scored' if report.scored else 'overlays only'})",
        details,
    )


def _legend(report: Reprojection) -> str:
    if report.mask_set is None:
        return "overlays only, no mask set (no scores): model in cyan"
    ref = report.mask_set
    return (
        f"mask set '{ref.name}' v{ref.version} ({ref.digest[:12]}), "
        f"target {', '.join(report.targets)}: red = in photo, missing in model; "
        "amber = model outside mask; cyan = agreement"
    )


# --- the Job --------------------------------------------------------------------------------


def reproject(
    job: Job,
    renderer: SceneRenderer,
    mesh: Mesh,
    sfm_json: Path,
    *,
    mask_set: int | None = None,
    frame_version: int | None = None,
    experiment: int | None = None,
    params: ReprojectionParams | None = None,
    sample: bool = True,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    reason: str = "",
) -> Reprojection:
    """Reproject `mesh` (in the SfM frame) into every solved camera of `sfm_json`.

    With `mask_set` (a version) the cameras are scored against its masks and target; without
    it, the model is only drawn, clipped to Object Frame `frame_version` when given. With
    `sample`, one composited sheet is delivered and debits the image budget by one.
    """
    params = params or ReprojectionParams()
    job.check_current()
    identity = SfmIdentity.of_file(sfm_json)
    sfm = read_sfm_json(sfm_json)
    cameras = cameras_from_sfm(sfm)
    if not cameras:
        raise ReprojectionError(f"{sfm_json} has no solved views")

    record: MaskSet | None = None
    if mask_set is not None:
        from ..capture.masking import MASK_SETS

        record = MASK_SETS.load(job, mask_set)
        if frame_version is not None and frame_version != record.frame_version:
            raise ReprojectionError(
                f"mask set {mask_set} was made from object frame {record.frame_version}, "
                f"not {frame_version}"
            )
        frame_version = record.frame_version
        if record.sfm != identity:
            raise ReprojectionError(
                f"mask set {mask_set} ('{record.name}') is from another SfM output than "
                f"{sfm_json}; its target boxes are in that solve's frame"
            )
    targets: tuple[Target, ...] = record.targets if record is not None else ("object",)
    clips = TargetClips(boxes=(), labels=())
    if frame_version is not None:
        frame = OBJECT_FRAMES.load(job, frame_version)
        if frame.sfm != identity:
            raise ReprojectionError(
                f"object frame {frame_version} is from another SfM output than {sfm_json}"
            )
        clips = target_clips(frame, sfm.landmarks, targets, params.clip_padding)

    masks = None if record is None else _mask_reader(job, record)
    renderer.set_mesh(mesh)
    scores = score_cameras(renderer, cameras, clips.boxes, masks, params)
    if record is None:
        note = "no mask set: overlays only, no silhouette or missing scores"
    else:
        unscored = sum(1 for s in scores if s.score is None)
        note = f"scored against mask set '{record.name}' ({record.method} masks)"
        if unscored:
            note += f"; {unscored} camera(s) unscored"
    if clips.notes:
        note += "; " + "; ".join(clips.notes)
    report = Reprojection(
        experiment=experiment,
        sfm=identity,
        mask_set=None if record is None else MaskSetRef.of(record),
        targets=clips.labels,
        clip_notes=clips.notes,
        scored=record is not None,
        note=note,
        params=params,
        cameras=scores,
    )
    if clips.boxes:
        centre = np.mean([b.centre for b in clips.boxes], axis=0)
    else:
        centre = view_centre(cameras, mesh)
    report = report.model_copy(update={"picks": choose_sample(report, cameras, centre)})
    if not sample:
        return report
    result = reprojection_sheet(
        job,
        renderer,
        report,
        cameras,
        clips.boxes,
        masks,
        max_side=max_side,
        quality=quality,
        reason=reason,
    )
    return report.model_copy(update={"sample": result})


def _mask_reader(job: Job, mask_set: "MaskSet") -> MaskReader:
    from ..capture.masking import read_mask

    known = {v.view_id for v in mask_set.views}

    def read(camera: Camera) -> np.ndarray | None:
        return read_mask(job, mask_set, camera.name) if camera.name in known else None

    return read


def _view_order(name: str) -> tuple[int, int | str]:
    # AliceVision view ids are decimal numbers; compare them as numbers.
    return (0, int(name)) if name.isdecimal() else (1, name)


__all__ = [
    "CameraScore",
    "MaskSetRef",
    "Reprojection",
    "ReprojectionError",
    "ReprojectionParams",
    "SamplePick",
    "SilhouetteScore",
    "TargetClips",
    "choose_sample",
    "coverage",
    "model_coverage",
    "reproject",
    "reprojection_sheet",
    "score_cameras",
    "scoring_scale",
    "silhouette_score",
    "spread_cameras",
    "target_clips",
    "view_centre",
]
