"""Reprojection: the mesh rendered from every solved camera and compared with its photo (spec 5.4).

**Scores**, with a Mask Set, per camera, at a reduced scale (`ReprojectionParams.max_side`). `M`
is the photo's mask (the mask set's target, downsampled by area), `S` the model's silhouette:

- `agreement`: silhouette IoU, `|M ∩ S| / |M ∪ S|`;
- `missing`: "present in photo, missing in model", `|M \\ S| / |M|` — the direct signal for lost
  legs or keys;
- `extra`: model outside the mask, `|S \\ M| / |S|`.

The model is drawn clipped to the mask set's target boxes (the same boxes the masks were made
from, grown by `clip_padding`), one render per target, united: so the floor and other objects in
the mesh do not count, and a neighbour in front of the target hides nothing of it. A projection
mask is the target box's silhouette, so its `missing` has a floor set by the box's empty corners;
compare it between experiments or cameras, not against zero.

Masks and boxes are in the solve the mask set's Object Frame was derived from, so the cameras
must come from that same SfM output.

Without masks there are no scores: the model is drawn over the photos (clipped to an Object
Frame when one is given) and the report says it is overlays only.

**Sample**: one composited sheet, debited from the image budget. By default 4 cameras spread
over viewing directions (farthest-first by angle about the target) plus the 2 with the highest
`missing`; without masks, 6 spread cameras. Missing regions are red, model outside the mask
amber, agreement cyan.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, Self

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator

from ..alicevision import Mesh, read_sfm_json
from ..capture.masking import (
    MASK_SETS,
    MaskSet,
    Target,
    TargetRegion,
    read_mask,
    target_regions,
)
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
from .object_frame import OBJECT_FRAMES, SfmIdentity

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

PickReason = Literal["spread", "worst"]

_GUTTER = 4
_LABEL_PAD = 3
_BACKGROUND = (24, 24, 24)
_TEXT = (235, 235, 235)
_MISSING = np.array((255, 40, 40))
_EXTRA = np.array((255, 180, 30))
_MODEL = np.array((60, 220, 255))
_HIGHLIGHT_ALPHA = 0.6
_MODEL_ALPHA = 0.35
_NO_PHOTO = (60, 60, 60)


class ReprojectionError(ValueError):
    """Reprojection cannot run on these inputs; the message says why."""


class ReprojectionParams(BaseModel):
    model_config = _MODEL_CONFIG

    # Long side of the scoring renders, pixels: a 4000x3000 photo is scored at 640x480.
    max_side: PositiveInt = 640
    # Target boxes are grown by this share of their size before clipping the model.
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
    def of(cls, mask_set: MaskSet) -> Self:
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
    # Shares of the image the model covers; set with or without masks.
    model_share: float
    score: SilhouetteScore | None = None
    # Why a camera with masks available has no score.
    unscored: str | None = None


class SamplePick(BaseModel):
    model_config = _MODEL_CONFIG

    view_id: str
    reason: PickReason


class Reprojection(BaseModel):
    """Per-camera reprojection of one mesh; with `scored` false it carries overlays only."""

    model_config = _MODEL_CONFIG

    experiment: int | None = None
    sfm: SfmIdentity
    mask_set: MaskSetRef | None
    # The clip boxes' labels ("object", "neighbour 1"); empty when the whole mesh is drawn.
    targets: tuple[str, ...]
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


def downsample_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A full-resolution mask at `size` (w, h): a pixel is in where at least half its area is."""
    if (mask.shape[1], mask.shape[0]) == size:
        return mask.astype(bool)
    image = Image.fromarray(mask.astype(np.uint8) * 255, "L")
    return np.asarray(image.resize(size, Image.Resampling.BOX)) >= 128


def silhouette_score(mask: np.ndarray, model: np.ndarray) -> SilhouetteScore | None:
    """Scores of a model silhouette against a same-size mask; None for an empty mask."""
    if mask.shape != model.shape:
        raise ValueError(f"mask {mask.shape} and model {model.shape} differ in size")
    mask, model = mask.astype(bool), model.astype(bool)
    in_mask = int(mask.sum())
    if not in_mask:
        return None
    both = int((mask & model).sum())
    in_model = int(model.sum())
    return SilhouetteScore(
        agreement=both / (in_mask + in_model - both),
        missing=(in_mask - both) / in_mask,
        extra=(in_model - both) / in_model if in_model else 0.0,
        mask_share=in_mask / mask.size,
        model_share=in_model / model.size,
    )


def clip_boxes(regions: Sequence[TargetRegion], padding: float) -> tuple[ClipBox, ...]:
    return tuple(
        ClipBox(
            centre=as_vec3(r.centre),
            axes=as_mat3(r.axes),
            half_extents=as_vec3(r.half_extents * (1 + padding)),
        )
        for r in regions
    )


def model_silhouette(
    renderer: SceneRenderer, camera: Camera, scale: float, clips: Sequence[ClipBox]
) -> np.ndarray:
    """The current mesh's silhouette, united over the clip boxes (all of it with none)."""
    if not clips:
        return renderer.render_mesh(camera, scale=scale).mask
    silhouette = None
    for clip in clips:
        drawn = renderer.render_mesh(camera, scale=scale, clip=clip).mask
        silhouette = drawn if silhouette is None else silhouette | drawn
    assert silhouette is not None
    return silhouette


def scoring_scale(camera: Camera, max_side: int) -> float:
    return min(1.0, max_side / max(camera.width, camera.height))


MaskReader = Callable[[Camera], np.ndarray | None]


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
        model = model_silhouette(renderer, camera, scale, clips)
        common = {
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
        if mask.shape != (camera.height, camera.width):
            raise ReprojectionError(
                f"view {camera.name}: mask is {mask.shape[1]}x{mask.shape[0]} but the camera "
                f"is {camera.width}x{camera.height}"
            )
        score = silhouette_score(downsample_mask(mask, (model.shape[1], model.shape[0])), model)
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


def choose_sample(
    report: Reprojection, cameras: Sequence[Camera], centre: np.ndarray
) -> tuple[SamplePick, ...]:
    """The spread cameras, then the worst scorers not already among them."""
    params = report.params
    spread_count = params.spread if report.scored else params.spread + params.worst
    spread = spread_cameras(cameras, centre, spread_count)
    picks = [SamplePick(view_id=v, reason="spread") for v in spread]
    if report.scored:
        taken = {p.view_id for p in picks}
        ranked = report.worst(len(report.cameras))
        picks += [SamplePick(view_id=v, reason="worst") for v in ranked if v not in taken][
            : params.worst
        ]
    return tuple(picks)


def _tile(
    camera: Camera,
    model: np.ndarray,
    mask: np.ndarray | None,
    label: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> Image.Image:
    h, w = model.shape
    photo = _photo(camera, (w, h))
    pixels = np.asarray(photo, dtype=np.float64).copy()
    if mask is None:
        pixels[model] = (1 - _MODEL_ALPHA) * pixels[model] + _MODEL_ALPHA * _MODEL
        outline = model & ~_eroded(model)
        pixels[outline] = _MODEL
    else:
        agree, missing, extra = mask & model, mask & ~model, model & ~mask
        pixels[agree] = (1 - _MODEL_ALPHA) * pixels[agree] + _MODEL_ALPHA * _MODEL
        pixels[extra] = (1 - _HIGHLIGHT_ALPHA) * pixels[extra] + _HIGHLIGHT_ALPHA * _EXTRA
        pixels[missing] = (1 - _HIGHLIGHT_ALPHA) * pixels[missing] + _HIGHLIGHT_ALPHA * _MISSING
    tile = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, draw.textlength(label, font=font) + 6, 14), fill=_BACKGROUND)
    draw.text((3, 1), label, fill=_TEXT, font=font)
    return tile


def _photo(camera: Camera, size: tuple[int, int]) -> Image.Image:
    """The stored pixels at `size` (no EXIF orientation: the solve's grid), or a grey stand-in."""
    path = Path(camera.image_path) if camera.image_path else None
    if path is None or not path.is_file():
        return Image.new("RGB", size, _NO_PHOTO)
    with Image.open(path) as img:
        if img.size != (camera.width, camera.height):
            raise ReprojectionError(
                f"view {camera.name}: {path} is {img.size[0]}x{img.size[1]} but the solve has "
                f"{camera.width}x{camera.height}"
            )
        # JPEG decodes at a reduced scale here, so a 12 MP photo is never held at full size.
        img.draft("RGB", size)
        return img.convert("RGB").resize(size, Image.Resampling.BILINEAR)


def _eroded(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:] &= mask[:-1]
    out[:-1] &= mask[1:]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    return out


def _label(score: CameraScore, pick: SamplePick) -> str:
    text = f"{score.view_id} ({pick.reason})"
    if score.score is not None:
        text += f"  missing {score.score.missing:.0%}  IoU {score.score.agreement:.2f}"
    elif score.unscored:
        text += "  unscored"
    return text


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
    legend = _legend(report)
    line = 14
    picked = [by_id[p.view_id] for p in report.picks]
    # Cells take the picks' typical aspect; a photo of the other orientation fits inside one.
    aspect = float(np.median([c.width / c.height for c in picked]))
    cell_w = (max_side - _GUTTER * (columns + 1)) / columns
    cell_w = min(cell_w, (max_side - line - _GUTTER * (rows + 2)) / rows * aspect)
    cell_w, cell_h = int(cell_w), int(cell_w / aspect)
    if min(cell_w, cell_h) < 32:
        raise ValueError(f"max_side {max_side}px is too small for {len(report.picks)} tiles")
    tiles = []
    for pick, camera in zip(report.picks, picked, strict=True):
        scale = min(1.0, cell_w / camera.width, cell_h / camera.height)
        model = model_silhouette(renderer, camera, scale, clips)
        mask = None
        if masks is not None and scores[pick.view_id].score is not None:
            full = masks(camera)
            assert full is not None
            mask = downsample_mask(full, (model.shape[1], model.shape[0]))
        tiles.append(_tile(camera, model, mask, _label(scores[pick.view_id], pick), font))
    width = _GUTTER + columns * (cell_w + _GUTTER)
    height = line + 2 * _GUTTER + rows * (cell_h + _GUTTER)
    sheet = Image.new("RGB", (width, height), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((_GUTTER, _GUTTER), legend, fill=_TEXT, font=font)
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
        "picks": [p.model_dump(mode="json") for p in report.picks],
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
    regions: tuple[TargetRegion, ...] = ()
    if frame_version is not None:
        frame = OBJECT_FRAMES.load(job, frame_version)
        if frame.sfm != identity:
            raise ReprojectionError(
                f"object frame {frame_version} is from another SfM output than {sfm_json}"
            )
        regions, _ = target_regions(frame, sfm.landmarks, targets)
    clips = clip_boxes(regions, params.clip_padding)

    masks = None if record is None else _mask_reader(job, record)
    renderer.set_mesh(mesh)
    scores = score_cameras(renderer, cameras, clips, masks, params)
    if record is None:
        note = "no mask set: overlays only, no silhouette or missing scores"
    else:
        unscored = sum(1 for s in scores if s.score is None)
        note = f"scored against mask set '{record.name}' ({record.method} masks)"
        if unscored:
            note += f"; {unscored} camera(s) unscored"
    report = Reprojection(
        experiment=experiment,
        sfm=identity,
        mask_set=None if record is None else MaskSetRef.of(record),
        targets=tuple(r.label for r in regions),
        scored=record is not None,
        note=note,
        params=params,
        cameras=scores,
    )
    centre = (
        np.mean([r.centre for r in regions], axis=0)
        if regions
        else (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0)) / 2
    )
    report = report.model_copy(update={"picks": choose_sample(report, cameras, centre)})
    if not sample:
        return report
    result = reprojection_sheet(
        job,
        renderer,
        report,
        cameras,
        clips,
        masks,
        max_side=max_side,
        quality=quality,
        reason=reason,
    )
    return report.model_copy(update={"sample": result})


def _mask_reader(job: Job, mask_set: MaskSet) -> MaskReader:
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
    "choose_sample",
    "clip_boxes",
    "downsample_mask",
    "model_silhouette",
    "reproject",
    "reprojection_sheet",
    "score_cameras",
    "scoring_scale",
    "silhouette_score",
    "spread_cameras",
]
