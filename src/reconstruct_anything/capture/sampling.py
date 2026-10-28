"""Budgeted images for the agent: contact sheets and single photos at capped resolution.

Every returned image costs the agent tokens, so each call writes one JPEG under
`<evidence_dir>/samples` and debits the Job's advisory image budget by one. The budget never
blocks: an exhausted budget is reported in the result, not enforced.

Pixels come from the working copy when one exists, otherwise from the source; both are only
ever opened for reading. EXIF orientation is applied for display only.
"""

import io
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, ConfigDict

from .._files import publish_new
from ..job import Job
from .curation import (
    WorkingCopy,
    WorkingCopyChangedError,
    load_working_copies,
    working_copy_changed,
    working_copy_path,
)
from .image_set import ImageFacts, ImageSet, to_grey

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

DEFAULT_MAX_SIDE = 1568
DEFAULT_QUALITY = 80
MAX_QUALITY = 95  # above this Pillow's JPEG files grow with no visible gain
MIN_TILE = 48
_LABEL_PAD = 3
_GUTTER = 4
_QUARTER_TURNS = frozenset({5, 6, 7, 8})
_BACKGROUND = (24, 24, 24)
_TEXT = (235, 235, 235)
_CAPTION = (255, 200, 80)

Box = tuple[int, int]


class SampleResult(BaseModel):
    model_config = _MODEL_CONFIG

    path: Path
    width: int
    height: int
    images: tuple[str, ...]
    images_used: int
    image_budget: int | None
    images_remaining: int | None
    # The advisory image budget is spent; the image was returned anyway.
    over_budget: bool


def contact_sheet(
    job: Job,
    image_set: ImageSet,
    image_ids: Sequence[str],
    *,
    captions: Mapping[str, str] | None = None,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    reason: str = "",
) -> SampleResult:
    """One grid image of the given photos, each tile labelled with its id and caption."""
    _check_quality(quality)
    facts = {f.id: f for f in image_set.images}
    ids = _checked_ids(facts, image_ids)
    job.check_current()
    captions = captions or {}
    font = ImageFont.load_default()
    line_height = _line_height(font)
    label_height = line_height * (2 if any(captions.get(i) for i in ids) else 1) + _LABEL_PAD
    aspect = statistics.median(_display_aspect(facts[i]) for i in ids)
    columns, tile_w, tile_h = _grid(len(ids), aspect, max_side, label_height)
    if min(tile_w, tile_h) < MIN_TILE:
        raise ValueError(
            f"too many images ({len(ids)}) for a {max_side}px contact sheet; "
            f"tiles would be {tile_w}x{tile_h}px, the minimum side is {MIN_TILE}px"
        )

    copies = load_working_copies(job).copies
    rows = math.ceil(len(ids) / columns)
    cell_w, cell_h = tile_w + _GUTTER, tile_h + label_height + _GUTTER
    sheet = Image.new("RGB", (columns * cell_w + _GUTTER, rows * cell_h + _GUTTER), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    for n, image_id in enumerate(ids):
        x = _GUTTER + (n % columns) * cell_w
        y = _GUTTER + (n // columns) * cell_h
        source = _pixel_source(job, image_set, image_id, copies)
        thumb = _display_image(source, (tile_w, tile_h))
        sheet.paste(thumb, (x + (tile_w - thumb.width) // 2, y + (tile_h - thumb.height) // 2))
        lines = [(image_id, _TEXT), (captions.get(image_id, ""), _CAPTION)]
        for k, (text, colour) in enumerate(lines):
            if text:
                text = _fit(draw, font, text, tile_w - _LABEL_PAD)
                draw.text((x, y + tile_h + _LABEL_PAD + k * line_height), text, colour, font)
    return deliver_sample(
        job, sheet, "contact-sheet", ids, quality, reason, {"image_ids": list(ids)}
    )


def sample_image(
    job: Job,
    image_set: ImageSet,
    image_id: str,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    reason: str = "",
) -> SampleResult:
    """One photo, downscaled so its long side is at most `max_side`; never upscaled."""
    _check_quality(quality)
    ids = _checked_ids({f.id: f for f in image_set.images}, [image_id])
    job.check_current()
    source = _pixel_source(job, image_set, image_id, load_working_copies(job).copies)
    image = _display_image(source, (max_side, max_side))
    return deliver_sample(job, image, "image", ids, quality, reason, {"image_ids": list(ids)})


def _check_quality(quality: int) -> None:
    if not 1 <= quality <= MAX_QUALITY:
        raise ValueError(f"JPEG quality must be 1-{MAX_QUALITY}, got {quality}")


def _checked_ids(facts: Mapping[str, ImageFacts], image_ids: Sequence[str]) -> tuple[str, ...]:
    if isinstance(image_ids, str):
        raise TypeError("image_ids must be a sequence of ids, not a single string")
    ids = tuple(image_ids)
    if not ids:
        raise ValueError("a sample needs at least one image")
    if len(set(ids)) != len(ids):
        raise ValueError("an image appears twice in the sample")
    unknown = sorted(set(ids) - facts.keys())
    if unknown:
        raise ValueError(f"images not in the image set: {unknown}")
    return ids


def _display_aspect(facts: ImageFacts) -> float:
    width, height = facts.width, facts.height
    if facts.orientation in _QUARTER_TURNS:
        width, height = height, width
    return width / height


def _grid(count: int, aspect: float, max_side: int, label_height: int) -> tuple[int, int, int]:
    """(columns, tile width, tile height) giving the largest tiles of this aspect that fit.

    (1, 0, 0) when no layout fits at all.
    """
    best = (1, 0, 0)
    for columns in range(1, count + 1):
        rows = math.ceil(count / columns)
        width = (max_side - _GUTTER) // columns - _GUTTER
        height = (max_side - _GUTTER) // rows - _GUTTER - label_height
        if width <= 0 or height <= 0:
            continue
        width = min(width, int(height * aspect))
        height = min(height, int(width / aspect))
        if width * height > best[1] * best[2]:
            best = (columns, width, height)
    return best


def _pixel_source(
    job: Job, image_set: ImageSet, image_id: str, copies: Mapping[str, WorkingCopy]
) -> Path:
    copy = copies.get(image_id)
    if copy is None:
        return image_set.root / image_id
    if working_copy_changed(job, copy):
        raise WorkingCopyChangedError(
            f"working copy of {image_id} is missing or changed since it was made; "
            "run prepare_working_copies to remake it"
        )
    return working_copy_path(job, image_id)


def _display_image(path: Path, box: Box) -> Image.Image:
    with Image.open(path) as img:
        # JPEG only: decode at a reduced DCT scale, so a 50 MP photo never decodes in full.
        # The box is for the displayed image; draft works on the stored, unrotated one.
        box_w, box_h = box
        if img.getexif().get(ExifTags.Base.Orientation) in _QUARTER_TURNS:
            box_w, box_h = box_h, box_w
        scale = min(1.0, box_w / img.width, box_h / img.height)
        img.draft(
            "RGB", (max(1, math.ceil(img.width * scale)), max(1, math.ceil(img.height * scale)))
        )
        shown = ImageOps.exif_transpose(img)
    if shown.mode.startswith("I") or shown.mode == "F":
        shown = to_grey(shown)
    shown = shown.convert("RGB")
    shown.thumbnail(box, Image.Resampling.LANCZOS)
    return shown


def _line_height(font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> int:
    _, top, _, bottom = font.getbbox("Ag")
    return int(bottom - top) + _LABEL_PAD


def _fit(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    text: str,
    width: int,
) -> str:
    """Shorten from the middle: ids tend to differ at the end and share a prefix."""
    if draw.textlength(text, font=font) <= width:
        return text
    keep = len(text)
    while keep > 1:
        keep -= 1
        head, tail = keep // 2, keep - keep // 2
        short = f"{text[:head]}...{text[len(text) - tail :]}"
        if draw.textlength(short, font=font) <= width:
            return short
    return "..."


def deliver_sample(
    job: Job,
    image: Image.Image,
    kind: str,
    ids: tuple[str, ...],
    quality: int,
    reason: str,
    details: Mapping[str, Any],
) -> SampleResult:
    """Publish one composited image the agent will be shown and debit the image budget by one.

    `ids` name what the image shows (`SampleResult.images`); `details` go into the ledger entry
    beside the sample's path.
    """
    _check_quality(quality)
    if "sample" in details:
        raise ValueError("details may not set 'sample': it is the published sample's path")
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    with job.locked():
        # Rendering ran unlocked; another handle may have ledgered meanwhile.
        job.check_current()
        path = _publish_sample(job.paths.evidence_dir / "samples", kind, buffer.getvalue())
        job.record_usage(
            images=1,
            reason=reason or f"{kind} of {len(ids)} image(s)",
            details={"sample": path.relative_to(job.paths.root).as_posix(), **details},
        )
    (line,) = (row for row in job.record.budget.summary() if row.name == "images")
    remaining = None if line.remaining is None else int(line.remaining)
    return SampleResult(
        path=path,
        width=image.width,
        height=image.height,
        images=ids,
        images_used=int(line.used),
        image_budget=None if line.limit is None else int(line.limit),
        images_remaining=remaining,
        over_budget=remaining is not None and remaining < 0,
    )


def _publish_sample(samples: Path, kind: str, data: bytes) -> Path:
    samples.mkdir(parents=True, exist_ok=True)
    number = sum(1 for _ in samples.glob("*.jpg")) + 1
    while True:
        path = samples / f"{number:06d}-{kind}.jpg"
        try:
            publish_new(path, data)
        except FileExistsError:
            number += 1
            continue
        return path
