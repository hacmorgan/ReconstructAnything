"""Source photos and the per-image facts the Capture Inspector reasons over.

Files are opened read-only and each is read once: the same bytes feed the content hash, the
JPEG trailer scan and a reduced-size decode for the pixel signals.
"""

import hashlib
import io
import math
import os
import re
import struct
import threading
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ExifTags, Image
from pydantic import BaseModel, ConfigDict, Field

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

SUPPORTED_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff"})
THUMBNAIL_LONG_SIDE = 1024
DHASH_SIZE = 16

_Tag = ExifTags.Base
# An entropy-coded segment ends at the first 0xFF not followed by stuffing (00), a restart
# marker (D0-D7) or a fill byte (FF).
_SEGMENT_END = re.compile(rb"\xff[^\x00\xd0-\xd7\xff]")
_XMP_MOTION_FLAG = re.compile(rb"(?:MotionPhoto|MicroVideo)\s*(?:=\s*[\"']1[\"']|>\s*1\s*<)")
_XMP_SEARCH_LIMIT = 256 * 1024
_EXIF_LOCK = threading.Lock()
_STANDALONE_MARKERS = frozenset({0x01, *range(0xD0, 0xD8)})


class LensKey(BaseModel):
    """What makes two photos share one set of camera intrinsics.

    Resolution is stored long side first, so portrait and landscape frames of one camera match.
    """

    model_config = _MODEL_CONFIG

    make: str | None
    model: str | None
    lens_model: str | None
    focal_length_mm: float | None
    focal_length_35mm: int | None
    long_side: int
    short_side: int

    @property
    def label(self) -> str:
        parts = [" ".join(p for p in (self.make, self.model) if p) or "unknown camera"]
        if self.lens_model:
            parts.append(self.lens_model)
        if self.focal_length_mm is not None:
            focal = f"{self.focal_length_mm:g}mm"
            if self.focal_length_35mm is not None:
                focal += f" ({self.focal_length_35mm}mm equiv.)"
            parts.append(focal)
        parts.append(f"{self.long_side}x{self.short_side}")
        return " · ".join(parts)


class ImageSignals(BaseModel):
    """Pixel statistics from a greyscale thumbnail (long side `THUMBNAIL_LONG_SIDE`).

    `sharpness` is the variance of the 4-neighbour Laplacian; `brightness` the mean grey level
    (0-255); `dhash` a difference hash of `DHASH_SIZE`² bits, hex encoded.
    """

    model_config = _MODEL_CONFIG

    sharpness: float = Field(ge=0)
    brightness: float = Field(ge=0, le=255)
    dhash: str = Field(pattern=r"^[0-9a-f]+$")
    # Grey-level standard deviation of the image the hash was taken from; near zero means a
    # flat frame whose hash is all zeros and says nothing about its content.
    dhash_contrast: float = Field(ge=0)


class ImageFacts(BaseModel):
    model_config = _MODEL_CONFIG

    id: str
    format: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    orientation: int | None = None
    make: str | None = None
    model: str | None = None
    lens_model: str | None = None
    focal_length_mm: float | None = None
    focal_length_35mm: int | None = None
    captured_at: datetime | None = None
    exposure_time_s: float | None = None
    f_number: float | None = None
    iso: int | None = None
    motion_photo: bool = False
    motion_photo_payload_bytes: int | None = Field(default=None, gt=0)
    # Bytes after the primary JPEG's end: a motion-photo video, an HDR gain map, or both.
    trailing_bytes: int = Field(default=0, ge=0)
    # The JPEG marker walk could not find the primary image's end, so no embedded video was
    # looked for; `motion_photo` then rests on the XMP flag alone.
    trailer_scan_failed: bool = False
    signals: ImageSignals
    notes: tuple[str, ...] = ()

    @property
    def lens_key(self) -> LensKey:
        focal = None if self.focal_length_mm is None else round(self.focal_length_mm, 2)
        return LensKey(
            make=self.make,
            model=self.model,
            lens_model=self.lens_model,
            focal_length_mm=focal,
            focal_length_35mm=self.focal_length_35mm,
            long_side=max(self.width, self.height),
            short_side=min(self.width, self.height),
        )


class UnreadableFile(BaseModel):
    model_config = _MODEL_CONFIG

    id: str
    reason: str


class ImageSet(BaseModel):
    """A capture folder: readable images sorted by id (POSIX path relative to `root`).

    Subfolders are included; hidden files and folders (leading '.') are not. Files whose
    suffix is not JPEG/PNG/TIFF are listed in `unsupported` rather than dropped.
    """

    model_config = _MODEL_CONFIG

    root: Path
    images: tuple[ImageFacts, ...] = ()
    unsupported: tuple[str, ...] = ()
    unreadable: tuple[UnreadableFile, ...] = ()

    def capture_order(self) -> tuple[str, ...]:
        """By EXIF capture time when every image has one, otherwise by id."""
        if self.images and all(f.captured_at is not None for f in self.images):
            ordered = sorted(self.images, key=lambda f: (f.captured_at, f.id))
            return tuple(f.id for f in ordered)
        return tuple(f.id for f in self.images)


def load_image_set(root: Path, *, max_workers: int = 1) -> ImageSet:
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"capture folder not found: {root}")
    supported: list[str] = []
    unsupported: list[str] = []
    for image_id in sorted(_walk(root)):
        suffix = Path(image_id).suffix.lower()
        (supported if suffix in SUPPORTED_SUFFIXES else unsupported).append(image_id)

    def read(image_id: str) -> ImageFacts | UnreadableFile:
        return read_image(root / image_id, image_id)

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(read, supported))
    else:
        results = [read(i) for i in supported]
    return ImageSet(
        root=root,
        images=tuple(r for r in results if isinstance(r, ImageFacts)),
        unsupported=tuple(unsupported),
        unreadable=tuple(r for r in results if isinstance(r, UnreadableFile)),
    )


def _walk(root: Path) -> Iterator[str]:
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        relative = Path(directory).relative_to(root)
        for name in filenames:
            if not name.startswith("."):
                yield (relative / name).as_posix()


def read_image(path: Path, image_id: str) -> ImageFacts | UnreadableFile:
    try:
        data = path.read_bytes()
    except OSError as e:
        return UnreadableFile(id=image_id, reason=f"cannot read file: {e.strerror or e}")
    try:
        with Image.open(io.BytesIO(data)) as img:
            fmt = img.format or "unknown"
            width, height = img.size
            exif_fields, notes = _read_exif(img)
            signals = _signals(img)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        return UnreadableFile(id=image_id, reason=f"cannot decode: {e}")

    motion_flag, payload, trailing, scan_failed = False, None, 0, False
    if fmt == "JPEG":
        motion_flag, payload, trailing, scan_failed = _jpeg_trailer(data)
    return ImageFacts(
        id=image_id,
        format=fmt,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        width=width,
        height=height,
        motion_photo=motion_flag or payload is not None,
        motion_photo_payload_bytes=payload,
        trailing_bytes=trailing,
        trailer_scan_failed=scan_failed,
        signals=signals,
        notes=notes,
        **exif_fields,
    )


def _read_exif(img: Image.Image) -> tuple[dict[str, Any], tuple[str, ...]]:
    """EXIF fields plus notes on anything wrong with them.

    Pillow reports damaged EXIF through `warnings`; an MCP server on stdio must not print them.
    `catch_warnings` swaps process-wide state, hence the lock when loading in parallel.
    """
    error = None
    with _EXIF_LOCK, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fields = _exif_fields(img.getexif())
        except (OSError, ValueError, SyntaxError, struct.error) as e:
            fields, error = {}, e
    notes = [f"corrupt EXIF: {w.message}" for w in caught]
    if error is not None:
        notes.append(f"EXIF ignored: {error}")
    return fields, tuple(dict.fromkeys(notes))


def _signals(img: Image.Image) -> ImageSignals:
    long_side = max(img.size)
    if long_side > THUMBNAIL_LONG_SIDE:
        scale = THUMBNAIL_LONG_SIDE / long_side
        # JPEG only: decode at a reduced DCT scale instead of full resolution.
        img.draft("L", (int(img.width * scale), int(img.height * scale)))
    grey = _to_grey(img)
    grey.thumbnail((THUMBNAIL_LONG_SIDE, THUMBNAIL_LONG_SIDE), Image.Resampling.BILINEAR)
    a = np.asarray(grey, dtype=np.float32)
    laplacian = a[1:-1, :-2] + a[1:-1, 2:] + a[:-2, 1:-1] + a[2:, 1:-1] - 4 * a[1:-1, 1:-1]
    small = np.asarray(
        grey.resize((DHASH_SIZE + 1, DHASH_SIZE), Image.Resampling.BOX), dtype=np.float32
    )
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return ImageSignals(
        sharpness=float(laplacian.var()) if laplacian.size else 0.0,
        brightness=float(a.mean()),
        dhash=np.packbits(bits).tobytes().hex(),
        dhash_contrast=float(small.std()),
    )


def _to_grey(img: Image.Image) -> Image.Image:
    if not (img.mode.startswith("I") or img.mode == "F"):
        return img.convert("L")
    # convert("L") clips integer and float samples at 255 instead of rescaling them. Scale by
    # the smallest conventional full range that holds the data, not by min/max, so a dark
    # frame stays dark and exposure comparisons still mean something.
    arr = np.asarray(img, dtype=np.float64)
    peak = float(arr.max()) if arr.size else 0.0
    if img.mode == "F" and peak <= 1.0:
        full_scale = 1.0
    elif peak <= 255:
        full_scale = 255.0
    elif peak <= 65535:
        full_scale = 65535.0
    else:
        full_scale = peak
    grey = arr * (255.0 / full_scale)
    return Image.fromarray(grey.clip(0, 255).round().astype(np.uint8))


def _exif_fields(exif: Image.Exif) -> dict[str, Any]:
    ifd = exif.get_ifd(ExifTags.IFD.Exif)
    return {
        "orientation": _int(exif.get(_Tag.Orientation)),
        "make": _text(exif.get(_Tag.Make)),
        "model": _text(exif.get(_Tag.Model)),
        "lens_model": _text(ifd.get(_Tag.LensModel)),
        "focal_length_mm": _positive(ifd.get(_Tag.FocalLength)),
        "focal_length_35mm": _int(ifd.get(_Tag.FocalLengthIn35mmFilm)),
        "captured_at": _datetime(
            ifd.get(_Tag.DateTimeOriginal) or exif.get(_Tag.DateTime),
            ifd.get(_Tag.SubsecTimeOriginal),
        ),
        "exposure_time_s": _positive(ifd.get(_Tag.ExposureTime)),
        "f_number": _positive(ifd.get(_Tag.FNumber)),
        "iso": _int(ifd.get(_Tag.ISOSpeedRatings)),
    }


def _first(value: Any) -> Any:
    return value[0] if isinstance(value, tuple) and value else value


def _text(value: Any) -> str | None:
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if not isinstance(value, str):
        return None
    return value.strip("\x00 ").strip() or None


def _positive(value: Any) -> float | None:
    try:
        number = float(_first(value))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _int(value: Any) -> int | None:
    number = _positive(value)
    return None if number is None else int(round(number))


def _datetime(value: Any, subsec: Any) -> datetime | None:
    text = _text(value)
    if text is None:
        return None
    try:
        stamp = datetime.strptime(text, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    digits = (_text(subsec) or "").strip()
    if digits.isdigit():
        stamp = stamp.replace(microsecond=int(digits[:6].ljust(6, "0")))
    return stamp


def jpeg_end(data: bytes) -> int | None:
    """Offset just past the primary image's EOI marker, or None if `data` is not a whole JPEG.

    Walks the marker segments rather than searching for FFD9, because an EXIF thumbnail
    embedded in APP1 carries an EOI of its own.
    """
    scan = _scan_jpeg(data)
    return None if scan is None else scan[1]


def _scan_jpeg(data: bytes) -> tuple[int, int] | None:
    """(offset of the first SOS marker, offset past EOI)."""
    if not data.startswith(b"\xff\xd8"):
        return None
    first_sos = None
    i, n = 2, len(data)
    while i + 1 < n:
        if data[i] != 0xFF:
            # Some encoders leave padding between segments; resync on the next marker.
            i = data.find(b"\xff", i)
            if i == -1:
                return None
            continue
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker == 0xD9:
            return (first_sos if first_sos is not None else i), i + 2
        if marker in _STANDALONE_MARKERS:
            i += 2
            continue
        if i + 4 > n:
            return None
        i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
        if marker == 0xDA:
            if first_sos is None:
                first_sos = i
            found = _SEGMENT_END.search(data, i)
            if found is None:
                return None
            i = found.start()
    return None


def _jpeg_trailer(data: bytes) -> tuple[bool, int | None, int, bool]:
    """(XMP advertises a motion photo, embedded MP4 size, bytes after the primary JPEG,
    whether the marker walk failed)."""
    scan = _scan_jpeg(data)
    if scan is None:
        # XMP lives in APP1, which is at most 64 KiB and comes before the image data.
        flag = _XMP_MOTION_FLAG.search(data, 0, _XMP_SEARCH_LIMIT) is not None
        return flag, None, 0, True
    header_end, end = scan
    flag = _XMP_MOTION_FLAG.search(data, 0, header_end) is not None
    start = data.find(b"ftyp", end + 4)
    while start != -1:
        box_size = int.from_bytes(data[start - 4 : start], "big")
        brand = data[start + 4 : start + 8]
        if (
            8 <= box_size <= 4096
            and len(brand) == 4
            and brand.isascii()
            and brand.rstrip(b" ").isalnum()
        ):
            return flag, len(data) - (start - 4), len(data) - end, False
        start = data.find(b"ftyp", start + 1)
    return flag, None, len(data) - end, False
