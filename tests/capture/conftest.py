from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image, ImageFilter
from synthetic import BASE_TIME, FAKE_MP4, MOTION_XMP, ImageFactory, textured

from reconstruct_anything.job import BudgetLimits, Job


@pytest.fixture
def capture_dir(tmp_path: Path) -> Path:
    root = tmp_path / "capture"
    root.mkdir()
    return root


@pytest.fixture
def make_image(capture_dir: Path) -> ImageFactory:
    def _make(
        name: str,
        *,
        seed: int = 0,
        size: tuple[int, int] = (480, 360),
        lens: dict | None = None,
        taken: int | None = None,
        blur: float = 0.0,
        gain: float = 1.0,
        jitter: int = 0,
        motion_photo: bool = False,
        exposure: tuple[float, int] | None = None,
        orientation: int | None = None,
    ) -> Path:
        pixels = textured(seed, size) * gain
        if jitter:
            pixels = pixels + np.random.default_rng(jitter).normal(0, 2, pixels.shape)
        img = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).convert("RGB")
        if blur:
            img = img.filter(ImageFilter.GaussianBlur(blur))

        exif = Image.Exif()
        ifd = exif.get_ifd(ExifTags.IFD.Exif)
        if lens is not None:
            exif[ExifTags.Base.Make] = lens["make"]
            exif[ExifTags.Base.Model] = lens["model"]
            ifd[ExifTags.Base.LensModel] = lens["lens_model"]
            ifd[ExifTags.Base.FocalLength] = lens["focal"]
            ifd[ExifTags.Base.FocalLengthIn35mmFilm] = lens["focal_35mm"]
        if orientation is not None:
            exif[ExifTags.Base.Orientation] = orientation
        if taken is not None:
            stamp = BASE_TIME + timedelta(seconds=taken)
            ifd[ExifTags.Base.DateTimeOriginal] = stamp.strftime("%Y:%m:%d %H:%M:%S")
        if exposure is not None:
            ifd[ExifTags.Base.ExposureTime] = exposure[0]
            ifd[ExifTags.Base.ISOSpeedRatings] = exposure[1]

        path = capture_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        options: dict = {"quality": 90}
        if len(exif) or len(ifd):
            options["exif"] = exif
        if motion_photo:
            options["xmp"] = MOTION_XMP
        img.save(path, **options)
        if motion_photo:
            with path.open("ab") as f:
                f.write(FAKE_MP4)
        return path

    return _make


@pytest.fixture
def make_job(tmp_path: Path, capture_dir: Path) -> Callable[..., Job]:
    def _make(image_budget: int | None = None) -> Job:
        return Job.create(
            tmp_path / "jobs",
            prompt="Reconstruct the statue",
            data_path=capture_dir,
            limits=BudgetLimits(image_budget=image_budget),
        )

    return _make
