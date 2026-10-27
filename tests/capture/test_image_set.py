import hashlib
import io
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image
from pydantic import ValidationError
from synthetic import FAKE_MP4, MAIN_LENS, MOTION_XMP, ULTRA_WIDE_LENS, ImageFactory, textured

from reconstruct_anything.capture import ImageSet, load_image_set
from reconstruct_anything.capture import image_set as image_set_module
from reconstruct_anything.capture.image_set import jpeg_end


def test_facts_from_exif(capture_dir: Path, make_image: ImageFactory) -> None:
    make_image("a.jpg", lens=MAIN_LENS, taken=5, exposure=(1 / 120, 200))

    (facts,) = load_image_set(capture_dir).images

    assert facts.id == "a.jpg"
    assert (facts.width, facts.height) == (480, 360)
    assert facts.make == "Google"
    assert facts.model == "Pixel 10a"
    assert facts.lens_model == MAIN_LENS["lens_model"]
    assert facts.focal_length_mm == pytest.approx(4.38)
    assert facts.focal_length_35mm == 25
    assert facts.captured_at == datetime(2026, 10, 21, 7, 40, 5)
    assert facts.exposure_time_s == pytest.approx(1 / 120)
    assert facts.iso == 200
    assert facts.motion_photo is False
    assert facts.motion_photo_payload_bytes is None


def test_content_hash_is_sha256_of_file(capture_dir: Path, make_image: ImageFactory) -> None:
    path = make_image("a.jpg")

    (facts,) = load_image_set(capture_dir).images

    assert facts.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert facts.size_bytes == path.stat().st_size


def test_image_without_exif_has_empty_lens_identity(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    make_image("plain.jpg")

    (facts,) = load_image_set(capture_dir).images

    assert facts.make is None and facts.lens_model is None and facts.focal_length_mm is None
    assert facts.captured_at is None


def test_lens_key_separates_ultra_wide_and_ignores_orientation(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    make_image("main.jpg", lens=MAIN_LENS)
    make_image("main_rotated.jpg", lens=MAIN_LENS, size=(360, 480), orientation=6)
    make_image("wide.jpg", lens=ULTRA_WIDE_LENS)

    main, rotated, wide = load_image_set(capture_dir).images

    assert main.lens_key == rotated.lens_key
    assert main.lens_key != wide.lens_key
    assert "1.95" in wide.lens_key.label


def test_motion_photo_payload_detected(capture_dir: Path, make_image: ImageFactory) -> None:
    make_image("PXL_1.MP.jpg", motion_photo=True)

    (facts,) = load_image_set(capture_dir).images

    assert facts.motion_photo is True
    assert facts.motion_photo_payload_bytes == len(FAKE_MP4)
    assert facts.trailing_bytes == len(FAKE_MP4)


def test_xmp_flag_alone_marks_motion_photo(capture_dir: Path, make_image: ImageFactory) -> None:
    path = make_image("flag.jpg", motion_photo=True)
    path.write_bytes(path.read_bytes()[: -len(FAKE_MP4)])

    (facts,) = load_image_set(capture_dir).images

    assert facts.motion_photo is True
    assert facts.motion_photo_payload_bytes is None


def test_trailing_data_without_mp4_is_not_a_motion_photo(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    path = make_image("gainmap.jpg")
    with path.open("ab") as f:
        f.write(b"\xff\xd8\xff\xd9")

    (facts,) = load_image_set(capture_dir).images

    assert facts.motion_photo is False
    assert facts.trailing_bytes == 4


def test_stray_ftyp_bytes_are_not_a_video(capture_dir: Path, make_image: ImageFactory) -> None:
    path = make_image("stray.jpg")
    with path.open("ab") as f:
        f.write(b"\xff\xff\xff\xffftypisom" + b"\x00\x00\x00\x18ftyp\x01\x02\x03\x04")

    (facts,) = load_image_set(capture_dir).images

    assert facts.motion_photo is False
    assert facts.motion_photo_payload_bytes is None


def test_jpeg_end_skips_markers_inside_exif_thumbnail(tmp_path: Path) -> None:
    # An EXIF segment can carry its own complete JPEG (thumbnail), EOI included.
    thumb = tmp_path / "thumb.jpg"
    Image.new("RGB", (8, 8), "red").save(thumb)
    inner = thumb.read_bytes()
    app1 = b"\xff\xe1" + (len(inner) + 2).to_bytes(2, "big") + inner
    main = tmp_path / "main.jpg"
    Image.new("RGB", (16, 16), "blue").save(main)
    body = main.read_bytes()
    data = body[:2] + app1 + body[2:]

    assert jpeg_end(data) == len(data)
    assert jpeg_end(data + b"tail") == len(data)
    assert jpeg_end(b"not a jpeg") is None


def test_recurses_sorted_with_posix_ids(capture_dir: Path, make_image: ImageFactory) -> None:
    make_image("b.jpg")
    make_image("sub/a.jpg")
    make_image("A.png")
    make_image("c.tiff")

    ids = [f.id for f in load_image_set(capture_dir).images]

    assert ids == ["A.png", "b.jpg", "c.tiff", "sub/a.jpg"]


def test_sixteen_bit_png_brightness_is_rescaled(capture_dir: Path) -> None:
    Image.fromarray(np.full((40, 60), 32896, dtype=np.uint16)).save(capture_dir / "deep.png")

    (facts,) = load_image_set(capture_dir).images

    assert facts.signals.brightness == pytest.approx(128, abs=1)


def test_unsupported_and_hidden_files(capture_dir: Path, make_image: ImageFactory) -> None:
    make_image("a.jpg")
    (capture_dir / "b.heic").write_bytes(b"heic")
    (capture_dir / "notes.txt").write_text("hi", encoding="utf-8")
    (capture_dir / ".DS_Store").write_bytes(b"x")
    (capture_dir / ".hidden").mkdir()
    (capture_dir / ".hidden" / "c.jpg").write_bytes(b"x")

    image_set = load_image_set(capture_dir)

    assert [f.id for f in image_set.images] == ["a.jpg"]
    assert image_set.unsupported == ("b.heic", "notes.txt")


def test_unreadable_files_are_reported_not_raised(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    make_image("good.jpg")
    (capture_dir / "garbage.jpg").write_bytes(b"definitely not a jpeg")
    truncated = make_image("truncated.jpg", seed=3)
    truncated.write_bytes(truncated.read_bytes()[:400])

    image_set = load_image_set(capture_dir)

    assert [f.id for f in image_set.images] == ["good.jpg"]
    assert [u.id for u in image_set.unreadable] == ["garbage.jpg", "truncated.jpg"]
    assert all(u.reason for u in image_set.unreadable)


def test_source_files_are_never_modified(capture_dir: Path, make_image: ImageFactory) -> None:
    paths = [make_image("a.jpg", motion_photo=True), make_image("b.jpg", lens=MAIN_LENS)]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths}

    load_image_set(capture_dir)

    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in paths} == before


def test_capture_order_uses_exif_time_then_name(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    make_image("a.jpg", seed=1, taken=30)
    make_image("b.jpg", seed=2, taken=10)
    make_image("c.jpg", seed=3, taken=20)

    assert load_image_set(capture_dir).capture_order() == ("b.jpg", "c.jpg", "a.jpg")


def test_capture_order_falls_back_to_name_when_any_time_missing(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    make_image("a.jpg", seed=1, taken=30)
    make_image("b.jpg", seed=2)

    assert load_image_set(capture_dir).capture_order() == ("a.jpg", "b.jpg")


def test_parallel_load_matches_sequential(capture_dir: Path, make_image: ImageFactory) -> None:
    for i in range(6):
        make_image(f"{i}.jpg", seed=i, lens=MAIN_LENS, taken=i)

    assert load_image_set(capture_dir, max_workers=3) == load_image_set(capture_dir)


def test_image_set_is_frozen(capture_dir: Path, make_image: ImageFactory) -> None:
    make_image("a.jpg")
    image_set = load_image_set(capture_dir)

    with pytest.raises(ValidationError):
        image_set.unsupported = ("x",)  # type: ignore[misc]
    assert ImageSet.model_validate_json(image_set.model_dump_json()) == image_set


def test_missing_root_raises(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        load_image_set(tmp_path / "nope")


def _jpeg_bytes(seed: int = 0, **options) -> bytes:
    pixels = textured(seed, (192, 128)).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).convert("RGB").save(buffer, "JPEG", quality=95, **options)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "options",
    [
        {"progressive": True},
        {"restart_marker_blocks": 2},
        {"restart_marker_rows": 1},
        {"progressive": True, "restart_marker_blocks": 2},
    ],
    ids=["progressive", "restart-blocks", "restart-rows", "progressive-restart"],
)
def test_jpeg_end_handles_progressive_and_restart_markers(options: dict) -> None:
    data = _jpeg_bytes(**options)

    assert jpeg_end(data) == len(data)
    assert jpeg_end(data + FAKE_MP4) == len(data)


def test_jpeg_end_resyncs_over_stray_bytes_between_segments() -> None:
    data = _jpeg_bytes()
    app0_end = 4 + int.from_bytes(data[4:6], "big")
    damaged = data[:app0_end] + b"\x00\x00garbage" + data[app0_end:]

    assert jpeg_end(damaged) == len(damaged)


def test_pixel_layout_primary_gain_map_and_video(capture_dir: Path) -> None:
    # Pixel Ultra HDR motion photo: primary JPEG, then a gain-map JPEG, then the MP4.
    buffer = io.BytesIO()
    Image.fromarray(textured(1, (192, 128)).astype(np.uint8)).convert("RGB").save(
        buffer, "JPEG", xmp=MOTION_XMP, progressive=True
    )
    gain_map = _jpeg_bytes(seed=2, restart_marker_blocks=2)
    (capture_dir / "PXL_1.MP.jpg").write_bytes(buffer.getvalue() + gain_map + FAKE_MP4)

    (facts,) = load_image_set(capture_dir).images

    assert facts.motion_photo is True
    assert facts.motion_photo_payload_bytes == len(FAKE_MP4)
    assert facts.trailing_bytes == len(gain_map) + len(FAKE_MP4)
    assert facts.trailer_scan_failed is False


def test_failed_trailer_scan_is_recorded_and_keeps_xmp_flag(
    capture_dir: Path, make_image: ImageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_image("PXL_1.MP.jpg", motion_photo=True)
    monkeypatch.setattr(image_set_module, "_scan_jpeg", lambda data: None)

    (facts,) = load_image_set(capture_dir).images

    assert facts.trailer_scan_failed is True
    assert facts.motion_photo is True
    assert facts.motion_photo_payload_bytes is None


def test_mode_i_tiff_brightness_is_rescaled(capture_dir: Path) -> None:
    pixels = np.full((40, 60), 32896, dtype=np.int32)
    Image.fromarray(pixels).save(capture_dir / "deep.tif")

    (facts,) = load_image_set(capture_dir).images

    assert facts.signals.brightness == pytest.approx(128, abs=1)


def test_float_tiff_in_unit_range_is_rescaled(capture_dir: Path) -> None:
    Image.fromarray(np.full((40, 60), 0.5, dtype=np.float32)).save(capture_dir / "f.tif")

    (facts,) = load_image_set(capture_dir).images

    assert facts.signals.brightness == pytest.approx(127.5, abs=1)


def test_corrupt_exif_is_a_note_not_a_warning(capture_dir: Path) -> None:
    exif = Image.Exif()
    exif[ExifTags.Base.Make] = "Google" * 10
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.LensModel] = "x" * 100
    Image.fromarray(textured(0, (96, 64)).astype(np.uint8)).save(
        capture_dir / "bad.jpg", exif=exif.tobytes()[:-60]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (facts,) = load_image_set(capture_dir).images

    assert any("EXIF" in note for note in facts.notes)
