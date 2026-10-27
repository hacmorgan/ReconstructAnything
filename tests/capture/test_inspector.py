from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError
from synthetic import FAKE_MP4, MAIN_LENS, ULTRA_WIDE_LENS, ImageFactory

from reconstruct_anything.capture import (
    Finding,
    InspectionReport,
    Severity,
    Thresholds,
    inspect_capture,
    load_image_set,
)


def _main_set(make_image: ImageFactory, n: int = 10, **kwargs) -> list[str]:
    for i in range(n):
        make_image(f"img_{i:02d}.jpg", seed=100 + i, lens=MAIN_LENS, taken=i * 10, **kwargs)
    return [f"img_{i:02d}.jpg" for i in range(n)]


def _report(capture_dir: Path, **kwargs) -> InspectionReport:
    return inspect_capture(load_image_set(capture_dir), **kwargs)


def _finding(report: InspectionReport, finding_id: str) -> Finding:
    matches = [f for f in report.findings if f.id == finding_id]
    assert matches, f"no {finding_id!r} finding in {[f.id for f in report.findings]}"
    return matches[0]


def _ids(report: InspectionReport) -> set[str]:
    return {f.id for f in report.findings}


def test_clean_main_camera_set_has_no_findings(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image)

    report = _report(capture_dir)

    assert report.findings == ()
    assert len(report.lens_groups) == 1
    assert report.lens_groups[0].count == 10


def test_ultra_wide_frames_in_main_set_are_a_lens_switch(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    # Spec test 6.
    _main_set(make_image, n=8)
    make_image("wide_a.jpg", seed=1, lens=ULTRA_WIDE_LENS, taken=35)
    make_image("wide_b.jpg", seed=2, lens=ULTRA_WIDE_LENS, taken=45)

    report = _report(capture_dir)

    finding = _finding(report, "lens-switch")
    assert finding.severity is Severity.WARNING
    assert finding.images == ("wide_a.jpg", "wide_b.jpg")
    assert "2 of 10" in finding.summary
    groups = finding.evidence["groups"]
    assert [g["count"] for g in groups] == [8, 2]
    assert groups[1]["focal_length_35mm"] == 13
    assert [g.count for g in report.lens_groups] == [8, 2]


def test_resolution_change_alone_is_a_lens_switch(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    _main_set(make_image, n=6)
    make_image("small.jpg", seed=1, lens=MAIN_LENS, taken=100, size=(320, 240))

    assert _finding(_report(capture_dir), "lens-switch").images == ("small.jpg",)


def test_blurred_frame_is_flagged(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image)
    make_image("soft.jpg", seed=7, lens=MAIN_LENS, taken=55, blur=3)

    finding = _finding(_report(capture_dir), "blur")

    assert finding.severity is Severity.WARNING
    assert finding.images == ("soft.jpg",)
    assert finding.evidence["scores"]["soft.jpg"] < finding.evidence["threshold"]
    assert finding.evidence["median"] > finding.evidence["threshold"]


def test_exposure_outlier_is_flagged(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image)
    make_image("dark.jpg", seed=7, lens=MAIN_LENS, taken=55, gain=0.3)

    finding = _finding(_report(capture_dir), "exposure-spread")

    assert finding.severity is Severity.WARNING
    assert finding.images == ("dark.jpg",)
    assert finding.evidence["brightness"]["dark.jpg"] < finding.evidence["median_brightness"]


def test_bimodal_brightness_is_an_exposure_spread(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    # Half the set dark, half bright: no single outlier, but the set as a whole is spread.
    for i in range(10):
        make_image(f"{i:02d}.jpg", seed=i, lens=MAIN_LENS, taken=i, gain=0.25 if i % 2 else 1.4)

    finding = _finding(_report(capture_dir), "exposure-spread")

    assert finding.evidence["log2_spread"] > finding.evidence["max_log2_spread"]
    assert finding.images
    assert len(finding.summary) <= 200


def test_exif_exposure_range_is_evidence(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image, n=6, exposure=(1 / 100, 100))
    make_image("dark.jpg", seed=7, lens=MAIN_LENS, taken=55, gain=0.3, exposure=(1 / 1000, 50))

    evidence = _finding(_report(capture_dir), "exposure-spread").evidence

    assert evidence["exposure_time_s"] == {"min": pytest.approx(0.001), "max": pytest.approx(0.01)}
    assert evidence["iso"] == {"min": 50, "max": 100}


def test_adjacent_near_duplicates_are_reported(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image, n=6)
    make_image("dup_a.jpg", seed=7, lens=MAIN_LENS, taken=21)
    make_image("dup_b.jpg", seed=7, lens=MAIN_LENS, taken=22, jitter=1)
    make_image("dup_c.jpg", seed=7, lens=MAIN_LENS, taken=23, jitter=2)

    finding = _finding(_report(capture_dir), "near-duplicates")

    assert finding.severity is Severity.INFO
    assert finding.images == ("dup_a.jpg", "dup_b.jpg", "dup_c.jpg")
    assert finding.evidence["runs"] == [["dup_a.jpg", "dup_b.jpg", "dup_c.jpg"]]


def test_duplicates_that_are_not_adjacent_are_not_compared(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    _main_set(make_image, n=4)
    make_image("same_a.jpg", seed=7, lens=MAIN_LENS, taken=1)
    make_image("same_b.jpg", seed=7, lens=MAIN_LENS, taken=25, jitter=1)

    assert "near-duplicates" not in _ids(_report(capture_dir))


def test_motion_photos_are_informational(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image, n=4)
    make_image("PXL_a.MP.jpg", seed=1, lens=MAIN_LENS, taken=50, motion_photo=True)
    make_image("PXL_b.MP.jpg", seed=2, lens=MAIN_LENS, taken=60, motion_photo=True)

    finding = _finding(_report(capture_dir), "motion-photo")

    assert finding.severity is Severity.INFO
    assert finding.images == ("PXL_a.MP.jpg", "PXL_b.MP.jpg")
    assert finding.evidence["payload_bytes"] > 0
    assert "2 of 6" in finding.summary
    assert "curation" not in finding.summary


def test_unsupported_and_unreadable_files(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image, n=3)
    (capture_dir / "x.heic").write_bytes(b"heic")
    (capture_dir / "broken.jpg").write_bytes(b"nope")

    report = _report(capture_dir)

    assert _finding(report, "unsupported-files").images == ("x.heic",)
    unreadable = _finding(report, "unreadable-files")
    assert unreadable.severity is Severity.WARNING
    assert unreadable.images == ("broken.jpg",)
    assert "broken.jpg" in unreadable.evidence["reasons"]


def test_no_readable_images_is_an_error(capture_dir: Path) -> None:
    (capture_dir / "broken.jpg").write_bytes(b"nope")

    report = _report(capture_dir)

    assert _finding(report, "no-images").severity is Severity.ERROR
    assert report.attention == ()


def test_attention_set_mixes_contact_sheet_and_outliers(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    _main_set(make_image, n=30)
    make_image("soft.jpg", seed=7, lens=MAIN_LENS, taken=55, blur=3)
    make_image("wide.jpg", seed=8, lens=ULTRA_WIDE_LENS, taken=125)

    report = _report(capture_dir, max_attention=8)

    ids = [a.image for a in report.attention]
    assert len(ids) <= 8 and len(set(ids)) == len(ids)
    reasons = {a.image: a.reasons for a in report.attention}
    assert any("blur" in r for r in reasons["soft.jpg"])
    assert any("lens-switch" in r for r in reasons["wide.jpg"])
    contact = [i for i, r in reasons.items() if "contact sheet" in r]
    assert len(contact) >= 4
    order = report.image_set.capture_order()
    assert ids == sorted(ids, key=order.index)


def test_one_finding_does_not_crowd_out_the_contact_sheet(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    for i in range(10):
        make_image(f"a{i}.jpg", seed=i, lens=MAIN_LENS, taken=2 * i)
        make_image(f"b{i}.jpg", seed=i, lens=MAIN_LENS, taken=2 * i + 1, jitter=1)

    report = _report(capture_dir)

    assert len(_finding(report, "near-duplicates").evidence["runs"]) == 10
    outliers = [a for a in report.attention if "outlier: near-duplicates" in a.reasons]
    assert len(outliers) == 3


def test_attention_set_never_exceeds_image_count(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    _main_set(make_image, n=3)

    report = _report(capture_dir)

    assert sorted(a.image for a in report.attention) == ["img_00.jpg", "img_01.jpg", "img_02.jpg"]


def test_summaries_stay_compact_for_large_sets(capture_dir: Path, make_image: ImageFactory) -> None:
    for i in range(60):
        lens = ULTRA_WIDE_LENS if i % 3 == 0 else MAIN_LENS
        make_image(f"{i:03d}.jpg", seed=i, size=(160, 120), lens=lens, motion_photo=True)

    report = _report(capture_dir)

    assert {"lens-switch", "motion-photo"} <= _ids(report)
    assert all(len(f.summary) <= 200 and "\n" not in f.summary for f in report.findings)


def test_thresholds_are_configurable(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image)
    make_image("soft.jpg", seed=7, lens=MAIN_LENS, taken=55, blur=3)

    report = _report(capture_dir, thresholds=Thresholds(blur_robust_z=1000))

    assert "blur" not in _ids(report)
    assert report.thresholds.blur_robust_z == 1000


def test_report_round_trips_and_is_frozen(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image, n=4)
    make_image("wide.jpg", seed=8, lens=ULTRA_WIDE_LENS, taken=125, motion_photo=True)

    report = _report(capture_dir)

    assert InspectionReport.model_validate_json(report.model_dump_json()) == report
    with pytest.raises(ValidationError):
        report.findings = ()  # type: ignore[misc]


def test_inspection_is_deterministic(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image, n=5)
    make_image("wide.jpg", seed=8, lens=ULTRA_WIDE_LENS, taken=125)
    image_set = load_image_set(capture_dir)

    assert inspect_capture(image_set) == inspect_capture(image_set)


def _flat(capture_dir: Path, name: str, grey: int) -> None:
    Image.new("RGB", (120, 90), (grey, grey, grey)).save(capture_dir / name)


def test_mostly_flat_set_has_no_blur_finding(capture_dir: Path, make_image: ImageFactory) -> None:
    for i in range(8):
        _flat(capture_dir, f"flat_{i}.jpg", 60 + i)
    make_image("textured_a.jpg", seed=1)
    make_image("textured_b.jpg", seed=2)

    assert "blur" not in _ids(_report(capture_dir))


def test_flat_frames_of_different_brightness_are_not_duplicates(capture_dir: Path) -> None:
    for i, grey in enumerate((40, 90, 140, 190)):
        _flat(capture_dir, f"{i}.jpg", grey)

    assert "near-duplicates" not in _ids(_report(capture_dir))


def test_xmp_only_motion_photo_summary_says_payload_not_found(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    _main_set(make_image, n=3)
    path = make_image("flag.jpg", seed=9, motion_photo=True)
    path.write_bytes(path.read_bytes()[: -len(FAKE_MP4)])

    finding = _finding(_report(capture_dir), "motion-photo")

    assert "0.0 MB" not in finding.summary
    assert "no embedded video found" in finding.summary


def test_negative_max_attention_is_rejected(capture_dir: Path, make_image: ImageFactory) -> None:
    _main_set(make_image, n=3)

    with pytest.raises(ValueError, match="max_attention"):
        _report(capture_dir, max_attention=-1)


def test_zero_max_attention_gives_empty_attention(
    capture_dir: Path, make_image: ImageFactory
) -> None:
    _main_set(make_image, n=3)

    assert _report(capture_dir, max_attention=0).attention == ()
