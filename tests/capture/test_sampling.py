import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, JpegImagePlugin
from synthetic import MAIN_LENS, ImageFactory, textured

from reconstruct_anything.capture import (
    contact_sheet,
    inspect_capture,
    load_image_set,
    prepare_working_copies,
    sample_image,
)
from reconstruct_anything.capture import sampling as sampling_module
from reconstruct_anything.capture.curation import WorkingCopyChangedError
from reconstruct_anything.job import Job, StaleJobError

MakeJob = Callable[..., Job]


@pytest.fixture
def capture(capture_dir: Path, make_image: ImageFactory) -> Path:
    for n in range(5):
        make_image(f"IMG_{n}.jpg", seed=n, lens=MAIN_LENS, taken=n, motion_photo=n == 0)
    make_image("big.jpg", seed=9, size=(2000, 1500))
    make_image("rotated.jpg", seed=8, size=(400, 200), orientation=6)
    return capture_dir


def _hashes(root: Path) -> dict[Path, tuple[str, int]]:
    return {
        p: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


def test_contact_sheet_is_one_capped_image_and_debits_the_budget(
    capture: Path, make_job: MakeJob
) -> None:
    job = make_job(image_budget=5)
    image_set = load_image_set(capture)
    ids = [f.id for f in image_set.images]

    result = contact_sheet(job, image_set, ids, captions={"big.jpg": "blur"}, reason="look")

    assert result.path.parent == job.paths.evidence_dir / "samples"
    with Image.open(result.path) as img:
        assert img.format == "JPEG"
        assert img.size == (result.width, result.height)
        assert max(img.size) <= 1568
    assert result.images == tuple(ids)
    assert (result.images_used, result.image_budget, result.images_remaining) == (1, 5, 4)
    assert result.over_budget is False
    assert job.record.budget.usage.images == 1
    entry = job.ledger.entries()[-1]
    assert (entry.actor, entry.action, entry.reason) == ("server", "usage.recorded", "look")
    assert entry.details["images"] == 1
    assert entry.details["sample"] == result.path.relative_to(job.paths.root).as_posix()
    assert entry.details["image_ids"] == ids


def test_max_side_is_configurable(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)

    result = contact_sheet(job, image_set, ["IMG_0.jpg", "IMG_1.jpg"], max_side=400)

    assert max(result.width, result.height) <= 400
    assert result.image_budget is None and result.images_remaining is None


def test_sampling_never_touches_sources_or_working_copies(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    before = _hashes(capture) | _hashes(job.paths.images_dir)

    contact_sheet(job, image_set, [f.id for f in image_set.images])
    sample_image(job, image_set, "big.jpg")

    assert _hashes(capture) | _hashes(job.paths.images_dir) == before


def test_sample_image_is_capped_and_oriented_for_display(capture: Path, make_job: MakeJob) -> None:
    job = make_job(image_budget=10)
    image_set = load_image_set(capture)

    big = sample_image(job, image_set, "big.jpg", max_side=800)
    rotated = sample_image(job, image_set, "rotated.jpg")

    assert (big.width, big.height) == (800, 600)
    assert (rotated.width, rotated.height) == (200, 400)  # EXIF orientation 6 applied
    assert big.path != rotated.path
    assert rotated.images == ("rotated.jpg",)
    assert job.record.budget.usage.images == 2
    assert rotated.images_remaining == 8


def test_small_image_is_not_upscaled(capture: Path, make_job: MakeJob) -> None:
    job = make_job()

    result = sample_image(job, load_image_set(capture), "IMG_1.jpg")

    assert (result.width, result.height) == (480, 360)


def test_exhausted_budget_still_returns_the_image(capture: Path, make_job: MakeJob) -> None:
    job = make_job(image_budget=1)
    image_set = load_image_set(capture)
    sample_image(job, image_set, "IMG_1.jpg")

    result = sample_image(job, image_set, "IMG_2.jpg")

    assert result.path.is_file()
    assert result.over_budget is True
    assert (result.images_used, result.images_remaining) == (2, -1)


def test_attention_set_contact_sheet(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    report = inspect_capture(image_set)
    assert report.attention
    captions = {a.image: ", ".join(a.reasons) for a in report.attention}

    result = contact_sheet(job, image_set, list(captions), captions=captions)

    assert result.images == tuple(captions)


def test_working_copy_is_preferred_once_prepared(
    capture: Path, make_job: MakeJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    opened: list[Path] = []
    real_open = Image.open

    def spy(fp, *args, **kwargs):
        opened.append(Path(fp))
        return real_open(fp, *args, **kwargs)

    monkeypatch.setattr(Image, "open", spy)
    sample_image(job, image_set, "IMG_0.jpg")

    assert opened == [job.paths.images_dir / "IMG_0.jpg"]


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        ([], "at least one"),
        (["nope.jpg"], "not in the image set"),
        (["IMG_1.jpg", "IMG_1.jpg"], "twice"),
    ],
    ids=["empty", "unknown", "duplicate"],
)
def test_contact_sheet_validation(
    capture: Path, make_job: MakeJob, ids: list, message: str
) -> None:
    job = make_job()
    image_set = load_image_set(capture)

    with pytest.raises(ValueError, match=message):
        contact_sheet(job, image_set, ids)
    assert job.record.budget.usage.images == 0


def test_too_many_images_for_the_size_cap(capture_dir: Path, make_image, make_job: MakeJob) -> None:
    for n in range(30):
        make_image(f"t{n:02}.jpg", seed=n, size=(64, 48))
    job = make_job()
    image_set = load_image_set(capture_dir)

    with pytest.raises(ValueError, match="too many images"):
        contact_sheet(job, image_set, [f.id for f in image_set.images], max_side=200)


def test_impossible_layout_reports_sane_tile_size(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)

    with pytest.raises(ValueError, match=r"too many images \(7\).*0x0px"):
        contact_sheet(job, image_set, [f.id for f in image_set.images], max_side=10)


@pytest.mark.parametrize("quality", [0, 96, 120])
def test_quality_is_validated(capture: Path, make_job: MakeJob, quality: int) -> None:
    job = make_job()

    with pytest.raises(ValueError, match="quality"):
        sample_image(job, load_image_set(capture), "IMG_1.jpg", quality=quality)
    assert job.record.budget.usage.images == 0


def test_sample_names_are_unique_and_never_clobber(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    samples = job.paths.evidence_dir / "samples"
    samples.mkdir(parents=True)
    squatter = samples / "000001-image.jpg"
    squatter.write_bytes(b"not ours")

    first = sample_image(job, image_set, "IMG_1.jpg")
    second = sample_image(job, image_set, "IMG_1.jpg")

    assert squatter.read_bytes() == b"not ours"
    assert len({first.path, second.path, squatter}) == 3


def test_draft_decodes_at_an_aspect_correct_reduced_size(
    capture_dir: Path, make_image: ImageFactory, make_job: MakeJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_image("huge.jpg", seed=3, size=(8000, 6000))
    job = make_job()
    decoded: list[tuple[int, int]] = []
    real_draft = JpegImagePlugin.JpegImageFile.draft

    def spy(self, mode, size):
        result = real_draft(self, mode, size)
        decoded.append(self.size)
        return result

    image_set = load_image_set(capture_dir)
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", spy)
    result = sample_image(job, image_set, "huge.jpg")

    assert decoded == [(2000, 1500)]  # a square 1568 box would decode at 4000x3000
    assert (result.width, result.height) == (1568, 1176)


def _save_mode_image(path: Path, mode: str) -> None:
    grey = textured(5, (300, 200)).astype(np.uint8)
    if mode == "I;16":
        Image.fromarray(grey.astype(np.uint16) * 257).save(path)
    else:
        Image.fromarray(grey).convert(mode).save(path)


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("deep.png", "I;16"),
        ("deep.tif", "I;16"),
        ("cmyk.jpg", "CMYK"),
        ("palette.png", "P"),
        ("alpha.png", "LA"),
    ],
)
def test_samples_any_supported_mode(
    capture_dir: Path, make_job: MakeJob, name: str, mode: str
) -> None:
    _save_mode_image(capture_dir / name, mode)
    job = make_job()
    image_set = load_image_set(capture_dir)

    result = sample_image(job, image_set, name)

    with Image.open(result.path) as img:
        assert img.mode == "RGB"
        assert img.size == (300, 200)
        assert 60 < np.asarray(img, dtype=np.float64).mean() < 200  # not clipped to white
    contact_sheet(job, image_set, [name])


def test_changed_working_copy_is_refused(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    working = job.paths.images_dir / "IMG_1.jpg"
    working.write_bytes(working.read_bytes() + b"x")

    with pytest.raises(WorkingCopyChangedError, match="IMG_1.jpg"):
        sample_image(job, image_set, "IMG_1.jpg")
    assert job.record.budget.usage.images == 0


def test_stale_handle_writes_no_sample(capture: Path, make_job: MakeJob, tmp_path: Path) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    Job.open(tmp_path / "jobs", job.id).log_event("server", "elsewhere")

    with pytest.raises(StaleJobError):
        sample_image(job, image_set, "IMG_1.jpg")
    assert not (job.paths.evidence_dir / "samples").exists() or not any(
        (job.paths.evidence_dir / "samples").iterdir()
    )


def test_facts_lookup_is_built_once(
    capture: Path, make_job: MakeJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    loads = 0
    real = sampling_module.load_working_copies

    def counting(job: Job):
        nonlocal loads
        loads += 1
        return real(job)

    monkeypatch.setattr(sampling_module, "load_working_copies", counting)
    contact_sheet(job, image_set, [f.id for f in image_set.images])

    assert loads == 1


def test_ledger_moving_during_render_publishes_nothing(
    capture: Path, make_job: MakeJob, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    other = Job.open(tmp_path / "jobs", job.id)
    real = sampling_module._display_image

    def render_while_another_handle_writes(*args, **kwargs):
        other.log_event("server", "meanwhile")
        return real(*args, **kwargs)

    monkeypatch.setattr(sampling_module, "_display_image", render_while_another_handle_writes)

    with pytest.raises(StaleJobError):
        sample_image(job, image_set, "IMG_1.jpg")
    samples = job.paths.evidence_dir / "samples"
    assert not samples.exists() or not any(samples.iterdir())
    assert Job.open(tmp_path / "jobs", job.id).record.budget.usage.images == 0
