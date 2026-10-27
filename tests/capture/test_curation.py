import hashlib
import io
import os
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import ExifTags, Image
from pydantic import ValidationError
from synthetic import FAKE_MP4, MAIN_LENS, ImageFactory, textured

from reconstruct_anything.capture import (
    ImageSelection,
    ImageSet,
    SourceChangedError,
    create_selection,
    list_selections,
    load_image_set,
    load_selection,
    load_working_copies,
    prepare_working_copies,
    unrecorded_selections,
    verify_working_copies,
    working_copy_path,
)
from reconstruct_anything.capture import curation as curation_module
from reconstruct_anything.capture.image_set import jpeg_end
from reconstruct_anything.job import DocumentStore, Job, StaleJobError

MakeJob = Callable[..., Job]


def _gain_map() -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(textured(2, (96, 64)).astype(np.uint8)).convert("RGB").save(buffer, "JPEG")
    return buffer.getvalue()


def _pixel_motion_photo(make_image: ImageFactory, name: str) -> Path:
    """Primary JPEG with EXIF + motion XMP, then a gain-map JPEG, then the MP4."""
    path = make_image(name, lens=MAIN_LENS, motion_photo=True, taken=0)
    data = path.read_bytes()
    end = jpeg_end(data)
    assert end is not None
    path.write_bytes(data[:end] + _gain_map() + data[end:])
    return path


@pytest.fixture
def capture(capture_dir: Path, make_image: ImageFactory) -> Path:
    _pixel_motion_photo(make_image, "PXL_1.MP.jpg")
    make_image("PXL_2.jpg", seed=1, lens=MAIN_LENS, taken=1)
    make_image("sub/PXL_3.jpg", seed=2, lens=MAIN_LENS, taken=2)
    return capture_dir


def _snapshot(root: Path) -> dict[str, tuple[str, int]]:
    return {
        p.relative_to(root).as_posix(): (
            hashlib.sha256(p.read_bytes()).hexdigest(),
            p.stat().st_mtime_ns,
        )
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_sources_are_byte_identical_and_untouched(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    before = _snapshot(capture)
    image_set = load_image_set(capture)

    prepare_working_copies(job, image_set)
    create_selection(job, image_set, name="all", reason="everything")

    assert _snapshot(capture) == before


def test_motion_photo_copy_is_plain_jpeg_with_exif(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)

    manifest = prepare_working_copies(job, image_set)

    copy = manifest.copies["PXL_1.MP.jpg"]
    path = working_copy_path(job, "PXL_1.MP.jpg")
    assert path == job.paths.images_dir / "PXL_1.MP.jpg"
    data = path.read_bytes()
    assert copy.method == "stripped-trailer"
    assert copy.bytes_removed == (capture / "PXL_1.MP.jpg").stat().st_size - len(data)
    assert FAKE_MP4 not in data
    assert jpeg_end(data) == len(data)
    assert copy.working_sha256 == hashlib.sha256(data).hexdigest()

    copies = {f.id: f for f in load_image_set(job.paths.images_dir).images}
    stripped = copies["PXL_1.MP.jpg"]
    assert stripped.trailing_bytes == 0
    assert stripped.motion_photo is True  # the XMP flag lives in the primary's APP1
    with Image.open(path) as img:
        assert img.format == "JPEG"
        assert img.size == (480, 360)
        ifd = img.getexif().get_ifd(ExifTags.IFD.Exif)
        assert float(ifd[ExifTags.Base.FocalLength]) == MAIN_LENS["focal"]
        assert ifd[ExifTags.Base.LensModel] == MAIN_LENS["lens_model"]


def test_plain_images_are_real_copies_at_fixed_paths(capture: Path, make_job: MakeJob) -> None:
    job = make_job()

    manifest = prepare_working_copies(job, load_image_set(capture))

    for image_id in ("PXL_2.jpg", "sub/PXL_3.jpg"):
        copy = manifest.copies[image_id]
        path = job.paths.images_dir / image_id
        source = capture / image_id
        assert (copy.method, copy.bytes_removed) == ("copy", 0)
        assert copy.working_sha256 == copy.source_sha256
        assert not path.is_symlink()
        assert not os.path.samefile(path, source)
        assert path.read_bytes() == source.read_bytes()
        assert (copy.size_bytes, copy.mtime_ns) == (path.stat().st_size, path.stat().st_mtime_ns)


def test_editing_a_source_in_place_leaves_the_working_copy(
    capture: Path, make_job: MakeJob
) -> None:
    job = make_job()
    prepare_working_copies(job, load_image_set(capture))
    working = job.paths.images_dir / "PXL_2.jpg"
    kept = working.read_bytes()

    with (capture / "PXL_2.jpg").open("r+b") as f:
        f.write(b"\xff\xd8junk")

    assert working.read_bytes() == kept


@pytest.mark.parametrize("image_id", ["PXL_1.MP.jpg", "PXL_2.jpg"])
def test_stale_tmp_linked_to_the_source_never_truncates_it(
    capture: Path, make_job: MakeJob, image_id: str
) -> None:
    job = make_job()
    source = capture / image_id
    before = _snapshot(capture)
    target = job.paths.images_dir / image_id
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target.with_name(f".{target.name}.tmp"))

    prepare_working_copies(job, load_image_set(capture))

    assert _snapshot(capture) == before
    assert not os.path.samefile(target, source)
    assert not target.with_name(f".{target.name}.tmp").exists()  # swept


def test_failed_trailer_scan_copies_unchanged_and_says_so(
    capture: Path, make_job: MakeJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    image_set = load_image_set(capture)
    facts = image_set.images[0]
    assert facts.id == "PXL_1.MP.jpg"
    failed = facts.model_copy(update={"trailer_scan_failed": True})
    image_set = image_set.model_copy(update={"images": (failed, *image_set.images[1:])})
    job = make_job()

    manifest = prepare_working_copies(job, image_set)

    copy = manifest.copies["PXL_1.MP.jpg"]
    assert copy.method == "copy"
    assert copy.working_sha256 == copy.source_sha256
    assert copy.note and "not stripped" in copy.note
    entry = job.ledger.entries()[-1]
    assert entry.details["unstripped"] == ["PXL_1.MP.jpg"]


def test_rerun_is_a_no_op(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    first = prepare_working_copies(job, image_set)
    files = _snapshot(job.paths.images_dir)
    entries = len(job.ledger.entries())

    again = prepare_working_copies(job, image_set)

    assert again == first == load_working_copies(job)
    assert _snapshot(job.paths.images_dir) == files
    assert len(job.ledger.entries()) == entries


def test_preparation_is_ledgered_by_the_server(capture: Path, make_job: MakeJob) -> None:
    job = make_job()

    prepare_working_copies(job, load_image_set(capture))

    entry = job.ledger.entries()[-1]
    assert (entry.actor, entry.action) == ("server", "working_copies.prepared")
    assert entry.details["methods"] == {"stripped-trailer": 1, "copy": 2}
    assert entry.details["bytes_removed"] > len(FAKE_MP4)
    assert entry.details["images"] == ["PXL_1.MP.jpg", "PXL_2.jpg", "sub/PXL_3.jpg"]


def test_new_images_are_added_on_rerun(
    capture: Path, make_job: MakeJob, make_image: ImageFactory
) -> None:
    job = make_job()
    prepare_working_copies(job, load_image_set(capture))
    make_image("PXL_4.jpg", seed=4, taken=4)

    manifest = prepare_working_copies(job, load_image_set(capture))

    assert set(manifest.copies) == {"PXL_1.MP.jpg", "PXL_2.jpg", "sub/PXL_3.jpg", "PXL_4.jpg"}
    assert job.ledger.entries()[-1].details["images"] == ["PXL_4.jpg"]


def test_changed_source_is_an_error(
    capture: Path, make_job: MakeJob, make_image: ImageFactory
) -> None:
    job = make_job()
    prepare_working_copies(job, load_image_set(capture))
    working = job.paths.images_dir / "PXL_1.MP.jpg"
    kept = working.read_bytes()
    make_image("PXL_1.MP.jpg", seed=9)

    with pytest.raises(SourceChangedError, match="PXL_1.MP.jpg"):
        prepare_working_copies(job, load_image_set(capture))
    assert working.read_bytes() == kept


def test_source_changed_since_loading_is_an_error(
    capture: Path, make_job: MakeJob, make_image: ImageFactory
) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    make_image("PXL_2.jpg", seed=7)

    with pytest.raises(SourceChangedError, match="PXL_2.jpg"):
        prepare_working_copies(job, image_set)


def test_image_set_must_be_the_jobs_capture(
    capture: Path, tmp_path: Path, make_job: MakeJob
) -> None:
    job = make_job()
    other = tmp_path / "other"
    other.mkdir()
    (other / "a.jpg").write_bytes((capture / "PXL_2.jpg").read_bytes())

    with pytest.raises(ValueError, match="not this job's capture"):
        prepare_working_copies(job, load_image_set(other))


@pytest.fixture
def prepared(capture: Path, make_job: MakeJob) -> tuple[Job, ImageSet]:
    job = make_job()
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    return job, image_set


def test_selections_coexist_and_reload(prepared: tuple[Job, ImageSet], tmp_path: Path) -> None:
    job, image_set = prepared

    sharp = create_selection(
        job,
        image_set,
        name="sharp-only",
        exclusions={"PXL_2.jpg": "motion blur"},
        reason="blur finding",
        description="drop the blurred frame",
        motivated_by=("blur",),
    )
    everything = create_selection(job, image_set, name="all", reason="baseline")

    assert sharp.included == ("PXL_1.MP.jpg", "sub/PXL_3.jpg")
    assert [(e.image, e.reason) for e in sharp.exclusions] == [("PXL_2.jpg", "motion blur")]
    assert everything.included == ("PXL_1.MP.jpg", "PXL_2.jpg", "sub/PXL_3.jpg")
    assert (job.paths.selections_dir / "sharp-only.json").is_file()

    reopened = Job.open(tmp_path / "jobs", job.id)
    assert load_selection(reopened, "sharp-only") == sharp
    assert {s.name for s in list_selections(reopened).selections} == {"sharp-only", "all"}
    assert "selections" not in reopened.record.model_dump()


def test_selection_is_ledgered_with_the_agents_reason(prepared: tuple[Job, ImageSet]) -> None:
    job, image_set = prepared

    create_selection(
        job, image_set, name="sharp", exclusions={"PXL_2.jpg": "blur"}, reason="blur finding"
    )

    entry = job.ledger.entries()[-1]
    assert (entry.actor, entry.action, entry.reason) == (
        "agent",
        "selection.created",
        "blur finding",
    )
    assert entry.details["name"] == "sharp"
    assert (entry.details["included"], entry.details["excluded"]) == (2, 1)


def test_included_images_follow_capture_order(prepared: tuple[Job, ImageSet]) -> None:
    job, image_set = prepared

    selection = create_selection(
        job, image_set, name="some", include=["sub/PXL_3.jpg", "PXL_1.MP.jpg"], reason="r"
    )

    assert selection.included == ("PXL_1.MP.jpg", "sub/PXL_3.jpg")


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"include": ["nope.jpg"]}, "not in the image set"),
        ({"exclusions": {"nope.jpg": "x"}}, "not in the image set"),
        ({"include": ["PXL_2.jpg"], "exclusions": {"PXL_2.jpg": "x"}}, "both included and"),
        ({"exclusions": {"PXL_2.jpg": "  "}}, "reason"),
        ({"include": []}, "at least one"),
        (
            {"exclusions": {"PXL_1.MP.jpg": "a", "PXL_2.jpg": "b", "sub/PXL_3.jpg": "c"}},
            "at least one",
        ),
        ({"name": "Bad Name!"}, "name"),
        ({"name": "../escape"}, "name"),
    ],
    ids=[
        "unknown-include",
        "unknown-exclusion",
        "overlap",
        "blank-reason",
        "empty-include",
        "all-excluded",
        "unsafe-name",
        "path-name",
    ],
)
def test_selection_validation(prepared: tuple[Job, ImageSet], kwargs: dict, message: str) -> None:
    job, image_set = prepared
    kwargs = {"name": "sel", "reason": "r", **kwargs}

    with pytest.raises(ValueError, match=message):
        create_selection(job, image_set, **kwargs)
    assert list_selections(job).selections == ()


def test_selection_names_are_unique(prepared: tuple[Job, ImageSet]) -> None:
    job, image_set = prepared
    create_selection(job, image_set, name="sel", reason="r")

    with pytest.raises(FileExistsError, match="sel"):
        create_selection(job, image_set, name="sel", reason="again")


def test_selection_needs_working_copies(capture: Path, make_job: MakeJob) -> None:
    job = make_job()

    with pytest.raises(ValueError, match="prepare_working_copies"):
        create_selection(job, load_image_set(capture), name="sel", reason="r")


def test_selection_is_immutable(prepared: tuple[Job, ImageSet]) -> None:
    job, image_set = prepared
    selection = create_selection(job, image_set, name="sel", reason="r")

    with pytest.raises(ValidationError):
        selection.name = "other"  # type: ignore[misc]


def test_unledgered_selection_file_is_detected_and_replaceable(
    prepared: tuple[Job, ImageSet], monkeypatch: pytest.MonkeyPatch
) -> None:
    job, image_set = prepared

    def crash(*args, **kwargs):
        raise OSError("disk went away")

    with monkeypatch.context() as m:
        m.setattr(job, "log_event", crash)
        with pytest.raises(OSError, match="disk went away"):
            create_selection(job, image_set, name="sel", reason="r")

    assert (job.paths.selections_dir / "sel.json").is_file()
    assert unrecorded_selections(job) == ("sel",)
    assert list_selections(job).selections == ()
    with pytest.raises(KeyError, match="sel"):
        load_selection(job, "sel")

    retried = create_selection(job, image_set, name="sel", reason="retry")

    assert unrecorded_selections(job) == ()
    assert list_selections(job).selections == (retried,)


def test_selection_model_rejects_duplicates() -> None:
    with pytest.raises(ValidationError, match="more than once"):
        ImageSelection(
            name="dup",
            included=("a.jpg", "a.jpg"),
            created_at="2026-10-27T00:00:00Z",
        )


def test_crash_mid_prepare_reruns_cleanly(
    capture: Path, make_job: MakeJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    real = curation_module._make_working_copy
    calls = 0

    def crash_on_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("power cut")
        return real(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(curation_module, "_make_working_copy", crash_on_second)
        with pytest.raises(OSError, match="power cut"):
            prepare_working_copies(job, image_set)
    assert (job.paths.images_dir / "PXL_1.MP.jpg").is_file()
    assert not job.paths.working_copies_file.exists()
    assert [e.action for e in job.ledger.entries()] == ["job.created"]

    manifest = prepare_working_copies(job, image_set)

    assert set(manifest.copies) == {"PXL_1.MP.jpg", "PXL_2.jpg", "sub/PXL_3.jpg"}
    assert verify_working_copies(job) == ()
    (entry,) = [e for e in job.ledger.entries() if e.action == "working_copies.prepared"]
    assert entry.details["images"] == ["PXL_1.MP.jpg", "PXL_2.jpg", "sub/PXL_3.jpg"]


def test_prepare_is_ledgered_before_the_manifest_is_saved(
    capture: Path, make_job: MakeJob, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    real_write = curation_module.write_atomic

    def crash_on_manifest(path: Path, data: bytes) -> None:
        if path == job.paths.working_copies_file:
            raise OSError("power cut")
        real_write(path, data)

    with monkeypatch.context() as m:
        m.setattr(curation_module, "write_atomic", crash_on_manifest)
        with pytest.raises(OSError, match="power cut"):
            prepare_working_copies(job, image_set)
    assert job.ledger.entries()[-1].action == "working_copies.prepared"

    manifest = prepare_working_copies(job, image_set)

    assert len(manifest.copies) == 3
    prepared = [e for e in job.ledger.entries() if e.action == "working_copies.prepared"]
    assert len(prepared) == 2  # redone after the crash; a duplicate entry is harmless


def test_changed_working_copy_is_detected_and_repaired(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    working = job.paths.images_dir / "PXL_2.jpg"
    original = working.read_bytes()
    working.write_bytes(original + b"tampered")

    assert verify_working_copies(job) == ("PXL_2.jpg",)
    (job.paths.images_dir / "sub" / "PXL_3.jpg").unlink()
    assert verify_working_copies(job) == ("PXL_2.jpg", "sub/PXL_3.jpg")

    prepare_working_copies(job, image_set)

    assert verify_working_copies(job) == ()
    assert working.read_bytes() == original


def test_verify_can_rehash_contents(capture: Path, make_job: MakeJob) -> None:
    job = make_job()
    prepare_working_copies(job, load_image_set(capture))
    working = job.paths.images_dir / "PXL_2.jpg"
    stat = working.stat()
    data = bytearray(working.read_bytes())
    data[-3] ^= 0xFF
    working.write_bytes(bytes(data))
    os.utime(working, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert verify_working_copies(job) == ()
    assert verify_working_copies(job, rehash=True) == ("PXL_2.jpg",)


def test_case_insensitive_id_collision_is_refused(
    capture_dir: Path, make_image: ImageFactory, make_job: MakeJob
) -> None:
    make_image("a.jpg", seed=1)
    make_image("A.JPG", seed=2)
    image_set = load_image_set(capture_dir)
    if len(image_set.images) < 2:
        pytest.skip("case-insensitive filesystem")
    job = make_job()

    with pytest.raises(ValueError, match="differ only in case"):
        prepare_working_copies(job, image_set)
    assert not job.paths.images_dir.exists()


def test_stale_job_handle_refuses_before_writing(
    capture: Path, make_job: MakeJob, tmp_path: Path
) -> None:
    job = make_job()
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    other = Job.open(tmp_path / "jobs", job.id)
    create_selection(other, image_set, name="first", reason="from the other handle")

    with pytest.raises(StaleJobError):
        create_selection(job, image_set, name="second", reason="stale")
    assert not (job.paths.selections_dir / "second.json").exists()
    assert unrecorded_selections(other) == ()

    with pytest.raises(StaleJobError):
        prepare_working_copies(job, image_set)


def test_selection_publish_never_clobbers_a_recorded_file(
    prepared: tuple[Job, ImageSet], monkeypatch: pytest.MonkeyPatch
) -> None:
    job, image_set = prepared
    first = create_selection(job, image_set, name="sel", reason="r")
    # Lose the race: the name looks free when first checked, but is recorded by publish time.
    real = DocumentStore.recorded
    calls = 0

    def free_at_first(self: DocumentStore, job: Job) -> dict:
        nonlocal calls
        calls += 1
        return {} if calls == 1 else real(self, job)

    monkeypatch.setattr(DocumentStore, "recorded", free_at_first)

    with pytest.raises(FileExistsError, match="sel"):
        create_selection(job, image_set, name="sel", reason="again")
    monkeypatch.undo()
    assert load_selection(job, "sel") == first
    assert unrecorded_selections(job) == ()


def test_selection_file_is_verified_on_load(prepared: tuple[Job, ImageSet]) -> None:
    job, image_set = prepared
    create_selection(job, image_set, name="sel", reason="r")
    entry = job.ledger.entries()[-1]
    path = job.paths.selections_dir / "sel.json"
    assert entry.details["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()

    path.write_bytes(path.read_bytes().replace(b'"description": ""', b'"description": "edited"'))

    with pytest.raises(ValueError, match="changed since it was recorded"):
        load_selection(job, "sel")


def test_selection_file_must_hold_its_own_name(prepared: tuple[Job, ImageSet]) -> None:
    job, image_set = prepared
    create_selection(job, image_set, name="one", reason="r")
    create_selection(job, image_set, name="two", reason="r")
    one = job.paths.selections_dir / "one.json"
    two = job.paths.selections_dir / "two.json"
    two.write_bytes(one.read_bytes())

    with pytest.raises(ValueError, match="changed since it was recorded"):
        load_selection(job, "two")


def test_recorded_names_skip_malformed_and_duplicate_entries(
    prepared: tuple[Job, ImageSet],
) -> None:
    job, image_set = prepared
    selection = create_selection(job, image_set, name="sel", reason="r")
    job.log_event("agent", "selection.created", "no name recorded")
    sha = job.ledger.entries()[-2].details["sha256"]
    job.log_event("agent", "selection.created", "replayed", {"name": "sel", "sha256": sha})

    assert list_selections(job).selections == (selection,)


def test_selection_image_set_must_be_the_jobs_capture(
    prepared: tuple[Job, ImageSet], tmp_path: Path
) -> None:
    job, image_set = prepared
    elsewhere = image_set.model_copy(update={"root": tmp_path / "elsewhere"})

    with pytest.raises(ValueError, match="not this job's capture"):
        create_selection(job, elsewhere, name="sel", reason="r")


def test_prepare_sweeps_stale_temp_files(prepared: tuple[Job, ImageSet]) -> None:
    job, image_set = prepared
    stale = [
        job.paths.images_dir / "sub" / ".PXL_3.jpg.abc123.tmp",
        job.paths.selections_dir / ".sel.json.xyz.tmp",
        job.paths.evidence_dir / "samples" / ".000001-image.jpg.q.tmp",
    ]
    for path in stale:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"half written")
    keep = job.paths.selections_dir / "visible.tmp"
    keep.write_bytes(b"not ours to sweep")

    prepare_working_copies(job, image_set)

    assert not any(path.exists() for path in stale)
    assert keep.exists()


def test_bad_selection_does_not_hide_the_good_ones(prepared: tuple[Job, ImageSet]) -> None:
    job, image_set = prepared
    good = create_selection(job, image_set, name="good", reason="r")
    create_selection(job, image_set, name="bad", reason="r")
    bad = job.paths.selections_dir / "bad.json"
    bad.write_bytes(bad.read_bytes() + b" ")
    create_selection(job, image_set, name="gone", reason="r")
    (job.paths.selections_dir / "gone.json").unlink()

    listing = list_selections(job)

    assert listing.selections == (good,)
    assert set(listing.problems) == {"bad", "gone"}
    assert "changed since it was recorded" in listing.problems["bad"]


def test_ledger_entry_without_a_hash_is_reported_as_such(
    prepared: tuple[Job, ImageSet],
) -> None:
    job, image_set = prepared
    selection = create_selection(job, image_set, name="sel", reason="r")
    path = job.paths.selections_dir / "old.json"
    path.write_text(selection.model_copy(update={"name": "old"}).model_dump_json(), "utf-8")
    job.log_event("agent", "selection.created", "written by an older version", {"name": "old"})

    with pytest.raises(ValueError, match="ledger entry for selection 'old' has no file hash"):
        load_selection(job, "old")
    assert "no file hash" in list_selections(job).problems["old"]


def test_two_handles_racing_for_one_name(
    prepared: tuple[Job, ImageSet], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job, image_set = prepared
    handles = [job, Job.open(tmp_path / "jobs", job.id)]
    barrier = threading.Barrier(2)
    real_publish = DocumentStore._publish

    both_inside = threading.Barrier(2)
    published: list[str] = []

    def slow_publish(self: DocumentStore, *args, **kwargs):
        # Without the job lock both handles meet here, past check_current, and race to publish.
        # With it the first times out waiting, and the second finds the barrier broken.
        try:
            both_inside.wait(timeout=0.3)
        except threading.BrokenBarrierError:
            pass
        published.append(args[1])
        real_publish(self, *args, **kwargs)

    monkeypatch.setattr(DocumentStore, "_publish", slow_publish)
    results: list[object] = [None, None]

    def create(n: int) -> None:
        barrier.wait()
        try:
            results[n] = create_selection(
                handles[n], image_set, name="sel", reason=f"handle {n}", description=str(n)
            )
        except Exception as e:
            results[n] = e

    threads = [threading.Thread(target=create, args=(n,)) for n in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    winners = [r for r in results if isinstance(r, ImageSelection)]
    losers = [r for r in results if isinstance(r, Exception)]
    assert len(winners) == 1 and len(losers) == 1
    assert isinstance(losers[0], StaleJobError | FileExistsError)
    assert published == ["sel"]  # the loser stopped before touching the file
    reopened = Job.open(tmp_path / "jobs", job.id)
    assert load_selection(reopened, "sel") == winners[0]
    assert list_selections(reopened).problems == {}
    assert [e.details.get("name") for e in reopened.ledger.entries()].count("sel") == 1
