import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, PositiveInt

from reconstruct_anything.job import DocumentStore, Job, StaleJobError

_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


class Note(BaseModel):
    model_config = _CONFIG

    name: str
    text: str


class Draft(BaseModel):
    model_config = _CONFIG

    version: PositiveInt
    text: str


NOTES = DocumentStore(
    kind="note",
    model=Note,
    folder=lambda paths: paths.root / "notes",
    action="note.created",
    key_pattern=re.compile(r"[a-z]+"),
)
DRAFTS = DocumentStore.versioned(
    kind="draft",
    model=Draft,
    folder=lambda paths: paths.root / "drafts",
    action="draft.recorded",
)


@pytest.fixture
def jobs_root(tmp_path: Path) -> Path:
    return tmp_path / "jobs"


@pytest.fixture
def job(jobs_root: Path) -> Job:
    return Job.create(
        jobs_root,
        prompt="p",
        data_path=Path("/data/x"),
        clock=lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
    )


def _draft(text: str):
    return lambda version: Draft(version=version, text=text)


def test_create_publishes_the_file_and_ledgers_its_hash(job: Job) -> None:
    note = NOTES.create(
        job, Note(name="one", text="hi"), actor="agent", reason="why", details={"n": 1}
    )

    path = job.paths.root / "notes" / "one.json"
    entry = job.ledger.entries()[-1]
    assert (entry.actor, entry.action, entry.reason) == ("agent", "note.created", "why")
    assert entry.details == {
        "name": "one",
        "file": "notes/one.json",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n": 1,
        "changes": {},
    }
    assert NOTES.load(job, "one") == note


def test_key_is_validated_before_any_path_is_built(job: Job) -> None:
    with pytest.raises(ValueError, match=r"not a note name: '\.\./x'"):
        NOTES.load(job, "../x")
    with pytest.raises(ValueError, match="not a note name"):
        NOTES.create(job, Note(name="Bad", text=""), actor="server", reason="")


def test_names_are_unique(job: Job) -> None:
    NOTES.create(job, Note(name="one", text="a"), actor="server", reason="")
    with pytest.raises(FileExistsError, match="note 'one' already exists"):
        NOTES.create(job, Note(name="one", text="b"), actor="server", reason="")
    assert NOTES.load(job, "one").text == "a"


def test_unknown_key_is_a_key_error(job: Job) -> None:
    with pytest.raises(KeyError, match="no recorded note 'nope'"):
        NOTES.load(job, "nope")


def test_tampered_file_is_refused_on_load(job: Job) -> None:
    NOTES.create(job, Note(name="one", text="a"), actor="server", reason="")
    path = job.paths.root / "notes" / "one.json"
    path.write_bytes(path.read_bytes().replace(b'"a"', b'"b"'))

    with pytest.raises(ValueError, match="note file for 'one' changed since it was recorded"):
        NOTES.load(job, "one")


def test_file_must_hold_its_own_key(job: Job) -> None:
    NOTES.create(job, Note(name="one", text="a"), actor="server", reason="")
    NOTES.create(job, Note(name="two", text="a"), actor="server", reason="")
    folder = job.paths.root / "notes"
    (folder / "two.json").write_bytes((folder / "one.json").read_bytes())

    with pytest.raises(ValueError, match="changed since it was recorded"):
        NOTES.load(job, "two")


def test_listing_reports_problems_without_hiding_good_documents(job: Job) -> None:
    good = NOTES.create(job, Note(name="good", text=""), actor="server", reason="")
    NOTES.create(job, Note(name="bad", text=""), actor="server", reason="")
    NOTES.create(job, Note(name="gone", text=""), actor="server", reason="")
    folder = job.paths.root / "notes"
    (folder / "bad.json").write_bytes(b"not json")
    (folder / "gone.json").unlink()
    job.log_event("server", "note.created", details={"name": "nohash"})

    listing = NOTES.list(job)

    assert listing.documents == (good,)
    assert set(listing.problems) == {"bad", "gone", "nohash"}
    assert "ledger entry for note 'nohash' has no file hash" in listing.problems["nohash"]


def test_unrecorded_file_is_reported_and_replaced(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*args, **kwargs):
        raise OSError("disk went away")

    with monkeypatch.context() as m:
        m.setattr(job, "log_event", crash)
        with pytest.raises(OSError):
            NOTES.create(job, Note(name="one", text="lost"), actor="server", reason="")

    assert NOTES.unrecorded(job) == ("one",)
    assert NOTES.list(job).documents == ()

    note = NOTES.create(job, Note(name="one", text="kept"), actor="server", reason="")

    assert NOTES.unrecorded(job) == ()
    assert NOTES.load(job, "one") == note


def test_stale_handle_is_refused_before_writing(job: Job, jobs_root: Path) -> None:
    other = Job.open(jobs_root, job.id)
    other.log_event("server", "something.happened")

    with pytest.raises(StaleJobError):
        NOTES.create(job, Note(name="one", text=""), actor="server", reason="")
    with pytest.raises(StaleJobError):
        DRAFTS.create_next(job, _draft("x"), actor="server", reason="")
    assert not (job.paths.root / "notes").exists()
    assert not (job.paths.root / "drafts").exists()


def test_versioned_store_numbers_documents_and_keeps_earlier_ones(job: Job) -> None:
    assert DRAFTS.latest(job) is None

    first = DRAFTS.create_next(job, _draft("first"), actor="server", reason="")
    first_bytes = (job.paths.root / "drafts" / "1.json").read_bytes()
    second = DRAFTS.create_next(job, _draft("second"), actor="server", reason="")

    assert (first.version, second.version) == (1, 2)
    assert DRAFTS.latest(job) == second
    assert DRAFTS.load(job, 1) == first
    assert (job.paths.root / "drafts" / "1.json").read_bytes() == first_bytes
    assert [d.version for d in DRAFTS.list(job).documents] == [1, 2]
    assert job.ledger.entries()[-1].details["version"] == 2


def test_versioned_keys_must_be_positive_ints(job: Job) -> None:
    for bad in (0, -1, True, "1"):
        with pytest.raises(ValueError, match="not a draft version"):
            DRAFTS.load(job, bad)  # type: ignore[arg-type]


def test_ledger_entries_with_bad_keys_are_reported_not_loaded(job: Job) -> None:
    draft = DRAFTS.create_next(job, _draft("x"), actor="server", reason="")
    job.log_event("server", "draft.recorded", details={"version": True, "sha256": "0"})
    job.log_event("server", "draft.recorded", details={"version": "2", "sha256": "0"})
    job.log_event("server", "draft.recorded", details={"sha256": "0"})

    listing = DRAFTS.list(job)

    assert listing.documents == (draft,)
    assert listing.problems == {
        "ledger entry 3": "ledger entry 3 has no valid draft version: True",
        "ledger entry 4": "ledger entry 4 has no valid draft version: '2'",
        "ledger entry 5": "ledger entry 5 has no valid draft version: None",
    }
    assert DRAFTS.create_next(job, _draft("y"), actor="server", reason="").version == 2


@pytest.mark.parametrize("field", ["name", "file", "sha256"])
def test_details_cannot_overwrite_the_stores_own_fields(job: Job, field: str) -> None:
    with pytest.raises(ValueError, match=f"reserved.*{field}"):
        NOTES.create(
            job, Note(name="one", text=""), actor="server", reason="", details={field: "x"}
        )

    assert not (job.paths.root / "notes").exists()
    assert len(job.ledger.entries()) == 1


def test_details_cannot_overwrite_the_version(job: Job) -> None:
    with pytest.raises(ValueError, match="reserved.*version"):
        DRAFTS.create_next(job, _draft("x"), actor="server", reason="", details={"version": 9})

    assert DRAFTS.latest(job) is None


def test_missing_latest_file_is_a_clear_error(job: Job) -> None:
    DRAFTS.create_next(job, _draft("x"), actor="server", reason="")
    DRAFTS.create_next(job, _draft("y"), actor="server", reason="")
    (job.paths.root / "drafts" / "2.json").unlink()

    with pytest.raises(ValueError, match="draft 2 is recorded but unreadable"):
        DRAFTS.latest(job)
    with pytest.raises(ValueError, match="draft 2 is recorded but unreadable"):
        DRAFTS.load(job, 2)
    assert "recorded but unreadable" in DRAFTS.list(job).problems[2]


def test_versioned_build_must_use_the_assigned_version(job: Job) -> None:
    with pytest.raises(ValueError, match="built draft 7, expected 1"):
        DRAFTS.create_next(job, lambda _: Draft(version=7, text=""), actor="server", reason="")


def test_create_next_needs_a_versioned_store(job: Job) -> None:
    with pytest.raises(TypeError, match="versioned"):
        NOTES.create_next(job, lambda v: Note(name="x", text=""), actor="server", reason="")


def test_unrecorded_versioned_leftover_is_reused(job: Job, monkeypatch: pytest.MonkeyPatch) -> None:
    def crash(*args, **kwargs):
        raise OSError("disk went away")

    with monkeypatch.context() as m:
        m.setattr(job, "log_event", crash)
        with pytest.raises(OSError):
            DRAFTS.create_next(job, _draft("lost"), actor="server", reason="")
    (job.paths.root / "drafts" / "notes.json").write_text("{}", "utf-8")

    assert DRAFTS.unrecorded(job) == (1,)
    assert DRAFTS.create_next(job, _draft("kept"), actor="server", reason="").version == 1
    assert DRAFTS.unrecorded(job) == ()


def test_publish_never_clobbers_a_recorded_file(job: Job, monkeypatch: pytest.MonkeyPatch) -> None:
    first = NOTES.create(job, Note(name="one", text="a"), actor="server", reason="")
    # Lose the race: the name looks free when first checked, but is recorded by publish time.
    real = DocumentStore.recorded
    calls = 0

    def free_at_first(self: DocumentStore, job: Job) -> dict:
        nonlocal calls
        calls += 1
        return {} if calls == 1 else real(self, job)

    monkeypatch.setattr(DocumentStore, "recorded", free_at_first)

    with pytest.raises(FileExistsError, match="one"):
        NOTES.create(job, Note(name="one", text="b"), actor="server", reason="")
    monkeypatch.undo()
    assert NOTES.load(job, "one") == first


def test_create_sweeps_stale_temp_files_in_its_folder(job: Job) -> None:
    stale = job.paths.root / "notes" / ".one.json.abc.tmp"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"half written")

    NOTES.create(job, Note(name="one", text=""), actor="server", reason="")

    assert not stale.exists()


def test_record_next_runs_under_a_lock_the_caller_holds(job: Job) -> None:
    with job.locked():
        draft = DRAFTS.record_next(job, _draft("x"), actor="server", reason="")

    assert draft.version == 1
    assert DRAFTS.load(job, 1) == draft


def test_record_next_refuses_a_stale_handle(job: Job, jobs_root: Path) -> None:
    Job.open(jobs_root, job.id).log_event("server", "something.happened")

    with job.locked(), pytest.raises(StaleJobError):
        DRAFTS.record_next(job, _draft("x"), actor="server", reason="")
    assert not (job.paths.root / "drafts").exists()


def test_record_next_refuses_a_caller_without_the_lock(job: Job) -> None:
    with pytest.raises(RuntimeError, match="job.locked"):
        DRAFTS.record_next(job, _draft("x"), actor="server", reason="")
    assert DRAFTS.latest(job) is None
