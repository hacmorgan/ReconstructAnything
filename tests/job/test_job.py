import shutil
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from reconstruct_anything.job import (
    Approval,
    BudgetLimits,
    BudgetUsage,
    Job,
    JobRecord,
    LedgerCorruptError,
    StaleJobError,
)


class StepClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def jobs_root(tmp_path: Path) -> Path:
    return tmp_path / "jobs"


@pytest.fixture
def job(jobs_root: Path) -> Job:
    return Job.create(
        jobs_root,
        prompt="Reconstruct the statue",
        data_path=Path("/data/statue photos"),
        goals=["watertight mesh", "texture under 4k"],
        limits=BudgetLimits(max_iterations=5, max_gpu_hours=2.0, token_budget=50_000),
        ask_threshold_hours=1.5,
        clock=StepClock(),
    )


def test_create_lays_out_job_directory_and_logs_creation(job: Job, jobs_root: Path) -> None:
    assert job.id == "20260304-050608-statue-photos"
    assert job.paths.root == jobs_root / job.id
    assert job.paths.job_file.is_file()
    (entry,) = job.ledger.entries()
    assert (entry.seq, entry.actor, entry.action) == (1, "server", "job.created")
    assert entry.details["prompt"] == "Reconstruct the statue"


def test_job_reopens_identically(job: Job, jobs_root: Path) -> None:
    job.record_usage(iterations=1, gpu_hours=0.25, wall_clock=timedelta(minutes=90))
    job.update_budget(
        BudgetLimits(max_wall_clock=timedelta(hours=3), max_gpu_hours=2.0),
        actor="user",
        reason="more time",
    )
    job.record_approval(
        Approval(
            subject="experiment-3",
            decision="approved",
            source="user (elicited)",
            evidence=("evidence/e3.png",),
            timestamp=datetime(2026, 3, 4, tzinfo=UTC),
        ),
        reason="long run",
    )

    reopened = Job.open(jobs_root, job.id)

    assert reopened.record == job.record
    assert reopened.ledger.entries() == job.ledger.entries()
    assert reopened.record.budget.usage.wall_clock == timedelta(minutes=90)
    assert reopened.record.budget.limits.max_wall_clock == timedelta(hours=3)
    assert reopened.record.goals == ("watertight mesh", "texture under 4k")
    assert reopened.record.ask_threshold_hours == 1.5
    assert reopened.record.plateau_length == 3


def test_name_overrides_data_folder_in_id(jobs_root: Path) -> None:
    job = Job.create(jobs_root, prompt="p", data_path=Path("/d/x"), name="My Run!/v2")
    assert job.id.endswith("-my-run-v2")


def test_jobs_created_in_the_same_second_get_distinct_ids(jobs_root: Path) -> None:
    def fixed() -> datetime:
        return datetime(2026, 1, 1, tzinfo=UTC)

    jobs = [Job.create(jobs_root, prompt="p", data_path=Path("/d/x"), clock=fixed) for _ in "abc"]

    assert [j.id for j in jobs] == [
        "20260101-000000-x",
        "20260101-000000-x-2",
        "20260101-000000-x-3",
    ]
    assert Job.open(jobs_root, jobs[2].id, clock=fixed).record.id == jobs[2].id
    long_name = "n" * 40
    first = Job.create(jobs_root, prompt="p", data_path=Path("/d/x"), name=long_name, clock=fixed)
    second = Job.create(jobs_root, prompt="p", data_path=Path("/d/x"), name=long_name, clock=fixed)
    assert second.id == first.id + "-2"
    assert Job.open(jobs_root, second.id).record.id == second.id


def test_open_unknown_job_fails(jobs_root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Job.open(jobs_root, "20260101-000000-nope")


def test_a_job_opens_from_its_directory_under_any_name(job: Job, tmp_path: Path) -> None:
    copy = Path(shutil.copytree(job.paths.root, tmp_path / "elsewhere" / "a-copy"))
    opened = Job.open_dir(copy)
    assert opened.record == job.record and opened.paths.root == copy.resolve()
    (copy / "job.json").write_text(job.record.model_copy(update={"id": "bad"}).model_dump_json())
    with pytest.raises(ValueError, match="no valid job id"):
        Job.open_dir(copy)


def test_record_usage_updates_budget_and_ledger(job: Job) -> None:
    job.record_usage(iterations=2, wall_clock=timedelta(minutes=30), tokens=1000, images=40)
    job.record_usage(iterations=1)

    usage = job.record.budget.usage
    assert (usage.iterations, usage.tokens, usage.images) == (3, 1000, 40)
    assert usage.wall_clock == timedelta(minutes=30)
    assert [e.action for e in job.ledger.entries()] == ["job.created"] + ["usage.recorded"] * 2


def test_update_budget_requires_reason_and_keeps_usage(job: Job, jobs_root: Path) -> None:
    job.record_usage(iterations=2)
    new_limits = BudgetLimits(max_iterations=8, max_gpu_hours=2.0)

    with pytest.raises(ValueError, match="reason"):
        job.update_budget(new_limits, actor="agent", reason="")
    job.update_budget(new_limits, actor="user", reason="user raised the cap")

    reopened = Job.open(jobs_root, job.id)
    assert reopened.record.budget.limits.max_iterations == 8
    assert reopened.record.budget.usage.iterations == 2
    assert reopened.ledger.entries()[-1].action == "budget.updated"


@pytest.mark.parametrize(
    ("source", "actor"), [("user (elicited)", "user"), ("relayed by agent", "agent")]
)
def test_approval_source_is_recorded(job: Job, source: str, actor: str) -> None:
    approval = Approval(
        subject="experiment-1",
        decision="declined",
        source=source,
        user_answer="no, too slow" if source == "relayed by agent" else None,
        timestamp=datetime(2026, 3, 4, tzinfo=UTC),
    )
    job.record_approval(approval, reason="asked about a 3h run")

    assert job.record.approvals[-1].source == source
    entry = job.ledger.entries()[-1]
    assert (entry.action, entry.actor) == ("approval.recorded", actor)


def test_relayed_approval_must_carry_verbatim_answer() -> None:
    with pytest.raises(ValueError, match="user_answer"):
        Approval(
            subject="x",
            decision="approved",
            source="relayed by agent",
            timestamp=datetime(2026, 3, 4, tzinfo=UTC),
        )


def test_tampered_ledger_blocks_mutation(job: Job) -> None:
    job.paths.ledger_file.write_text("not json\n")
    with pytest.raises(LedgerCorruptError):
        job.record_usage(iterations=1)


def test_plateau_length_must_be_positive(jobs_root: Path) -> None:
    with pytest.raises(ValueError):
        Job.create(jobs_root, prompt="p", data_path=Path("/d/x"), plateau_length=0)


@pytest.mark.parametrize("answer", ["", "  \n"])
def test_relayed_approval_rejects_blank_answer(answer: str) -> None:
    with pytest.raises(ValueError, match="user_answer"):
        Approval(
            subject="x",
            decision="approved",
            source="relayed by agent",
            user_answer=answer,
            timestamp=datetime(2026, 3, 4, tzinfo=UTC),
        )


def test_negative_usage_rejected_without_ledger_entry(job: Job) -> None:
    with pytest.raises(ValueError):
        job.record_usage(tokens=-5)
    assert len(job.ledger.entries()) == 1


def test_truncated_ledger_tail_is_detected_on_open(job: Job, jobs_root: Path) -> None:
    job.record_usage(iterations=1)
    lines = job.paths.ledger_file.read_text().splitlines()
    job.paths.ledger_file.write_text(lines[0] + "\n")

    with pytest.raises(LedgerCorruptError):
        Job.open(jobs_root, job.id)


def test_unicode_separators_in_prompt_and_reason_keep_job_usable(jobs_root: Path) -> None:
    tricky = "line\u2028break\x85and\u2029more"
    job = Job.create(jobs_root, prompt=tricky, data_path=Path("/d/x"), clock=StepClock())
    job.update_budget(BudgetLimits(max_iterations=3), actor="agent", reason=tricky)

    reopened = Job.open(jobs_root, job.id)
    reopened.record_usage(iterations=1, reason=tricky)

    assert reopened.record.prompt == tricky
    assert [e.seq for e in reopened.ledger.entries()] == [1, 2, 3]


def _failing_persist(*_: object) -> None:
    raise OSError("disk went away")


def test_crash_between_ledger_append_and_save_is_replayed_on_open(
    job: Job, jobs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approval = Approval(
        subject="e1",
        decision="approved",
        source="user (elicited)",
        timestamp=datetime(2026, 3, 4, tzinfo=UTC),
    )
    job.record_usage(iterations=1)

    with monkeypatch.context() as crash:
        crash.setattr(Job, "_persist", _failing_persist)
        with pytest.raises(OSError):
            job.record_usage(iterations=2, wall_clock=timedelta(minutes=5))
    assert job.record.budget.usage.iterations == 1  # in-memory record not swapped

    second = Job.open(jobs_root, job.id)
    assert second.record.budget.usage.iterations == 3
    assert second.record.budget.usage.wall_clock == timedelta(minutes=5)

    with monkeypatch.context() as crash:
        crash.setattr(Job, "_persist", _failing_persist)
        with pytest.raises(OSError):
            second.record_approval(approval, reason="r")

    third = Job.open(jobs_root, job.id)
    assert third.record.approvals == (approval,)
    assert third.record.budget.usage.iterations == 3
    assert third.record.ledger_seq == len(third.ledger.entries())
    assert Job.open(jobs_root, job.id).record == third.record  # replay was saved


def test_job_that_failed_to_save_refuses_further_commits(
    job: Job, jobs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as crash:
        crash.setattr(Job, "_persist", _failing_persist)
        with pytest.raises(OSError):
            job.record_usage(iterations=5)

    with pytest.raises(StaleJobError, match="reopen the job"):
        job.record_usage(iterations=1)

    assert Job.open(jobs_root, job.id).record.budget.usage.iterations == 5


def test_second_job_object_on_same_directory_cannot_commit_stale(job: Job, jobs_root: Path) -> None:
    other = Job.open(jobs_root, job.id)
    job.record_usage(iterations=1)

    with pytest.raises(StaleJobError, match="reopen the job"):
        other.record_usage(iterations=1)

    assert Job.open(jobs_root, job.id).record.budget.usage.iterations == 1


def test_nested_models_are_revalidated_before_writing(job: Job) -> None:
    before = job.paths.ledger_file.read_text()
    bad = BudgetLimits().model_copy(update={"max_iterations": -5})  # copy skips validation

    with pytest.raises(ValueError):
        job.update_budget(bad, actor="user", reason="r")
    assert job.paths.ledger_file.read_text() == before


def test_goals_must_not_be_a_bare_string(jobs_root: Path) -> None:
    with pytest.raises(TypeError, match="goals"):
        Job.create(jobs_root, prompt="p", data_path=Path("/d/x"), goals="watertight")


def test_replay_ignores_identity_keys_in_changes(job: Job, jobs_root: Path) -> None:
    entry = job.ledger.append(
        "server",
        "usage.recorded",
        details={
            "changes": {
                "id": "x",
                "ledger_seq": 99,
                "schema_version": 7,
                "budget": {"usage": {"iterations": 4}},
            }
        },
        expected_seq=1,
    )

    reopened = Job.open(jobs_root, job.id)

    assert reopened.record.id == job.id
    assert reopened.record.schema_version == 1
    assert reopened.record.ledger_seq == entry.seq
    assert reopened.record.budget.usage.iterations == 4


def test_invalid_mutation_writes_nothing(job: Job) -> None:
    before = job.paths.ledger_file.read_text()
    with pytest.raises(ValueError):
        job.record_usage(images=-1)
    assert job.paths.ledger_file.read_text() == before


@pytest.mark.parametrize("bad_id", ["../x", "..", "/etc", "a/b", "20260304-050608-"])
def test_open_rejects_ids_that_are_not_job_ids(jobs_root: Path, bad_id: str) -> None:
    with pytest.raises(ValueError, match="not a job id"):
        Job.open(jobs_root, bad_id)


def test_open_rejects_record_whose_id_differs_from_directory(job: Job, jobs_root: Path) -> None:
    other = "20990101-000000-other"
    shutil.copytree(job.paths.root, jobs_root / other)
    with pytest.raises(ValueError, match="not"):
        Job.open(jobs_root, other)


def test_records_are_immutable_and_reject_unknown_fields(job: Job) -> None:
    assert isinstance(job.record.goals, tuple)
    with pytest.raises(AttributeError):
        job.record = job.record  # type: ignore[misc]
    text = job.paths.job_file.read_text().replace(
        '"schema_version"', '"surprise": 1, "schema_version"'
    )
    job.paths.job_file.write_text(text)
    with pytest.raises(ValueError):
        Job.open(job.paths.root.parent, job.id)


def test_slug_is_truncated_before_trailing_dash_is_stripped(jobs_root: Path) -> None:
    name = "a" * 39 + "-b"
    job = Job.create(jobs_root, prompt="p", data_path=Path("/d/x"), name=name)
    assert job.id.endswith("-" + "a" * 39)


def test_log_event_ledgers_without_changing_the_record(job: Job, jobs_root: Path) -> None:
    before = job.record

    entry = job.log_event("agent", "selection.created", "drop blurred frames", {"name": "sharp"})

    assert (entry.seq, entry.actor, entry.action) == (2, "agent", "selection.created")
    assert entry.details == {"name": "sharp", "changes": {}}
    assert job.record == before.model_copy(update={"ledger_seq": 2})
    assert Job.open(jobs_root, job.id).record == job.record


def test_log_event_replays_as_a_no_op(job: Job, jobs_root: Path) -> None:
    saved = job.paths.job_file.read_text(encoding="utf-8")
    job.log_event("server", "working_copies.prepared")
    job.record_usage(images=1)
    job.paths.job_file.write_text(saved, encoding="utf-8")  # crash before both saves

    reopened = Job.open(jobs_root, job.id)

    assert reopened.record == job.record
    assert reopened.record.budget.usage.images == 1


def test_log_event_refuses_a_stale_job(job: Job, jobs_root: Path) -> None:
    Job.open(jobs_root, job.id).log_event("server", "elsewhere")

    with pytest.raises(StaleJobError, match="reopen the job"):
        job.log_event("server", "here")


def test_agent_event_needs_a_reason(job: Job) -> None:
    with pytest.raises(ValueError, match="reason"):
        job.log_event("agent", "selection.created")


def test_details_may_not_claim_changes(job: Job) -> None:
    with pytest.raises(ValueError, match="reserved"):
        job.log_event("server", "x", details={"changes": {"prompt": "hijack"}})
    with pytest.raises(ValueError, match="reserved"):
        job.record_usage(images=1, details={"changes": {}})


def test_record_usage_keeps_extra_details(job: Job) -> None:
    job.record_usage(images=1, reason="contact sheet", details={"sample": "evidence/x.jpg"})

    entry = job.ledger.entries()[-1]
    assert entry.details["sample"] == "evidence/x.jpg"
    assert entry.details["images"] == 1


def test_record_usage_can_name_its_action(job: Job, jobs_root: Path) -> None:
    job.record_usage(iterations=1, reason="run ended", action="experiment.transitioned")

    entry = job.ledger.entries()[-1]
    assert entry.action == "experiment.transitioned"
    assert Job.open(jobs_root, job.id).record.budget.usage.iterations == 1


def test_an_experiment_approval_is_not_recorded_as_a_general_one(job: Job) -> None:
    approval = Approval(
        subject="start experiment 3",
        decision="approved",
        source="user (elicited)",
        timestamp=datetime(2026, 3, 4, tzinfo=UTC),
        experiment=3,
        projected=BudgetUsage(iterations=1, gpu_hours=1.5),
    )
    with pytest.raises(ValueError, match="record_approval_decision"):
        job.record_approval(approval, reason="over budget")
    assert job.record.approvals == ()
    assert len(job.ledger.entries()) == 1


def test_require_lock_is_per_thread(job: Job) -> None:
    errors: list[BaseException] = []

    def other_thread() -> None:
        try:
            job.require_lock("x")
        except RuntimeError as err:
            errors.append(err)

    with job.locked():
        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join()
    assert len(errors) == 1


@pytest.mark.parametrize(
    "fields", [{"experiment": 3}, {"projected": BudgetUsage(iterations=1)}, {"experiment": 0}]
)
def test_experiment_approval_names_experiment_and_projection_together(fields: dict) -> None:
    with pytest.raises(ValueError):
        Approval(
            subject="x",
            decision="approved",
            source="user (elicited)",
            timestamp=datetime(2026, 3, 4, tzinfo=UTC),
            **fields,
        )


def test_require_lock_passes_only_inside_locked(job: Job) -> None:
    with pytest.raises(RuntimeError, match="must be called while holding"):
        job.require_lock("x")
    with job.locked():
        job.require_lock("x")
    with pytest.raises(RuntimeError):
        job.require_lock("x")


def test_check_current_passes_for_a_fresh_handle(job: Job, jobs_root: Path) -> None:
    job.check_current()
    Job.open(jobs_root, job.id).check_current()


def test_check_current_spots_a_stale_handle(job: Job, jobs_root: Path) -> None:
    Job.open(jobs_root, job.id).log_event("server", "elsewhere")

    with pytest.raises(StaleJobError, match="reopen the job"):
        job.check_current()


def test_data_path_is_stored_absolute(
    jobs_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    job = Job.create(jobs_root, prompt="p", data_path=Path("photos"))

    assert job.record.data_path == str(tmp_path / "photos")


def test_locked_excludes_another_handle(job: Job, jobs_root: Path) -> None:
    other = Job.open(jobs_root, job.id)
    entered = threading.Event()

    def take_lock() -> None:
        with other.locked():
            entered.set()

    with job.locked():
        assert job.paths.lock_file.is_file()
        thread = threading.Thread(target=take_lock)
        thread.start()
        assert not entered.wait(0.2)
        job.log_event("server", "inside the lock")  # committing while locked must not block
    thread.join(timeout=5)
    assert entered.is_set()


def test_a_read_only_open_replays_in_memory_and_writes_nothing(job: Job, jobs_root: Path) -> None:
    job.ledger.append("server", "test.noted", details={"changes": {"plateau_length": 5}})
    before = job.paths.job_file.read_bytes()

    opened = Job.open(jobs_root, job.id, read_only=True)

    assert opened.record.plateau_length == 5 and opened.record.ledger_seq == 2
    assert job.paths.job_file.read_bytes() == before


def test_opening_while_another_handle_commits_never_loses_or_breaks_a_commit(
    job: Job, jobs_root: Path
) -> None:
    errors: list[BaseException] = []
    done = threading.Event()

    def commit() -> None:
        try:
            for n in range(40):
                with job.locked():
                    job.log_event("server", "test.noted", details={"n": n})
        except BaseException as err:
            errors.append(err)
        finally:
            done.set()

    def reopen() -> None:
        try:
            while not done.is_set():
                Job.open(jobs_root, job.id)
        except BaseException as err:
            errors.append(err)

    threads = [
        threading.Thread(target=commit),
        *(threading.Thread(target=reopen) for _ in range(3)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert errors == []
    on_disk = JobRecord.model_validate_json(job.paths.job_file.read_text())
    assert on_disk.ledger_seq == len(job.ledger.entries()) == 41
    assert not list(job.paths.root.glob("*.tmp"))
