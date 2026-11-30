import fcntl
import hashlib
import json
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import pytest
from experiment_helpers import GB, RUN, config, estimate, propose
from pydantic import ValidationError
from tuning_manifest import make_manifest

from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.experiments import (
    EXPERIMENTS,
    TRANSITIONS,
    Bound,
    Evaluation,
    ExperimentState,
    Failure,
    Hypothesis,
    InvalidTransitionError,
    RunResult,
    cancel_queued,
    finish_run,
    get_experiment,
    lineage,
    list_experiments,
    mark_running,
    propose_experiment,
    record_approval_decision,
    record_evaluation,
    request_approval,
    start_approval,
    start_experiment,
    withdraw_experiment,
)
from reconstruct_anything.experiments.experiment import ExperimentRecord, queue_experiment
from reconstruct_anything.job import Job, LedgerCorruptError, StaleJobError
from reconstruct_anything.storage import StoragePolicy
from reconstruct_anything.tuning.commit import CommitError, record_commit

S = ExperimentState
PLENTY = 500 * GB


def _start(job: Job, experiment_id: int, policy: StoragePolicy, **kwargs):
    return start_experiment(
        job,
        experiment_id,
        kwargs.pop("cost", estimate()),
        policy=policy,
        reason="testing",
        free_space=lambda _: PLENTY,
        job_bytes=0,
        **kwargs,
    )


def _result(minutes: float = 20) -> RunResult:
    return RunResult(stage_reached=Stage.S1, wall_clock=timedelta(minutes=minutes), gpu_hours=0.3)


def _run(job: Job, experiment_id: int, policy: StoragePolicy, outcome: str = "succeeded"):
    _start(job, experiment_id, policy)
    mark_running(job, experiment_id, RUN)
    failure = (
        Failure(failure_class="out-of-gpu-memory", message="oom") if outcome == "failed" else None
    )
    return finish_run(job, experiment_id, outcome, _result(), failure=failure)  # type: ignore[arg-type]


# --- state machine --------------------------------------------------------------------------


def test_transitions_are_spec_4_2_plus_cancelling_a_queued_run() -> None:
    assert {k: set(v) for k, v in TRANSITIONS.items()} == {
        S.PROPOSED: {S.AWAITING_APPROVAL, S.QUEUED, S.WITHDRAWN},
        S.AWAITING_APPROVAL: {S.QUEUED, S.WITHDRAWN},
        S.QUEUED: {S.RUNNING, S.CANCELLED},
        S.RUNNING: {S.SUCCEEDED, S.FAILED, S.CANCELLED},
        S.SUCCEEDED: {S.EVALUATED},
        S.FAILED: {S.EVALUATED},
        S.CANCELLED: set(),
        S.EVALUATED: set(),
        S.WITHDRAWN: set(),
    }


def test_propose_records_a_proposed_experiment(job: Job, library, images) -> None:
    configuration = config(library, images)
    record = propose(job, configuration)

    assert record.id == 1
    assert record.configuration == configuration
    assert record.created_at == job.ledger.entries()[-1].timestamp - timedelta(seconds=1)
    experiment = get_experiment(job, 1)
    assert (experiment.state, experiment.steps) == (S.PROPOSED, ())
    entry = job.ledger.entries()[-1]
    assert (entry.action, entry.details["id"], entry.details["fingerprint"]) == (
        "experiment.proposed",
        1,
        configuration.fingerprint,
    )
    assert EXPERIMENTS.file(job, 1).parent == job.paths.experiment_records_dir


def test_propose_experiment_records_tuning_commit(job: Job, library, images) -> None:
    commit = record_commit(job, make_manifest(("max-sim",)), {"max-sim": 0.3}, None)

    record = propose_experiment(
        job,
        lambda: config(library, images),
        hypothesis=Hypothesis(change="the committed values", expectation="the bow survives"),
        tuning_commit=commit.seq,
        reason=f"tuning commit #{commit.seq}",
    )

    assert record.tuning_commit == commit.seq == EXPERIMENTS.load(job, 1).tuning_commit
    assert job.ledger.entries()[-1].details["tuning_commit"] == commit.seq


def test_propose_experiment_refuses_a_non_commit_seq(job: Job, library, images) -> None:
    commit = record_commit(job, make_manifest(("max-sim",)), {"max-sim": 0.3}, None)
    before = len(job.ledger.entries())

    with pytest.raises(CommitError, match=f"#1 is not a tuning commit.*#{commit.seq}"):
        propose_experiment(
            job,
            lambda: config(library, images),
            hypothesis=Hypothesis(change="c", expectation="e"),
            tuning_commit=1,
            reason="r",
        )

    assert len(job.ledger.entries()) == before


def test_old_records_without_tuning_commit_still_load(job: Job, library, images) -> None:
    record = propose(job, config(library, images))
    data = record.model_dump(mode="json")
    del data["tuning_commit"]

    old = ExperimentRecord.model_validate(data)

    assert old.tuning_commit is None and old == record


def test_a_full_lifecycle_moves_through_every_state(
    job: Job, library, images, policy, jobs_root: Path
) -> None:
    propose(job, config(library, images))
    _start(job, 1, policy)
    assert get_experiment(job, 1).state == S.QUEUED
    mark_running(job, 1, RUN)
    finished = finish_run(job, 1, "succeeded", _result(30))
    assert finished.result == _result(30)
    evaluated = record_evaluation(
        job,
        1,
        Evaluation(metrics={"cameras_registered_share": 0.95}, hypothesis_held="yes"),
        reason="all cameras but one registered",
    )

    assert [s.state for s in evaluated.steps] == [S.QUEUED, S.RUNNING, S.SUCCEEDED, S.EVALUATED]
    assert evaluated.evaluation is not None
    assert evaluated.evaluation.metrics == (("cameras_registered_share", 0.95),)
    assert evaluated.start is not None and evaluated.start.estimate == estimate()
    assert evaluated.run == RUN
    reopened = Job.open(jobs_root, job.id)
    assert get_experiment(reopened, 1) == evaluated
    assert reopened.record.budget.usage.iterations == 1
    assert reopened.record.budget.usage.wall_clock == timedelta(minutes=30)


@pytest.mark.parametrize(
    "step",
    [
        lambda job: mark_running(job, 1, RUN),
        lambda job: finish_run(job, 1, "succeeded", _result()),
        lambda job: record_evaluation(job, 1, Evaluation(), reason="r"),
        lambda job: cancel_queued(job, 1, reason="r"),
        lambda job: record_approval_decision(
            job,
            start_approval(
                get_experiment(job, 1),
                decision="approved",
                source="user (elicited)",
                timestamp=job.clock(),
            ),
            reason="r",
        ),
    ],
)
def test_steps_a_proposed_experiment_cannot_take_write_nothing(
    job: Job, library, images, step
) -> None:
    propose(job, config(library, images))
    before = job.ledger.entries()

    with pytest.raises(InvalidTransitionError, match="proposed"):
        step(job)
    assert job.ledger.entries() == before


def test_final_states_allow_nothing(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    withdraw_experiment(job, 1, reason="changed my mind")

    with pytest.raises(InvalidTransitionError, match="it is final"):
        _start(job, 1, policy)
    with pytest.raises(InvalidTransitionError):
        request_approval(job, 1, estimate(), reason="r")


def test_a_failed_run_needs_a_failure_class_and_can_be_evaluated(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    _start(job, 1, policy)
    mark_running(job, 1, RUN)
    with pytest.raises(ValueError, match="classified failure"):
        finish_run(job, 1, "failed", _result())
    with pytest.raises(ValueError, match="no failure"):
        finish_run(
            job, 1, "succeeded", _result(), failure=Failure(failure_class="other", message="x")
        )

    failure = Failure(
        failure_class="out-of-gpu-memory",
        message="DepthMap ran out of GPU memory",
        node="DepthMap_1",
        remedies=("raise DepthMap.downscale (suggested)",),
    )
    failed = finish_run(job, 1, "failed", _result(), failure=failure)
    assert (failed.state, failed.failure) == (S.FAILED, failure)
    assert record_evaluation(job, 1, Evaluation(), reason="oom").state == S.EVALUATED


def test_queued_runs_can_be_cancelled_and_running_ones_only_through_the_runner(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 9}))
    _start(job, 1, policy)
    _start(job, 2, policy)
    mark_running(job, 1, RUN)

    with pytest.raises(InvalidTransitionError, match="through the runner"):
        cancel_queued(job, 1, reason="r")
    assert cancel_queued(job, 2, reason="not needed").state == S.CANCELLED
    assert finish_run(job, 1, "cancelled", _result(2)).state == S.CANCELLED


def test_one_experiment_runs_at_a_time(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 9}))
    _start(job, 1, policy)
    _start(job, 2, policy)
    mark_running(job, 1, RUN)

    with pytest.raises(InvalidTransitionError, match="one GPU slot"):
        mark_running(job, 2, RUN)
    finish_run(job, 1, "succeeded", _result())
    assert mark_running(job, 2, RUN).state == S.RUNNING


# --- approvals ------------------------------------------------------------------------------


def test_a_declined_approval_withdraws_in_the_same_ledger_entry(job: Job, library, images) -> None:
    propose(job, config(library, images))
    assert request_approval(job, 1, estimate(), reason="over budget").state == S.AWAITING_APPROVAL
    declined = start_approval(
        get_experiment(job, 1),
        decision="declined",
        source="relayed by agent",
        user_answer="no, too long",
        timestamp=job.clock(),
    )
    seq = len(job.ledger.entries())

    experiment = record_approval_decision(job, declined, reason="asked in chat")

    assert experiment.state == S.WITHDRAWN
    assert len(job.ledger.entries()) == seq + 1
    assert job.record.approvals[-1] == declined
    assert experiment.steps[-1].action == "approval.recorded"


def test_an_approval_keeps_the_experiment_awaiting_until_started(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    request_approval(job, 1, estimate(), reason="over budget")
    approval = start_approval(
        get_experiment(job, 1),
        decision="approved",
        source="user (elicited)",
        timestamp=job.clock(),
    )

    assert record_approval_decision(job, approval, reason="elicited").state == S.AWAITING_APPROVAL
    assert job.record.approvals[-1].projected == estimate().spend()
    assert _start(job, 1, policy).state == S.QUEUED


def test_approval_can_be_requested_again_with_a_new_estimate(job: Job, library, images) -> None:
    propose(job, config(library, images))
    request_approval(job, 1, estimate(hours=1), reason="first ask")
    again = request_approval(job, 1, estimate(hours=2), reason="estimate grew")

    assert again.state == S.AWAITING_APPROVAL
    assert again.request is not None
    assert again.request.estimate == estimate(hours=2)


# --- immutability and persistence -----------------------------------------------------------


def test_a_record_is_immutable_in_memory_and_on_disk(job: Job, library, images, policy) -> None:
    record = propose(job, config(library, images))
    _run(job, 1, policy)
    with pytest.raises(ValidationError):
        record.parent = 2  # type: ignore[misc]

    path = EXPERIMENTS.file(job, 1)
    data = json.loads(path.read_text("utf-8"))
    data["hypothesis"]["change"] = "something else"
    path.write_text(json.dumps(data), "utf-8")

    with pytest.raises(ValueError, match="changed since it was recorded"):
        list_experiments(job)
    with pytest.raises(ValueError, match="changed since it was recorded"):
        record_evaluation(job, 1, Evaluation(), reason="r")


def test_proposing_never_replaces_a_record(job: Job, library, images) -> None:
    first = propose(job, config(library, images))
    second = propose(job, config(library, images), change="same graph, re-proposed")

    assert (first.id, second.id) == (1, 2)
    assert EXPERIMENTS.load(job, 1) == first


def test_a_step_the_state_machine_forbids_makes_the_ledger_untrusted(
    job: Job, library, images
) -> None:
    propose(job, config(library, images))
    job.log_event(
        "server",
        "experiment.transitioned",
        details={"experiment": 1, "from": "proposed", "to": "running"},
    )

    with pytest.raises(LedgerCorruptError, match="proposed -> running"):
        list_experiments(job)


def test_a_step_for_an_unknown_experiment_makes_the_ledger_untrusted(job: Job) -> None:
    job.log_event(
        "server", "experiment.transitioned", details={"experiment": 4, "from": "a", "to": "b"}
    )
    with pytest.raises(LedgerCorruptError, match="unknown experiment 4"):
        list_experiments(job)


def _crash(*_: object) -> None:
    raise OSError("disk went away")


def test_a_crash_after_ledgering_a_run_end_is_replayed_on_open(
    job: Job, library, images, policy, jobs_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    propose(job, config(library, images))
    _start(job, 1, policy)
    mark_running(job, 1, RUN)

    with monkeypatch.context() as crash:
        crash.setattr(Job, "_persist", _crash)
        with pytest.raises(OSError):
            finish_run(job, 1, "succeeded", _result(45))

    reopened = Job.open(jobs_root, job.id)
    assert get_experiment(reopened, 1).state == S.SUCCEEDED
    assert reopened.record.budget.usage.wall_clock == timedelta(minutes=45)


def test_an_unledgered_record_is_not_an_experiment(
    job: Job, library, images, monkeypatch: pytest.MonkeyPatch
) -> None:
    with monkeypatch.context() as crash:
        crash.setattr(job, "log_event", _crash)
        with pytest.raises(OSError):
            propose(job, config(library, images))

    assert list_experiments(job) == ()
    assert propose(job, config(library, images)).id == 1


def test_a_stale_handle_cannot_step(job: Job, library, images, policy, jobs_root: Path) -> None:
    propose(job, config(library, images))
    Job.open(jobs_root, job.id).log_event("server", "something.happened")

    with pytest.raises(StaleJobError):
        _start(job, 1, policy)
    with pytest.raises(StaleJobError):
        propose(job, config(library, images))


def test_configure_runs_under_the_job_lock(job: Job, library, images) -> None:
    configuration = config(library, images)

    def configure():
        with job.paths.lock_file.open("a") as f, pytest.raises(BlockingIOError):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return configuration

    propose_experiment(
        job,
        configure,
        hypothesis=Hypothesis(change="c", expectation="e"),
        reason="testing",
    )


# --- records --------------------------------------------------------------------------------


def test_a_parent_must_be_a_recorded_earlier_experiment(job: Job, library, images) -> None:
    with pytest.raises(KeyError, match="no experiment 1"):
        propose(job, config(library, images), parent=1)
    propose(job, config(library, images))
    assert propose(job, config(library, images, Stage.S2), parent=1).parent == 1


@pytest.mark.parametrize(("change", "expectation"), [("", "e"), ("c", "  ")])
def test_a_hypothesis_says_what_changes_and_what_is_expected(change, expectation) -> None:
    with pytest.raises(ValidationError, match="must not be blank"):
        Hypothesis(change=change, expectation=expectation)


def test_an_estimate_bound_is_ordered_and_finite() -> None:
    with pytest.raises(ValidationError, match="below expected"):
        Bound(expected=2, upper=1)
    with pytest.raises(ValidationError, match="finite"):
        Bound(expected=1, upper=float("inf"))


def test_an_estimate_spends_its_upper_bound() -> None:
    spend = estimate(hours=1, spread=2).spend()
    assert spend.iterations == 1
    assert spend.wall_clock == timedelta(hours=2)
    assert spend.gpu_hours == pytest.approx(2.0)


def test_metrics_must_be_finite() -> None:
    with pytest.raises(ValidationError, match="finite"):
        Evaluation(metrics={"holes": float("nan")})


# --- lineage --------------------------------------------------------------------------------


def test_lineage_lists_hypothesis_state_and_headline_metrics(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images), change="baseline")
    _run(job, 1, policy)
    record_evaluation(job, 1, Evaluation(metrics={"registered": 1.0}), reason="r")
    propose(job, config(library, images, Stage.S2), parent=1, change="dense preview")
    _run(job, 2, policy, outcome="failed")
    propose(
        job,
        config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 9}),
        parent=1,
        change="fewer features",
    )
    propose(job, config(library, images[:2]), change="other root")

    roots = lineage(job)

    assert [n.id for n in roots] == [1, 4]
    first = roots[0]
    assert (first.hypothesis.change, first.state, first.metrics) == (
        "baseline",
        S.EVALUATED,
        (("registered", 1.0),),
    )
    assert [(c.id, c.state, c.failure_class) for c in first.children] == [
        (2, S.FAILED, "out-of-gpu-memory"),
        (3, S.PROPOSED, None),
    ]
    assert first.children[0].stage == Stage.S2


def test_a_cancel_racing_a_launch_is_refused_under_the_lock(
    job: Job, library, images, policy, monkeypatch: pytest.MonkeyPatch
) -> None:
    propose(job, config(library, images))
    _start(job, 1, policy)
    real = Job.locked
    raced = False

    @contextmanager
    def launch_first(self: Job):
        # The runner launches between the cancel being asked for and the cancel taking the lock.
        nonlocal raced
        if not raced:
            raced = True
            mark_running(self, 1, RUN)
        with real(self):
            yield

    monkeypatch.setattr(Job, "locked", launch_first)
    with pytest.raises(InvalidTransitionError, match="running"):
        cancel_queued(job, 1, reason="not needed")
    monkeypatch.undo()

    experiment = get_experiment(job, 1)
    assert experiment.state == S.RUNNING
    assert experiment.steps[-1].state == S.RUNNING


@pytest.mark.parametrize(
    "step",
    [
        lambda job: cancel_queued(job, 1, reason="r"),
        lambda job: withdraw_experiment(job, 1, reason="r"),
        lambda job: record_evaluation(job, 1, Evaluation(), reason="r"),
    ],
)
def test_a_run_ends_only_through_finish_run(job: Job, library, images, policy, step) -> None:
    propose(job, config(library, images))
    _start(job, 1, policy)
    mark_running(job, 1, RUN)

    with pytest.raises(InvalidTransitionError, match="running"):
        step(job)


def test_a_ledgered_run_end_without_a_result_is_untrusted(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    _start(job, 1, policy)
    mark_running(job, 1, RUN)
    job.log_event(
        "server",
        "experiment.transitioned",
        details={"experiment": 1, "from": "running", "to": "cancelled"},
    )

    with pytest.raises(LedgerCorruptError, match="result"):
        list_experiments(job)


def test_a_cancelled_run_may_carry_its_failure_class(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    _start(job, 1, policy)
    mark_running(job, 1, RUN)
    out_of_disk = Failure(failure_class="out-of-disk", message="free space reached the floor")

    cancelled = finish_run(job, 1, "cancelled", _result(), failure=out_of_disk)

    assert (cancelled.state, cancelled.failure) == (S.CANCELLED, out_of_disk)


def test_a_run_result_needs_gpu_hours_and_keeps_per_node_figures() -> None:
    with pytest.raises(ValidationError, match="gpu_hours"):
        RunResult(wall_clock=timedelta(minutes=1))  # type: ignore[call-arg]
    result = RunResult(
        wall_clock=timedelta(minutes=1),
        gpu_hours=0.01,
        node_seconds={"DepthMap_1": 45.0, "CameraInit_1": 1.0},
        node_peak_vram_bytes=(("DepthMap_1", 1_300_000_000),),
    )
    assert result.node_seconds == (("CameraInit_1", 1.0), ("DepthMap_1", 45.0))
    with pytest.raises(ValidationError, match="more than once"):
        RunResult(wall_clock=timedelta(0), gpu_hours=0, node_seconds=(("a", 1.0), ("a", 2.0)))


def test_finishing_and_cancelling_survive_an_unrelated_damaged_record(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 9}))
    propose(job, config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 8}))
    _start(job, 1, policy)
    _start(job, 2, policy)
    mark_running(job, 1, RUN)
    path = EXPERIMENTS.file(job, 3)
    path.write_text(path.read_text("utf-8").replace("cameras register", "edited"), "utf-8")

    assert finish_run(job, 1, "succeeded", _result()).state == S.SUCCEEDED
    assert cancel_queued(job, 2, reason="damaged job").state == S.CANCELLED
    with pytest.raises(ValueError, match="changed since it was recorded"):
        _start(job, 1, policy)
    with pytest.raises(ValueError, match="changed since it was recorded"):
        get_experiment(job, 3)


def test_the_record_keeps_each_images_content_identity(job: Job, library, images) -> None:
    record = propose(job, config(library, images))

    assert [p for p, _ in record.image_sha256] == [str(p) for p in images]
    expected = hashlib.sha256(images[0].read_bytes()).hexdigest()
    assert dict(record.image_sha256)[str(images[0])] == expected


def test_images_outside_the_jobs_working_copies_are_refused(
    job: Job, library, images, tmp_path
) -> None:
    outside = tmp_path / "elsewhere.jpg"
    outside.write_bytes(images[0].read_bytes())

    with pytest.raises(ValueError, match="not working copies of this job"):
        propose(job, config(library, [*images, outside]))
    assert list_experiments(job) == ()


def test_changed_working_copies_are_refused(job: Job, library, images) -> None:
    configuration = config(library, images)
    images[1].write_bytes(b"edited after configuring")

    with pytest.raises(ValueError, match="changed since they were made"):
        propose(job, configuration)


def test_queue_experiment_needs_the_callers_lock(job: Job, library, images) -> None:
    propose(job, config(library, images))
    with pytest.raises(RuntimeError, match="job.locked"):
        queue_experiment(job, get_experiment(job, 1), None, actor="agent", reason="r")  # type: ignore[arg-type]


def test_metrics_are_immutable_pairs() -> None:
    evaluation = Evaluation(metrics={"b": 2.0, "a": 1.0})
    assert evaluation.metrics == (("a", 1.0), ("b", 2.0))
    with pytest.raises(ValidationError, match="more than once"):
        Evaluation(metrics=(("a", 1.0), ("a", 2.0)))
