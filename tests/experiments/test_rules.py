import fcntl
import hashlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from experiment_helpers import GB, RUN, config, estimate, propose, recurate, working_images

from reconstruct_anything.engine.pipeline_config import PipelineConfiguration
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.experiments import (
    Evaluation,
    ExperimentRecord,
    ExperimentState,
    Failure,
    Hypothesis,
    RunResult,
    StartRefusedError,
    cancel_queued,
    check_start,
    finish_run,
    get_experiment,
    mark_running,
    preview_differences,
    record_approval_decision,
    record_evaluation,
    request_approval,
    start_approval,
    start_experiment,
)
from reconstruct_anything.job import BudgetLimits, BudgetUsage, Job
from reconstruct_anything.storage import StoragePolicy

S = ExperimentState
PLENTY = 500 * GB


def _start(
    job: Job, experiment_id: int, policy: StoragePolicy, cost=None, free=PLENTY, job_bytes=0, **kw
):
    return start_experiment(
        job,
        experiment_id,
        cost or estimate(),
        policy=policy,
        reason="testing",
        free_space=lambda _: free,
        job_bytes=job_bytes,
        **kw,
    )


def _record(configuration: PipelineConfiguration, changed: Path | None = None) -> ExperimentRecord:
    shas = tuple(
        (
            p,
            "0" * 64
            if changed is not None and p == str(changed)
            else hashlib.sha256(p.encode()).hexdigest(),
        )
        for p in configuration.images
    )
    return ExperimentRecord(
        id=1,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        hypothesis=Hypothesis(change="c", expectation="e"),
        configuration=configuration,
        image_sha256=shas,
    )


def _refusals(excinfo: pytest.ExceptionInfo[StartRefusedError]) -> set[str]:
    return {r.rule for r in excinfo.value.check.refusals}


def _run_and_evaluate(job: Job, experiment_id: int, policy: StoragePolicy, **kw) -> None:
    _start(job, experiment_id, policy, **kw)
    mark_running(job, experiment_id, RUN)
    finish_run(
        job, experiment_id, "succeeded", RunResult(wall_clock=timedelta(minutes=10), gpu_hours=0.1)
    )
    record_evaluation(job, experiment_id, Evaluation(metrics={"m": 1.0}), reason="looks right")


def _approve(job: Job, experiment_id: int, cost, decision="approved"):
    request_approval(job, experiment_id, cost, reason="over budget")
    approval = start_approval(
        get_experiment(job, experiment_id),
        decision=decision,
        source="user (elicited)",
        timestamp=job.clock(),
    )
    return record_approval_decision(job, approval, reason="asked the user")


# --- rule 1: budget (spec test 4, first half) -----------------------------------------------


def test_a_start_within_budget_needs_no_approval(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    started = _start(job, 1, policy, cost=estimate(hours=1))

    assert started.start.approval is None


def test_an_over_budget_start_is_refused_without_an_approval(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    before = job.ledger.entries()

    with pytest.raises(StartRefusedError, match="gpu_hours") as excinfo:
        _start(job, 1, policy, cost=estimate(hours=3))  # upper bound 4.5 h > 4 GPU-hours

    assert _refusals(excinfo) == {"budget"}
    assert "Request approval" in str(excinfo.value)
    assert job.ledger.entries() == before
    assert get_experiment(job, 1).state == S.PROPOSED


def test_a_recorded_approval_covers_the_estimate_it_approved(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    _approve(job, 1, estimate(hours=3))

    started = _start(job, 1, policy, cost=estimate(hours=3))

    assert started.state == S.QUEUED
    assert job.record.approvals[started.start.approval or 0].experiment == 1


def test_an_approval_for_a_smaller_estimate_does_not_cover_a_bigger_one(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    _approve(job, 1, estimate(hours=3))

    with pytest.raises(StartRefusedError) as excinfo:
        _start(job, 1, policy, cost=estimate(hours=4))
    assert _refusals(excinfo) == {"budget"}


def test_an_approval_covers_only_its_own_experiment(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 9}))
    _approve(job, 1, estimate(hours=3))

    with pytest.raises(StartRefusedError):
        _start(job, 2, policy, cost=estimate(hours=3))


def test_runs_in_flight_count_against_the_budget(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 9}))
    _start(job, 1, policy, cost=estimate(hours=2))  # 3 h at its upper bound

    check = check_start(job, 2, estimate(hours=1), policy=policy, free_space=lambda _: PLENTY)

    assert [r.rule for r in check.refusals] == ["budget"]
    assert check.committed.gpu_hours == pytest.approx(3.0)


def test_an_iteration_limit_reached_needs_approval(make_job, library, policy) -> None:
    job = make_job(BudgetLimits(max_iterations=0))
    propose(job, config(library, working_images(job)))

    check = check_start(job, 1, estimate(), policy=policy, free_space=lambda _: PLENTY)

    assert check.over_budget == ("iterations",)


def test_an_unlimited_budget_never_needs_approval(make_job, library, policy) -> None:
    job = make_job()
    propose(job, config(library, working_images(job)))

    assert check_start(
        job, 1, estimate(hours=100), policy=policy, free_space=lambda _: PLENTY
    ).allowed


# --- rule 2: no blind full runs (spec test 4, second half) ----------------------------------


@pytest.mark.parametrize("stage", [Stage.S3, Stage.S4])
def test_a_full_run_without_an_evaluated_s2_is_refused(
    job: Job, library, images, policy, stage: Stage
) -> None:
    propose(job, config(library, images))
    _run_and_evaluate(job, 1, policy)
    propose(job, config(library, images, stage), parent=1)

    with pytest.raises(StartRefusedError, match="no S2 experiment among its ancestors") as excinfo:
        _start(job, 2, policy)
    assert _refusals(excinfo) == {"no-blind-full-run"}


def test_an_override_reason_lets_a_full_run_start_and_is_recorded(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images, Stage.S3))

    with pytest.raises(StartRefusedError):
        _start(job, 1, policy, override_reason="   ")
    started = _start(job, 1, policy, override_reason="user asked for a full run straight away")

    assert started.start.override_reason == "user asked for a full run straight away"
    assert started.start.preview_rejections == ("there is no S2 experiment among its ancestors",)


def test_an_evaluated_s2_differing_only_in_resolution_allows_the_full_run(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images, Stage.S2))
    _run_and_evaluate(job, 1, policy)
    propose(
        job,
        config(library, images, Stage.S3, overrides={"DepthMap.downscale": 2}),
        parent=1,
    )

    started = _start(job, 2, policy)

    assert (started.start.preview, started.start.override_reason) == (1, None)


def test_the_preview_may_be_a_further_ancestor_and_a_camera_subset(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images[:2], Stage.S2))
    _run_and_evaluate(job, 1, policy)
    propose(job, config(library, images, Stage.S1), parent=1)
    propose(job, config(library, images, Stage.S3), parent=2)

    assert _start(job, 3, policy).start.preview == 1


def test_an_s2_that_is_not_yet_evaluated_does_not_count(job: Job, library, images, policy) -> None:
    propose(job, config(library, images, Stage.S2))
    _start(job, 1, policy)
    propose(job, config(library, images, Stage.S3), parent=1)

    with pytest.raises(StartRefusedError, match="S2 experiment 1 is queued, not evaluated"):
        _start(job, 2, policy)


def test_a_failed_s2_does_not_count_even_once_evaluated(job: Job, library, images, policy) -> None:
    propose(job, config(library, images, Stage.S2))
    _start(job, 1, policy)
    mark_running(job, 1, RUN)
    finish_run(
        job,
        1,
        "failed",
        RunResult(wall_clock=timedelta(minutes=1), gpu_hours=0.01),
        failure=Failure(failure_class="empty-dense-cloud", message="no points"),
    )
    record_evaluation(job, 1, Evaluation(), reason="nothing survived")
    propose(job, config(library, images, Stage.S3), parent=1)

    with pytest.raises(StartRefusedError, match="no-blind-full-run"):
        _start(job, 2, policy)


def test_an_s2_with_other_dense_settings_does_not_count(job: Job, library, images, policy) -> None:
    propose(job, config(library, images, Stage.S2))
    _run_and_evaluate(job, 1, policy)
    propose(
        job,
        config(library, images, Stage.S3, overrides={"DepthMapFilter.minNumOfConsistentCams": 2}),
        parent=1,
    )

    with pytest.raises(StartRefusedError, match="DepthMapFilter.minNumOfConsistentCams"):
        _start(job, 2, policy)


def test_an_s2_on_a_different_sparse_setup_does_not_count(library, images) -> None:
    preview = config(library, images, Stage.S2)
    full = config(library, images, Stage.S3, overrides={"FeatureExtraction.maxNbFeatures": 9})

    assert preview_differences(_record(preview), _record(full)) == (
        "'FeatureExtraction.maxNbFeatures' is None there, 9 here",
    )


def test_preview_differences_ignore_resolution_and_resource_parameters(library, images) -> None:
    preview = config(library, images[:3], Stage.S2, overrides={"DepthMap.nbGPUs": 1})
    full = config(library, images, Stage.S3, overrides={"Meshing.maxPoints": 3_000_000})

    assert preview_differences(_record(preview), _record(full)) == ()
    assert preview_differences(_record(full), _record(preview)) == ("it targets S3, not S2",)
    assert (
        "it used images this run does not"
        in preview_differences(
            _record(config(library, images, Stage.S2)),
            _record(config(library, images[:3], Stage.S3)),
        )[0]
    )


def test_a_meshroom_preview_covers_an_openmvs_full_run(library, images) -> None:
    preview = config(library, images, Stage.S2, overrides={"DepthMap.downscale": 8})
    full = config(
        library,
        images,
        Stage.S3,
        overrides={"DensifyPointCloud.resolution-level": 2},
        dense_engine="openmvs",
    )
    other_sparse = config(
        library,
        images,
        Stage.S3,
        overrides={"FeatureExtraction.describerPreset": "high"},
        dense_engine="openmvs",
    )

    assert preview_differences(_record(preview), _record(full)) == ()
    assert preview_differences(_record(preview), _record(other_sparse)) == (
        "'FeatureExtraction.describerPreset' is None there, 'high' here",
    )


def test_an_s2_of_images_whose_content_changed_does_not_count(library, images) -> None:
    preview = _record(config(library, images, Stage.S2))
    full = _record(config(library, images, Stage.S3), changed=images[1])

    assert preview_differences(preview, full) == (
        f"images whose content changed since it ran: {[str(images[1])]}",
    )


def test_re_curated_working_copies_are_caught_through_the_record(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images, Stage.S2))
    _run_and_evaluate(job, 1, policy)
    recurate(job, images[2], b"re-curated")
    propose(job, config(library, images, Stage.S3), parent=1)

    with pytest.raises(StartRefusedError, match="content changed"):
        _start(job, 2, policy)


def test_sparse_and_preview_runs_are_not_full_runs(job: Job, library, images, policy) -> None:
    propose(job, config(library, images, Stage.S1))
    propose(job, config(library, images, Stage.S2), parent=1)

    assert check_start(job, 1, estimate(), policy=policy, free_space=lambda _: PLENTY).allowed
    assert check_start(job, 2, estimate(), policy=policy, free_space=lambda _: PLENTY).allowed


# --- rule 3: disk floor (spec test 11, first half) ------------------------------------------


def test_a_start_whose_disk_estimate_breaches_the_floor_is_refused(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    cost = estimate(disk_gb=10, spread=1.5)  # 15 GB at its upper bound

    with pytest.raises(StartRefusedError, match="below the 30.0 GB floor") as excinfo:
        _start(job, 1, policy, cost=cost, free=44 * GB, override_reason="no override for disk")
    assert _refusals(excinfo) == {"disk"}
    assert _start(job, 1, policy, cost=cost, free=46 * GB).start.free_after_bytes == 31 * GB


def test_runs_in_flight_count_against_the_floor(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 9}))
    _start(job, 1, policy, cost=estimate(disk_gb=10), free=60 * GB)

    check = check_start(job, 2, estimate(disk_gb=10), policy=policy, free_space=lambda _: 59 * GB)
    assert [r.rule for r in check.refusals] == ["disk"]


def test_the_job_quota_is_enforced_at_start(job: Job, library, images, tmp_path) -> None:
    policy = StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "a" / "b",
        archive_mount=tmp_path / "a",
        job_quota=20 * GB,
    )
    propose(job, config(library, images))

    with pytest.raises(StartRefusedError, match="per-job quota"):
        _start(job, 1, policy, cost=estimate(disk_gb=10), job_bytes=10 * GB)


# --- rule 4: repeats (spec test 10) ---------------------------------------------------------


def test_re_proposing_gives_the_same_fingerprint_but_starting_it_needs_a_reason(
    job: Job, library, images, policy
) -> None:
    first = propose(job, config(library, images))
    _start(job, 1, policy)
    mark_running(job, 1, RUN)
    again = propose(job, config(library, images), change="unchanged re-run")
    assert again.fingerprint == first.fingerprint

    with pytest.raises(StartRefusedError, match=r"experiment\(s\) \[1\] already ran") as exc:
        _start(job, 2, policy)
    assert _refusals(exc) == {"repeat"}
    started = _start(job, 2, policy, rerun_reason="check SfM variance between identical runs")
    assert (started.start.repeats, started.start.rerun_reason) == (
        (1,),
        "check SfM variance between identical runs",
    )


def test_a_configuration_only_proposed_before_is_not_a_repeat(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images))

    assert _start(job, 2, policy).start.repeats == ()


# --- the check as a whole -------------------------------------------------------------------


def test_every_broken_rule_is_reported_and_nothing_is_written(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images, Stage.S3))
    _start(job, 1, policy, override_reason="testing")
    mark_running(job, 1, RUN)
    propose(job, config(library, images, Stage.S3))
    before = job.ledger.entries()

    check = check_start(
        job,
        2,
        estimate(hours=3, disk_gb=20),
        policy=policy,
        free_space=lambda _: 40 * GB,
        admission=lambda e, c: ["no GPU memory"],
    )

    assert {r.rule for r in check.refusals} == {
        "budget",
        "no-blind-full-run",
        "disk",
        "repeat",
        "admission",
    }
    assert job.ledger.entries() == before


def test_check_start_refuses_a_state_that_cannot_start(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    _start(job, 1, policy)

    with pytest.raises(ValueError, match="queued; it cannot become queued"):
        check_start(job, 1, estimate(), policy=policy, free_space=lambda _: PLENTY)


def test_an_approval_does_not_cover_runs_started_after_it(make_job, library, policy) -> None:
    job = make_job(BudgetLimits(max_gpu_hours=2.0))
    images = working_images(job)
    propose(job, config(library, images))
    propose(job, config(library, images, overrides={"FeatureExtraction.maxNbFeatures": 9}))
    _approve(job, 1, estimate(hours=2.5, spread=1.0))
    _start(job, 2, policy, cost=estimate(hours=1.9, spread=1.0))  # within budget on its own

    with pytest.raises(StartRefusedError, match="no recorded approval covers") as excinfo:
        _start(job, 1, policy, cost=estimate(hours=2.5, spread=1.0))
    assert _refusals(excinfo) == {"budget"}


def test_an_approval_does_not_cover_usage_charged_after_it(make_job, library, policy) -> None:
    job = make_job(BudgetLimits(max_gpu_hours=2.0))
    images = working_images(job)
    propose(job, config(library, images))
    _approve(job, 1, estimate(hours=2.5, spread=1.0))
    job.record_usage(gpu_hours=1.0, reason="another run ended")

    with pytest.raises(StartRefusedError, match="no recorded approval covers"):
        _start(job, 1, policy, cost=estimate(hours=2.5, spread=1.0))


def test_an_answer_to_an_older_request_is_refused(job: Job, library, images) -> None:
    propose(job, config(library, images))
    request_approval(job, 1, estimate(hours=1), reason="first ask")
    stale = start_approval(
        get_experiment(job, 1),
        decision="approved",
        source="user (elicited)",
        timestamp=job.clock(),
    )
    request_approval(job, 1, estimate(hours=3), reason="estimate grew")

    with pytest.raises(ValueError, match="latest request"):
        record_approval_decision(job, stale, reason="r")


def test_admission_problems_refuse_the_start_under_the_same_lock(
    job: Job, library, images, policy
) -> None:
    propose(job, config(library, images))
    seen = []

    def admission(experiment, cost):
        with job.paths.lock_file.open("a") as f, pytest.raises(BlockingIOError):
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen.append((experiment.id, cost))
        return ["needs 1.5 GB of GPU memory, 0.8 GB free"]

    with pytest.raises(StartRefusedError, match=r"\[admission\] needs 1.5 GB") as excinfo:
        _start(job, 1, policy, admission=admission)
    assert _refusals(excinfo) == {"admission"}
    assert seen == [(1, estimate())]
    assert _start(job, 1, policy, admission=lambda e, c: ()).state == S.QUEUED


def test_a_run_cancelled_while_queued_is_not_a_repeat(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images))
    _start(job, 1, policy)
    cancel_queued(job, 1, reason="freeing the slot")

    assert _start(job, 2, policy).start.repeats == ()


def test_queued_twins_need_a_rerun_reason(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    propose(job, config(library, images))
    _start(job, 1, policy)

    with pytest.raises(StartRefusedError, match="will run this exact") as excinfo:
        _start(job, 2, policy)
    assert _refusals(excinfo) == {"repeat"}
    assert _start(job, 2, policy, rerun_reason="variance check").start.repeats == (1,)


def test_an_approval_must_answer_a_ledgered_request(job: Job, library, images, policy) -> None:
    propose(job, config(library, images))
    request_approval(job, 1, estimate(hours=1), reason="ask")
    forged = start_approval(
        get_experiment(job, 1),
        decision="approved",
        source="user (elicited)",
        timestamp=job.clock(),
    ).model_copy(update={"projected": BudgetUsage(iterations=5, gpu_hours=40.0)})
    # Bypassing record_approval_decision's own check, as a buggy caller could.
    job._record_experiment_approval(forged, reason="r")

    with pytest.raises(StartRefusedError, match="no recorded approval covers"):
        _start(job, 1, policy, cost=estimate(hours=3))
