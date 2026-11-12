"""The watch view's snapshot of a job: what it reads, how it words what the job waits on, and
that it never writes."""

import subprocess
import sys
from datetime import UTC, datetime, timedelta

import pytest
from experiment_helpers import GB, RUN, config, estimate, propose, tree_digest

from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.experiments import (
    Evaluation,
    ExperimentState,
    Failure,
    RunResult,
    finish_run,
    get_experiment,
    mark_running,
    record_approval_decision,
    record_evaluation,
    request_approval,
    start_experiment,
)
from reconstruct_anything.job import RELAYED_QUESTION, Approval, BudgetLimits
from reconstruct_anything.storage.prune import end_job
from reconstruct_anything.watch.snapshot import (
    SnapshotUnavailable,
    read_gpu,
    take_snapshot,
)

NOW = datetime(2030, 1, 1, tzinfo=UTC)


@pytest.fixture
def fresh_job(job):
    return job


def awaiting(job, library, images):
    record = propose(job, config(library, images))
    request_approval(job, record.id, estimate(hours=2), reason="ask")
    return record.id


def decide(job, experiment_id, decision):
    request = get_experiment(job, experiment_id).request
    record_approval_decision(
        job,
        Approval(
            subject=f"start experiment {experiment_id}",
            decision=decision,
            source="user (elicited)",
            timestamp=job.clock(),
            experiment=experiment_id,
            projected=request.projected,
        ),
        reason="answered",
    )


def snap(job, **kwargs):
    return take_snapshot(job.paths.root, now=kwargs.pop("now", NOW), gpu=None, **kwargs)


def test_fresh_job_has_bars_and_no_run(fresh_job):
    snapshot = snap(fresh_job)
    assert [b.name for b in snapshot.bars] == ["iterations", "wall hours", "GPU-hours"]
    assert snapshot.bars[0].limit == 10
    assert snapshot.run is None and snapshot.ended_at is None
    assert snapshot.job_id == fresh_job.id
    assert snapshot.data_path == fresh_job.record.data_path
    assert snapshot.taken_at == NOW


def test_bars_carry_recorded_usage_and_limits(make_job):
    job = make_job(BudgetLimits(max_iterations=5, max_wall_clock=timedelta(hours=8)))
    job.record_usage(iterations=2, wall_clock=timedelta(hours=1.5), gpu_hours=0.75)
    bars = {b.name: b for b in snap(job).bars}
    assert (bars["iterations"].recorded, bars["iterations"].limit) == (2, 5)
    assert (bars["wall hours"].recorded, bars["wall hours"].limit) == (1.5, 8)
    assert (bars["GPU-hours"].recorded, bars["GPU-hours"].limit) == (0.75, None)
    assert all(b.live == 0 for b in bars.values())


def test_live_run_adds_its_share_to_the_bars(running_job):
    snapshot = snap(running_job.job)
    bars = {b.name: b for b in snapshot.bars}
    assert bars["iterations"].live == 1
    assert bars["wall hours"].live > 0
    assert bars["GPU-hours"].live == pytest.approx(bars["wall hours"].live)
    assert snapshot.waiting_on is None


def test_live_run_view_carries_estimate_bounds(running_job):
    run = snap(running_job.job).run
    assert run.experiment == running_job.experiment
    assert run.stage == "S1"
    assert run.expected_seconds == pytest.approx(1800)
    assert run.upper_seconds == pytest.approx(2700)
    assert run.current_node == "FeatureExtraction_1"
    assert run.nodes_total > 0 and len(run.log_tail) <= 2
    assert run.engine_exited is False and run.elsewhere is None


def test_engine_exited_unrecorded_is_flagged(running_job):
    running_job.kill_engine()
    assert snap(running_job.job).run.engine_exited is True


def test_pending_request_is_waiting_on_the_user(fresh_job, library, images):
    experiment_id = awaiting(fresh_job, library, images)
    assert (
        snap(fresh_job).waiting_on
        == f"your answer: start experiment {experiment_id} (2.0 h expected)"
    )


def test_relayed_question_is_waiting_on_the_user(fresh_job):
    fresh_job.log_event(
        "agent",
        RELAYED_QUESTION,
        "ask",
        {"subject": "Use the second capture?", "experiment": None, "message": "Use it?"},
    )
    assert snap(fresh_job).waiting_on == "answer the agent in chat"


def test_answered_relayed_question_is_not_waiting(fresh_job):
    fresh_job.log_event(
        "agent", RELAYED_QUESTION, "ask", {"subject": "q?", "experiment": None, "message": "q?"}
    )
    fresh_job.record_approval(
        Approval(
            subject="q?",
            decision="approved",
            source="relayed by agent",
            timestamp=fresh_job.clock(),
            user_answer="yes",
        ),
        reason="relayed",
    )
    assert snap(fresh_job).waiting_on.startswith("agent: last action")


def test_approved_unstarted_is_the_agents_move(fresh_job, library, images):
    experiment_id = awaiting(fresh_job, library, images)
    decide(fresh_job, experiment_id, "approved")
    assert get_experiment(fresh_job, experiment_id).state == ExperimentState.AWAITING_APPROVAL
    assert snap(fresh_job).waiting_on == f"approved; agent to start experiment {experiment_id}"


def test_declined_request_is_not_waiting(fresh_job, library, images):
    experiment_id = awaiting(fresh_job, library, images)
    decide(fresh_job, experiment_id, "declined")
    assert snap(fresh_job).waiting_on.startswith("agent: last action")


def test_agent_idle_reports_the_last_action_and_its_age(fresh_job):
    last = fresh_job.ledger.entries()[-1]
    waiting = snap(fresh_job, now=last.timestamp + timedelta(minutes=7, seconds=20)).waiting_on
    assert waiting == f"agent: last action {last.action}, 7 min ago"


@pytest.mark.parametrize(
    ("elapsed", "age"),
    [
        (timedelta(seconds=45), "45s ago"),
        (timedelta(minutes=59, seconds=59), "59 min ago"),
        (timedelta(hours=5, minutes=30), "5 h ago"),
        (timedelta(days=14, hours=3), "14 d ago"),
        (timedelta(seconds=-30), "0s ago"),
    ],
)
def test_the_agents_idle_age_is_humanised(fresh_job, elapsed, age):
    last = fresh_job.ledger.entries()[-1]
    waiting = snap(fresh_job, now=last.timestamp + elapsed).waiting_on
    assert waiting == f"agent: last action {last.action}, {age}"


def test_experiment_lines(fresh_job, library, images):
    experiment_id = awaiting(fresh_job, library, images)
    (line,) = snap(fresh_job).experiments
    assert (line.id, line.stage, line.state) == (experiment_id, "S1", "awaiting-approval")
    assert line.wall_seconds is None and line.note == ""


def finished(job, library, images, policy, outcome, failure=None):
    record = propose(job, config(library, images))
    start_experiment(
        job,
        record.id,
        estimate(),
        policy=policy,
        reason="testing",
        free_space=lambda _: 500 * GB,
        job_bytes=0,
    )
    mark_running(job, record.id, RUN)
    result = RunResult(stage_reached=Stage.S1, wall_clock=timedelta(minutes=20), gpu_hours=0.3)
    finish_run(job, record.id, outcome, result, failure=failure)
    return record.id


def test_a_failed_experiment_line_names_its_failure_class(fresh_job, library, images, policy):
    failure = Failure(failure_class="out-of-gpu-memory", message="oom")
    finished(fresh_job, library, images, policy, "failed", failure)
    (line,) = snap(fresh_job).experiments
    assert (line.state, line.note, line.wall_seconds) == ("failed", "out-of-gpu-memory", 1200.0)


def test_an_evaluated_experiment_line_leads_with_its_first_metric(
    fresh_job, library, images, policy
):
    experiment_id = finished(fresh_job, library, images, policy, "succeeded")
    record_evaluation(
        fresh_job,
        experiment_id,
        Evaluation(metrics={"cameras_registered_share": 0.95}),
        reason="done",
    )
    (line,) = snap(fresh_job).experiments
    assert (line.state, line.note) == ("evaluated", "cameras_registered_share 0.95")


def test_ended_job_has_ended_at(fresh_job):
    end_job(fresh_job, best=None, outcome="satisfied", reason="done")
    ended = [e for e in fresh_job.ledger.entries() if e.action == "job.ended"][0]
    assert snap(fresh_job).ended_at == ended.timestamp


def test_job_file_mid_replace_is_unavailable(fresh_job):
    fresh_job.paths.job_file.write_text("")
    with pytest.raises(SnapshotUnavailable):
        snap(fresh_job)


def test_torn_ledger_is_unavailable(fresh_job):
    with fresh_job.paths.ledger_file.open("a") as f:
        f.write('{"seq": ')
    with pytest.raises(SnapshotUnavailable):
        snap(fresh_job)


def test_a_missing_job_is_unavailable(tmp_path):
    with pytest.raises(SnapshotUnavailable):
        take_snapshot(tmp_path / "nope", now=NOW, gpu=None)


def test_snapshot_writes_nothing(running_job):
    before = tree_digest(running_job.job.paths.root)
    snap(running_job.job)
    assert tree_digest(running_job.job.paths.root) == before


def test_read_gpu_without_nvidia_smi_is_none(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert read_gpu() is None


def test_read_gpu_parses_nvidia_smi(monkeypatch, tmp_path):
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho '87, 4096, 24576'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    gpu = read_gpu()
    assert (gpu.utilisation_pct, gpu.vram_used_bytes, gpu.vram_total_bytes) == (
        87,
        4096 * 2**20,
        24576 * 2**20,
    )


def test_read_gpu_with_garbled_output_is_none(monkeypatch, tmp_path):
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'No devices'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert read_gpu() is None


def test_an_unexpected_error_propagates(fresh_job, monkeypatch):
    def broken(job):
        raise RuntimeError("bug")

    monkeypatch.setattr("reconstruct_anything.watch.snapshot.list_experiments", broken)
    with pytest.raises(RuntimeError):
        snap(fresh_job)


def test_a_subjectless_decision_does_not_answer_a_subjectless_question(fresh_job):
    fresh_job.log_event("agent", RELAYED_QUESTION, "ask", {"experiment": None, "message": "q?"})
    fresh_job.log_event("user", "approval.recorded", "odd", {"decision": "approved"})
    assert snap(fresh_job).waiting_on == "answer the agent in chat"


def test_the_viewer_does_not_import_the_mcp_package():
    code = (
        "import sys, reconstruct_anything.watch.snapshot;"
        "sys.exit(any(m == 'reconstruct_anything.mcp' or m.startswith('reconstruct_anything.mcp.')"
        " for m in sys.modules))"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
