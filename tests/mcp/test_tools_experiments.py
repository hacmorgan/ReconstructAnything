from pathlib import Path

import pytest
from mcp_client import McpClient
from runs import FakeRunner

from reconstruct_anything.experiments import ExperimentState, get_experiment
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, build_server
from reconstruct_anything.storage.prune import end_job

HYPOTHESIS = {"change": "baseline", "expectation": "every camera registers"}


@pytest.fixture
def services(engine_services: Services) -> Services:
    return engine_services


@pytest.fixture
def fake(services: Services) -> FakeRunner:
    return services.experiments.runner  # type: ignore[return-value]


def _propose(client: McpClient, job_id: str, stage: str = "S1", **options) -> int:
    proposed = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage=stage,
        reason="next step",
        **{
            **HYPOTHESIS,
            **options,
        },
    )
    return proposed["experiment"]


def _job(jobs_root: Path, job_id: str) -> Job:
    return Job.open(jobs_root, job_id)


def test_start_returns_at_once_and_wait_reports_the_end(
    client: McpClient, job_id: str, jobs_root: Path, fake: FakeRunner
) -> None:
    experiment = _propose(client, job_id)

    started = client.ok(
        "start_experiment", job_id=job_id, experiment=experiment, reason="sparse first"
    )

    assert started["state"] == "running" and started["progress"]["current_node"]
    assert "wait_for_experiment" in started["next"]
    assert started["estimate_hours"]["upper"] > 0
    job = _job(jobs_root, job_id)
    assert get_experiment(job, experiment).state == ExperimentState.RUNNING
    queued = [e for e in job.ledger.entries() if e.details.get("to") == "queued"]
    assert [(e.actor, e.reason) for e in queued] == [("agent", "sparse first")]

    status = client.ok("get_experiment_status", job_id=job_id, experiment=experiment)
    assert status["state"] == "running" and status["finished"] is False

    waited = client.ok(
        "wait_for_experiment", job_id=job_id, experiment=experiment, timeout_seconds=5
    )
    assert waited["state"] == "succeeded" and waited["finished"] is True
    assert "get_evidence" in waited["next"]
    assert len(fake.waits) == 1 and fake.waits[0] == pytest.approx(5, abs=0.5)


def test_wait_has_a_bounded_timeout(client: McpClient, job_id: str) -> None:
    experiment = _propose(client, job_id)
    client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")

    text = client.error(
        "wait_for_experiment", job_id=job_id, experiment=experiment, timeout_seconds=3600
    )

    assert "timeout_seconds" in text and "600" in text


def test_a_run_still_going_says_to_wait_again(
    client: McpClient, job_id: str, fake: FakeRunner
) -> None:
    experiment = _propose(client, job_id)
    fake.outcomes[experiment] = "running"
    client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")

    waited = client.ok(
        "wait_for_experiment", job_id=job_id, experiment=experiment, timeout_seconds=0
    )

    assert waited["finished"] is False and "wait_for_experiment again" in waited["next"]


def test_a_failed_run_reports_its_class_and_suggested_remedies(
    client: McpClient, job_id: str, fake: FakeRunner
) -> None:
    experiment = _propose(client, job_id)
    fake.outcomes[experiment] = "failed"
    client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")

    waited = client.ok("wait_for_experiment", job_id=job_id, experiment=experiment)

    assert waited["state"] == "failed"
    assert waited["failure"]["failure_class"] == "out-of-gpu-memory"
    assert waited["failure"]["remedies"] == ["suggestion: raise DepthMap.downscale"]


def test_start_enforces_the_hard_rules(client: McpClient, make_job, jobs_root: Path) -> None:
    job_id = make_job(max_gpu_hours=0.0)
    sparse = _propose(client, job_id)

    over = client.error("start_experiment", job_id=job_id, experiment=sparse, reason="r")
    assert "[budget]" in over and "Request approval" in over

    full = _propose(client, job_id, stage="S3")
    blind = client.error("start_experiment", job_id=job_id, experiment=full, reason="r")
    assert "[no-blind-full-run]" in blind and "override reason" in blind
    job = _job(jobs_root, job_id)
    assert {get_experiment(job, e).state for e in (sparse, full)} == {ExperimentState.PROPOSED}


def test_a_repeat_needs_a_rerun_reason(client: McpClient, job_id: str, jobs_root: Path) -> None:
    first = _propose(client, job_id)
    client.ok("start_experiment", job_id=job_id, experiment=first, reason="r")
    client.ok("wait_for_experiment", job_id=job_id, experiment=first)
    again = _propose(client, job_id)

    text = client.error("start_experiment", job_id=job_id, experiment=again, reason="r")
    assert "[repeat]" in text and "rerun reason" in text

    started = client.ok(
        "start_experiment",
        job_id=job_id,
        experiment=again,
        reason="r",
        rerun_reason="is SfM stable on this capture?",
    )
    assert started["repeats"] == [first]
    start = get_experiment(_job(jobs_root, job_id), again).start
    assert start is not None and start.rerun_reason == "is SfM stable on this capture?"


def test_rerun_from_record_proposes_the_same_configuration_again(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    first = _propose(client, job_id)
    client.ok("start_experiment", job_id=job_id, experiment=first, reason="r")
    client.ok("wait_for_experiment", job_id=job_id, experiment=first)

    rerun = client.ok(
        "rerun_from_record", job_id=job_id, experiment=first, reason="its outputs were pruned"
    )

    assert rerun["rerun_of"] == first and rerun["ran"] is False
    assert any("needs a rerun reason" in n for n in rerun["notes"])
    job = _job(jobs_root, job_id)
    new = get_experiment(job, rerun["experiment"])
    assert new.record.fingerprint == get_experiment(job, first).record.fingerprint
    assert new.record.hypothesis.change.startswith(f"re-run of experiment {first}")
    assert job.ledger.entries()[-1].reason == "its outputs were pruned"
    # The re-run is estimated afresh: every node of the original is cached now.
    assert new.record.estimate != get_experiment(job, first).record.estimate
    assert new.record.estimate.time_seconds.upper == 0


def test_no_rerun_after_the_job_ended(client: McpClient, job_id: str, jobs_root: Path) -> None:
    first = _propose(client, job_id)
    client.ok("start_experiment", job_id=job_id, experiment=first, reason="r")
    client.ok("wait_for_experiment", job_id=job_id, experiment=first)
    end_job(_job(jobs_root, job_id), best=first, outcome="satisfied", reason="done")

    text = client.error("rerun_from_record", job_id=job_id, experiment=first, reason="r")

    assert "ended" in text and "cannot re-run experiment" in text


def test_cancel_stops_a_run_and_a_proposal_is_withdrawn_instead(
    client: McpClient, job_id: str, jobs_root: Path, fake: FakeRunner
) -> None:
    running = _propose(client, job_id)
    fake.outcomes[running] = "running"
    client.ok("start_experiment", job_id=job_id, experiment=running, reason="r")
    proposed = _propose(client, job_id, stage="S2", parent=running)

    cancelled = client.ok(
        "cancel_experiment", job_id=job_id, experiment=running, reason="wrong selection"
    )
    assert cancelled["state"] == "cancelled"

    text = client.error("cancel_experiment", job_id=job_id, experiment=proposed, reason="r")
    assert "is proposed" in text and "withdraw_experiment" in text
    withdrawn = client.ok(
        "withdraw_experiment", job_id=job_id, experiment=proposed, reason="not needed"
    )
    assert withdrawn["state"] == "withdrawn"
    job = _job(jobs_root, job_id)
    assert get_experiment(job, proposed).steps[-1].reason == "not needed"


def test_list_shows_the_lineage_and_describe_the_whole_experiment(
    client: McpClient, job_id: str
) -> None:
    root = _propose(client, job_id)
    client.ok("start_experiment", job_id=job_id, experiment=root, reason="r")
    client.ok("wait_for_experiment", job_id=job_id, experiment=root)
    child = _propose(
        client,
        job_id,
        stage="S2",
        parent=root,
        overrides=[{"path": "DepthMap.downscale", "value": 4, "reason": "a quick preview"}],
    )

    listed = client.ok("list_experiments", job_id=job_id)
    (node,) = listed["lineage"]
    assert (node["experiment"], node["state"], node["change"]) == (root, "succeeded", "baseline")
    assert [c["experiment"] for c in node["children"]] == [child]

    described = client.ok("describe_experiment", job_id=job_id, experiment=root)
    assert described["start"]["estimate_upper_hours"] > 0
    assert described["result"]["gpu_hours"] == pytest.approx(0.03)
    assert [s["to"] for s in described["steps"]] == ["queued", "running", "succeeded"]
    child_described = client.ok("describe_experiment", job_id=job_id, experiment=child)
    assert "DepthMap.downscale" in child_described["changes"]
    assert child_described["parent"] == root

    missing = client.error("describe_experiment", job_id=job_id, experiment=9)
    assert "no experiment 9" in missing


def test_tools_work_in_both_protocol_generations(services: Services, job_id: str) -> None:
    legacy = McpClient(build_server(services), mode="legacy")

    listed = legacy.ok("list_experiments", job_id=job_id)

    assert listed == {"job": job_id, "lineage": []}


def test_a_write_by_another_tool_during_a_wait_does_not_lose_the_runs_end(
    client: McpClient, job_id: str, jobs_root: Path, fake: FakeRunner
) -> None:
    experiment = _propose(client, job_id)
    client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")
    fake.interrupted.add(experiment)

    waited = client.ok("wait_for_experiment", job_id=job_id, experiment=experiment)

    assert waited["state"] == "succeeded"
    assert len(fake.waits) == 2
    assert get_experiment(_job(jobs_root, job_id), experiment).state == ExperimentState.SUCCEEDED
