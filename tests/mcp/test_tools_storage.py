from pathlib import Path

import pytest
from mcp_client import McpClient
from pruning_job import build_scenario, propose, queue

from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.job import Job
from reconstruct_anything.storage.prune import plan_prune
from reconstruct_anything.storage.retention import retention


@pytest.fixture
def job(tmp_path: Path) -> Job:
    """Experiments 1-5 ran (3 failed), 4 is pinned, 6 is proposed; see `pruning_job`."""
    return build_scenario(tmp_path)


def _files(job: Job) -> list[Path]:
    return sorted(job.paths.root.rglob("*"))


def test_disk_usage_reports_the_job_retention_and_headroom(client: McpClient, job: Job) -> None:
    usage = client.ok("disk_usage", job_id=job.id)

    by_id = {e["experiment"]: e for e in usage["experiments"]}
    assert by_id[4]["retention"] == "kept" and by_id[3]["state"] == "evaluated"
    assert by_id[6]["retention"] == "active"
    assert usage["engine_cache"].endswith("KB")
    assert usage["hot_disk"]["floor"] == "1.0 GB"
    assert usage["archive"]["state"] == "unavailable"


def test_prune_is_a_dry_run_unless_asked_to_delete(client: McpClient, job: Job) -> None:
    before, entries = _files(job), len(job.ledger.entries())

    plan = client.ok("prune", job_id=job.id, reason="free some space")

    assert plan["experiments_to_prune"] == [3] and plan["refused"] is None
    assert plan["delete"] and "nothing deleted" in plan["dry_run"]
    assert _files(job) == before
    assert len(Job.open_dir(job.paths.root).ledger.entries()) == entries

    pruned = client.ok("prune", job_id=job.id, apply=True, reason="free some space")

    assert pruned["freed"] != "0 B" and pruned["problems"] == []
    reopened = Job.open_dir(job.paths.root)
    assert retention(reopened).pruned == (3,)
    last = next(e for e in reversed(reopened.ledger.entries()) if e.action == "storage.pruned")
    assert (last.actor, last.reason) == ("agent", "free some space")


def test_a_queued_experiment_is_resolved_rather_than_refusing_the_prune(
    client: McpClient, job: Job
) -> None:
    queue(job, 6, rerun_reason="the same sparse run again")
    assert "is queued" in (plan_prune(job).refused or "")

    plan = client.ok("prune", job_id=job.id, reason="free some space")

    assert plan["refused"] is None and plan["experiments_to_prune"] == [3]


def test_pin_and_unpin_are_ledgered_with_the_reason(client: McpClient, job: Job) -> None:
    assert client.ok("pin_experiment", job_id=job.id, experiment=2, reason="best so far") == (
        "pinned experiment 2"
    )

    reopened = Job.open_dir(job.paths.root)
    assert retention(reopened).pinned == (4, 2)
    last = reopened.ledger.entries()[-1]
    assert (last.action, last.actor, last.reason) == ("experiment.pinned", "agent", "best so far")
    assert "already pinned" in client.error(
        "pin_experiment", job_id=job.id, experiment=2, reason="r"
    )

    client.ok("unpin_experiment", job_id=job.id, experiment=4, reason="2 is better")
    assert retention(Job.open_dir(job.paths.root)).pinned == (2,)
    text = client.error("unpin_experiment", job_id=job.id, experiment=4, reason="r")
    assert "not pinned; pinned: 2" in text
    assert "no experiment 9; recorded experiments: 1, 2, 3, 4, 5, 6" in client.error(
        "pin_experiment", job_id=job.id, experiment=9, reason="r"
    )


def test_a_queued_copy_of_a_failed_run_keeps_the_folders_it_will_reuse(
    client: McpClient, job: Job
) -> None:
    again = propose(job, Stage.S2, {"DepthMap.downscale": 8}, parent=1)
    queue(job, again, rerun_reason="try the failed preview again")
    before = _files(job)

    plan = client.ok("prune", job_id=job.id, reason="free some space")
    pruned = client.ok("prune", job_id=job.id, apply=True, reason="free some space")

    assert plan["experiments_to_prune"] == [3] and plan["delete"] == []
    kept = {Path(k["folder"]).parent.name: k["for"] for k in plan["kept_for_others"]}
    assert again in kept["DepthMap"] and again in kept["DepthMapFilter"]
    assert pruned["refused"] is None and pruned["freed"] == "0 B"
    assert all(p.exists() for p in before if "/cache/" in str(p))
