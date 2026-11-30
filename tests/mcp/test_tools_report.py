from pathlib import Path

import numpy as np
import pytest
from mcp_client import McpClient, images_of, parsed, text_of
from runs import FakeRunner
from tuning_manifest import make_manifest

from reconstruct_anything.deliverables import DELIVERABLES, check_deliverables, latest_deliverables
from reconstruct_anything.evaluation.dense_cloud import FusedOutput, write_ply
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, tools_evaluation, tools_report
from reconstruct_anything.storage.policy import check_disk
from reconstruct_anything.storage.retention import retention
from reconstruct_anything.tuning.commit import record_commit

HYPOTHESIS = {"change": "baseline", "expectation": "the object is reconstructed"}
FEATURES = {"path": "FeatureExtraction.maxNbFeatures", "value": 5000, "reason": "r"}
REPORT = {
    "summary": "The preview holds the box; nothing better came.",
    "capture_advice": ["Shoot the far side as well."],
    "open_issues": ["The underside is missing."],
}


@pytest.fixture
def services(engine_services: Services) -> Services:
    return engine_services


@pytest.fixture
def job_id(make_job) -> str:
    return make_job(image_budget=20)


@pytest.fixture
def fused(monkeypatch, fake_scene):
    """Meshroom dense runs fuse to the scene's points, each in its colour."""

    def fuse(run_dir: Path, **_) -> FusedOutput:
        path = run_dir / "evaluation" / "fused_dense_cloud-test.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        points = fake_scene.points
        write_ply(path, points, np.full((len(points), 3), 180, np.uint8))
        return FusedOutput(path, len(points), 0.01, 3, reused=False)

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)


def _ran(client: McpClient, job_id: str, stage: str = "S1", **options) -> int:
    experiment = client.ok(
        "propose_experiment", job_id=job_id, stage=stage, reason="next", **HYPOTHESIS, **options
    )["experiment"]
    client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")
    assert client.ok("wait_for_experiment", job_id=job_id, experiment=experiment)["finished"]
    return experiment


def _framed(client: McpClient, job_id: str) -> tuple[int, int]:
    """An S1 with an accepted frame, and an S2 preview of it with its evidence collected."""
    sparse = _ran(client, job_id)
    client.ok("propose_object_frame", job_id=job_id, experiment=sparse, reason="frame it")
    client.ok("accept_object_frame", job_id=job_id, version=1, reason="it holds the object")
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    client.ok("get_evidence", job_id=job_id, experiment=preview, reason="numbers")
    return sparse, preview


def test_cutting_deliverables_records_them_and_shows_one_sheet(
    client: McpClient, job_id: str, jobs_root: Path, fused
) -> None:
    _, preview = _framed(client, job_id)
    used_before = Job.open(jobs_root, job_id).record.budget.usage.images

    result = client.call(
        "cut_deliverables", job_id=job_id, experiments=[preview], reason="the user wants it"
    )

    assert not result.is_error, text_of(result)
    assert len(images_of(result)) == 1
    details = parsed(text_of(result))
    assert details["images_used"] == used_before + 1
    assert details["version"] == 1 and details["folder"] == "deliverables/1"
    (deliverable,) = details["deliverables"]
    assert deliverable["label"] == "object" and deliverable["targets"] == ["object"]
    assert deliverable["method"] == "box"
    (cloud,) = deliverable["files"]
    assert cloud["from"] == f"experiment {preview} fused_dense_cloud (meshroom)"
    assert cloud["points"] > 0 and cloud["top_above_floor"] > 0
    # The fake run's mesh is a box larger than the frame: none of its faces is inside.
    assert deliverable["notes"] == [f"mesh-meshroom-e{preview}: no faces inside the cut"]
    job = Job.open(jobs_root, job_id)
    recorded = latest_deliverables(job)
    assert recorded is not None and {s.experiment for s in recorded.sources} == {preview}
    assert {s.artefact.role for s in recorded.sources} == {"fused_dense_cloud", "mesh"}
    actions = [e.action for e in job.ledger.entries()[-2:]]
    assert actions == ["deliverables.recorded", "usage.recorded"]


def test_deliverables_need_the_frames_solve_and_outputs(
    client: McpClient, job_id: str, fused
) -> None:
    sparse, preview = _framed(client, job_id)
    other = _ran(client, job_id, overrides=[FEATURES])

    text = client.error("cut_deliverables", job_id=job_id, experiments=[other], reason="r")
    assert f"experiment {other} is of another solve than object frame 1" in text
    text = client.error("cut_deliverables", job_id=job_id, experiments=[sparse], reason="r")
    assert f"experiment {sparse} has none of" in text
    text = client.error(
        "cut_deliverables", job_id=job_id, experiments=[preview], targets=["object", 9], reason="r"
    )
    assert "targets [9] are not in object frame 1; its targets: object" in text


def test_a_cut_follows_a_tuning_commit_with_its_distance(
    client: McpClient, job_id: str, jobs_root: Path, fused
) -> None:
    _, preview = _framed(client, job_id)
    commit = record_commit(
        Job.open(jobs_root, job_id),
        make_manifest(("cloud-distance",), n=preview),
        {"cloud-distance": 0.05},
        None,
    )

    done = client.ok(
        "cut_deliverables",
        job_id=job_id,
        experiments=[preview],
        tuning_commit=commit.seq,
        reason=f"tuning commit #{commit.seq}",
        show=False,
    )

    assert done["tuning_commit"] == commit.seq and done["max_cloud_distance"] == 0.05
    recorded = latest_deliverables(Job.open(jobs_root, job_id))
    assert recorded is not None and recorded.tuning_commit == commit.seq
    (mesh,) = [s for s in recorded.sources if s.artefact.role == "mesh"]
    assert mesh.reference is not None and mesh.reference.role == "fused_dense_cloud"


def test_a_cut_refuses_a_sequence_number_that_is_not_a_commit(
    client: McpClient, job_id: str, jobs_root: Path, fused
) -> None:
    _, preview = _framed(client, job_id)
    commit = record_commit(
        Job.open(jobs_root, job_id), make_manifest(("max-sim",), n=preview), {"max-sim": 0.3}, None
    )

    text = client.error(
        "cut_deliverables", job_id=job_id, experiments=[preview], tuning_commit=1, reason="r"
    )

    assert "#1 is not a tuning commit" in text and f"#{commit.seq}" in text
    assert latest_deliverables(Job.open(jobs_root, job_id)) is None


@pytest.fixture
def fused_by_max_sim(monkeypatch, fake_scene) -> list[float | None]:
    """Fusing with a max_sim leaves one point, so a mesh measured against it loses faces."""
    asked: list[float | None] = []

    def fuse(run_dir: Path, *, max_sim: float | None = None, **_) -> FusedOutput:
        asked.append(max_sim)
        path = run_dir / "evaluation" / f"fused_dense_cloud-{max_sim}.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        points = fake_scene.points if max_sim is None else fake_scene.points[:1]
        write_ply(path, points, np.full((len(points), 3), 180, np.uint8))
        return FusedOutput(path, len(points), 0.01, 3, reused=False)

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)
    return asked


def _commit(jobs_root: Path, job_id: str, knob: str, value: float, experiment: int) -> int:
    stopping_point = "mesh" if knob == "cloud-distance" else "dense-cloud"
    manifest = make_manifest((knob,), stopping_point=stopping_point, n=experiment)
    return record_commit(Job.open(jobs_root, job_id), manifest, {knob: value}, None).seq


def test_a_meshroom_mesh_is_cut_against_the_committed_max_sim_cloud(
    client: McpClient, job_id: str, jobs_root: Path, fused_by_max_sim
) -> None:
    _, preview = _framed(client, job_id)
    _commit(jobs_root, job_id, "max-sim", 0.3, preview)
    cut = _commit(jobs_root, job_id, "cloud-distance", 0.05, preview)

    done = client.ok(
        "cut_deliverables",
        job_id=job_id,
        experiments=[preview],
        tuning_commit=cut,
        reason="r",
        show=False,
    )

    recorded = latest_deliverables(Job.open(jobs_root, job_id))
    assert recorded is not None
    (mesh,) = [s for s in recorded.sources if s.artefact.role == "mesh"]
    assert mesh.reference is not None and mesh.reference.path.endswith("cloud-0.3.ply")
    dropped = [n for n in done["notes"] if "faces farther than 0.05" in n]
    assert dropped and not dropped[0].startswith("mesh-meshroom-e1: 0 of")
    assert any("max_sim 0.3" in n for n in done["notes"])


def test_a_cut_takes_max_sim_from_the_commit_it_follows(
    client: McpClient, job_id: str, jobs_root: Path, fused_by_max_sim
) -> None:
    _, preview = _framed(client, job_id)
    named = _commit(jobs_root, job_id, "max-sim", 0.3, preview)
    later = _commit(jobs_root, job_id, "max-sim", 0.6, preview)

    client.ok(
        "cut_deliverables",
        job_id=job_id,
        experiments=[preview],
        roles=["fused_dense_cloud"],
        tuning_commit=named,
        reason="r",
        show=False,
    )

    recorded = latest_deliverables(Job.open(jobs_root, job_id))
    assert recorded is not None and later > named
    (cloud,) = recorded.sources
    assert cloud.artefact.path.endswith("cloud-0.3.ply")


def test_a_cut_refuses_a_commit_of_another_experiment(
    client: McpClient, job_id: str, jobs_root: Path, fused
) -> None:
    sparse, preview = _framed(client, job_id)
    other = _commit(jobs_root, job_id, "cloud-distance", 0.05, sparse)

    text = client.error(
        "cut_deliverables", job_id=job_id, experiments=[preview], tuning_commit=other, reason="r"
    )

    assert f"#{other}" in text and f"experiment {sparse}" in text and f"[{preview}]" in text
    assert latest_deliverables(Job.open(jobs_root, job_id)) is None


def test_a_commit_without_a_cut_value_says_no_filter_was_applied(
    client: McpClient, job_id: str, jobs_root: Path, fused
) -> None:
    _, preview = _framed(client, job_id)
    seq = _commit(jobs_root, job_id, "max-sim", 0.3, preview)

    done = client.ok(
        "cut_deliverables",
        job_id=job_id,
        experiments=[preview],
        tuning_commit=seq,
        reason="r",
        show=False,
    )

    assert done["tuning_commit"] == seq and done["max_cloud_distance"] is None
    assert f"commit #{seq} sets no cut value; no face filter applied" in done["notes"]


def test_a_distance_with_no_mesh_cut_says_it_filtered_nothing(
    client: McpClient, job_id: str, fused
) -> None:
    _, preview = _framed(client, job_id)

    done = client.ok(
        "cut_deliverables",
        job_id=job_id,
        experiments=[preview],
        roles=["fused_dense_cloud"],
        max_cloud_distance=0.05,
        reason="r",
        show=False,
    )

    assert any("max_cloud_distance 0.05 filtered nothing" in n for n in done["notes"])


def test_a_draft_report_is_written_and_readable_as_a_resource(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    written = client.ok("write_report", job_id=job_id, reason="show the user", **REPORT)

    assert written["resource"] == f"jobs://{job_id}/report"
    text = client.read(f"jobs://{job_id}/report")
    assert text.startswith(f"# Reconstruction report: {job_id}")
    assert "not ended; this is a draft" in text and REPORT["summary"] in text


def test_ending_the_job_prunes_and_writes_the_final_report(
    client: McpClient, job_id: str, jobs_root: Path, services, fused
) -> None:
    sparse, preview = _framed(client, job_id)
    fake: FakeRunner = services.experiments.runner  # type: ignore[assignment]
    failed = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S2",
        parent=sparse,
        reason="r",
        **HYPOTHESIS,
        overrides=[{"path": "DepthMap.downscale", "value": 8, "reason": "r"}],
    )["experiment"]
    fake.outcomes[failed] = "failed"
    client.ok("start_experiment", job_id=job_id, experiment=failed, reason="r")
    client.ok("wait_for_experiment", job_id=job_id, experiment=failed)
    client.ok("cut_deliverables", job_id=job_id, experiments=[preview], reason="r", show=False)

    ended = client.ok(
        "end_job",
        job_id=job_id,
        reason="the preview is as good as it gets",
        outcome="capture-limited",
        best=preview,
        experiment_notes={str(failed): "ran out of memory at downscale 8"},
        **REPORT,
    )

    assert ended["ended"] is True and ended["best"] == preview
    assert ended["auto_prune_refused"] is None
    assert failed in ended["auto_prune"]["experiments_to_prune"]
    job = Job.open(jobs_root, job_id)
    assert retention(job).best == preview and failed in retention(job).pruned
    assert [e.action for e in job.ledger.entries()[-3:]] == [
        "job.ended",
        "storage.pruned",
        "report.written",
    ]
    report = client.read(f"jobs://{job_id}/report")
    assert "Capture-limited" in report and f"**Best experiment**: {preview}" in report
    assert "ran out of memory at downscale 8" in report
    assert "### object" in report and "Shoot the far side" in report
    # Cut files are copies: the prune leaves them.
    recorded = latest_deliverables(job)
    assert recorded is not None
    assert all(f.problem(job) is None for d in recorded.deliverables for f in d.files)

    again = client.error(
        "end_job", job_id=job_id, reason="r", outcome="plateau", best=preview, summary="s"
    )
    assert "already ended" in again


def test_ending_is_refused_while_a_run_is_in_flight(
    client: McpClient, job_id: str, services
) -> None:
    fake: FakeRunner = services.experiments.runner  # type: ignore[assignment]
    experiment = client.ok(
        "propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS
    )["experiment"]
    fake.outcomes[experiment] = "running"
    client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")

    text = client.error(
        "end_job", job_id=job_id, reason="r", outcome="plateau", best=None, summary="s"
    )
    assert "queued or running" in text


def test_bad_report_content_is_refused_before_the_job_ends(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    text = client.error(
        "end_job",
        job_id=job_id,
        reason="r",
        outcome="plateau",
        best=None,
        summary="s",
        experiment_notes={"9": "no such experiment"},
    )

    assert "notes on experiments [9]" in text
    assert retention(Job.open(jobs_root, job_id)).ended is None


def test_a_report_that_fails_after_the_end_can_be_written_later(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch, caplog
) -> None:
    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(tools_report, "write_report", broken)
    ended = client.ok(
        "end_job", job_id=job_id, reason="r", outcome="plateau", best=None, summary="s"
    )
    monkeypatch.undo()

    assert ended["ended"] is True and "OSError: disk full" in ended["report_error"]
    assert any(r.exc_info for r in caplog.records if "report after ending" in r.getMessage())
    assert retention(Job.open(jobs_root, job_id)).ended is not None
    client.ok("write_report", job_id=job_id, reason="the end's report failed", **REPORT)
    report = client.read(f"jobs://{job_id}/report")
    assert "**Outcome**: Plateau" in report


def test_superseded_deliverables_are_pruned_keeping_the_latest_and_the_reported(
    client: McpClient, job_id: str, jobs_root: Path, fused
) -> None:
    _, preview = _framed(client, job_id)

    def cut() -> int:
        return client.ok(
            "cut_deliverables", job_id=job_id, experiments=[preview], reason="r", show=False
        )["version"]

    first, second = cut(), cut()
    client.ok("write_report", job_id=job_id, reason="draft", **REPORT)
    third = cut()

    dry = client.ok("prune_deliverables", job_id=job_id, reason="free space")
    assert dry["versions"] == [first] and dry["kept"] == [second, third]
    assert (jobs_root / job_id / "deliverables" / str(first)).is_dir()
    done = client.ok("prune_deliverables", job_id=job_id, reason="free space", apply=True)
    assert done["versions"] == [first]

    job = Job.open(jobs_root, job_id)
    assert not (job.paths.root / "deliverables" / str(first)).exists()
    assert (job.paths.root / "deliverables" / str(second)).is_dir()
    (problem,) = check_deliverables(job, DELIVERABLES.load(job, first))
    assert problem.startswith(f"deliverables {first} were pruned on")
    again = client.ok("prune_deliverables", job_id=job_id, reason="r", apply=True)
    assert again["versions"] == []


def test_a_cut_that_could_break_the_disk_floor_is_refused(
    client: McpClient, job_id: str, services, fused, monkeypatch
) -> None:
    _, preview = _framed(client, job_id)
    monkeypatch.setattr(
        "reconstruct_anything.deliverables.check_disk",
        lambda policy, estimated, **_: check_disk(policy, estimated, free_space=lambda _: 0),
    )

    text = client.error("cut_deliverables", job_id=job_id, experiments=[preview], reason="r")

    assert "may write up to" in text and "below the" in text and "prune_deliverables" in text
