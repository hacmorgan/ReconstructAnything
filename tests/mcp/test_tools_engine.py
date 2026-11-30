from pathlib import Path

import pytest
from mcp_client import McpClient
from pruning_job import queue
from synthetic_scene import synthetic_scene
from tuning_manifest import make_manifest

from reconstruct_anything.evaluation.object_frame import (
    CameraRays,
    ObjectFrame,
    SfmIdentity,
    accept_object_frame,
    derive_object_frame,
    record_object_frame,
)
from reconstruct_anything.evaluation.outputs import SFM_JSON_NODE
from reconstruct_anything.experiments import ExperimentState, get_experiment
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services
from reconstruct_anything.tuning.commit import record_commit

HYPOTHESIS = {"change": "baseline", "expectation": "every camera registers"}


def test_search_finds_parameters_by_keyword_and_by_exact_path(client: McpClient) -> None:
    found = client.ok("search_catalogue", query="depth map downscale")
    assert found["engine"] == "meshroom"
    assert "DepthMap.downscale" in [r["path"] for r in found["results"]]

    exact = client.ok("search_catalogue", query="DepthMap.downscale")["exact"]
    assert exact["path"] == "DepthMap.downscale" and exact["settable"] is True
    assert exact["default"] is not None and exact["description"]


def test_an_unknown_name_returns_its_nearest_valid_matches(client: McpClient) -> None:
    near = client.ok("search_catalogue", query="DepthMap.downscal")
    assert "Did you mean" in near["not_found"] and "DepthMap.downscale" in near["not_found"]

    node = client.error("search_catalogue", query="downscale", node="DepthMapp")
    assert "Unknown node 'DepthMapp'" in node and "DepthMap" in node

    nothing = client.error("search_catalogue", query="zzqqxx")
    assert "matches 'zzqqxx'" in nothing and "DepthMapFilter" in nothing


def test_search_covers_the_openmvs_dense_tools(client: McpClient) -> None:
    found = client.ok("search_catalogue", query="resolution level", engine="openmvs")
    assert "DensifyPointCloud.resolution-level" in [r["path"] for r in found["results"]]

    text = client.error("search_catalogue", query="x", engine="openmvs", node="Densify")
    assert "not an OpenMVS tool" in text and "DensifyPointCloud" in text


def test_recipes_are_listed_filtered_and_described(client: McpClient, library) -> None:
    listed = client.ok("list_recipes")
    assert [r["id"] for r in listed["recipes"]] == [r.id for r in library.all()]

    thin = client.ok("list_recipes", traits=["thin-structures"])["recipes"]
    assert thin and all("thin-structures" in r["targets"] for r in thin)
    assert "valid traits" in client.error("list_recipes", traits=["wobbly"])

    recipe = library.all()[0]
    described = client.ok("describe_recipe", recipe_id=recipe.id)
    assert described["id"] == recipe.id and described["changes"] == [
        c.model_dump(mode="json") for c in recipe.changes
    ]
    missing = client.error("describe_recipe", recipe_id=recipe.id + "x")
    assert "Unknown recipe" in missing and recipe.id in missing


def test_propose_records_and_estimates_but_never_runs(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    proposed = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S1",
        reason="start with the sparse stage",
        **HYPOTHESIS,
    )

    assert proposed["experiment"] == 1 and proposed["ran"] is False
    assert proposed["invalidated_stages"] == ["S1"]
    assert proposed["estimate"]["nodes"] and proposed["estimate"]["seconds"]["upper"] > 0
    assert proposed["notes"] == []
    job = Job.open(jobs_root, job_id)
    assert get_experiment(job, 1).state == ExperimentState.PROPOSED
    assert not (job.paths.experiments_dir / "1").exists()
    last = job.ledger.entries()[-1]
    assert (last.action, last.actor, last.reason) == (
        "experiment.proposed",
        "agent",
        "start with the sparse stage",
    )


def test_propose_experiment_records_tuning_commit(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    commit = record_commit(
        Job.open(jobs_root, job_id), make_manifest(("max-sim",)), {"max-sim": 0.3}, None
    )

    proposed = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S1",
        tuning_commit=commit.seq,
        reason=f"tuning commit #{commit.seq}",
        **HYPOTHESIS,
    )

    record = get_experiment(Job.open(jobs_root, job_id), proposed["experiment"]).record
    assert record.tuning_commit == commit.seq


def test_propose_experiment_refuses_a_non_commit_seq(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    job = Job.open(jobs_root, job_id)
    text = client.error(
        "propose_experiment", job_id=job_id, stage="S1", tuning_commit=1, reason="r", **HYPOTHESIS
    )
    assert "#1 is not in this job: it has no tuning commits" in text

    first = record_commit(job, make_manifest(("max-sim",)), {"max-sim": 0.3}, None)
    second = record_commit(job, make_manifest(("max-sim",)), {"max-sim": 0.2}, None)
    text = client.error(
        "propose_experiment", job_id=job_id, stage="S1", tuning_commit=1, reason="r", **HYPOTHESIS
    )
    assert f"its latest are #{second.seq}, #{first.seq}" in text
    assert not any(e.action == "experiment.proposed" for e in job.ledger.entries())


def test_a_child_lists_the_stages_it_reruns_and_a_repeat_is_flagged(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)

    child = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S2",
        parent=1,
        overrides=[
            {"path": "DepthMapFilter.minNumOfConsistentCams", "value": 2, "reason": "thin legs"}
        ],
        reason="does a preview keep the legs?",
        change="keep weakly seen parts",
        expectation="the legs survive filtering",
    )
    assert child["parent"] == 1 and child["invalidated_stages"] == ["S2"]
    assert "DepthMapFilter.minNumOfConsistentCams" in child["changes"]

    unrun = client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)
    assert unrun["notes"] == []  # experiment 1 never ran, so this is not yet a repeat

    queue(Job.open(jobs_root, job_id), 1)
    again = client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)
    assert any("same configuration as experiment(s) 1" in n for n in again["notes"])
    assert str(unrun["experiment"]) not in " ".join(again["notes"])


def test_an_invalid_configuration_is_refused_with_alternatives_and_nothing_recorded(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    before = len(Job.open(jobs_root, job_id).ledger.entries())

    text = client.error(
        "propose_experiment",
        job_id=job_id,
        stage="S2",
        overrides=[{"path": "DepthMap.downscal", "value": 4, "reason": "faster"}],
        reason="r",
        **HYPOTHESIS,
    )
    assert "DepthMap.downscale" in text

    text = client.error(
        "propose_experiment", job_id=job_id, stage="S1", recipes=["thin"], reason="r", **HYPOTHESIS
    )
    assert "Unknown recipe 'thin'" in text and "thin-structures" in text

    text = client.error(
        "propose_experiment", job_id=job_id, stage="S2", mask_set=2, reason="r", **HYPOTHESIS
    )
    assert "no mask set 2; recorded mask sets: none" in text

    text = client.error(
        "propose_experiment", job_id=job_id, stage="S1", selection="sharp", reason="r", **HYPOTHESIS
    )
    assert "sharp" in text
    assert len(Job.open(jobs_root, job_id).ledger.entries()) == before


def test_an_estimate_beyond_the_hard_limits_says_an_approval_is_needed(
    client: McpClient, make_job
) -> None:
    job_id = make_job(max_gpu_hours=0.0, ask_threshold_hours=0.0)

    proposed = client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)

    notes = " ".join(proposed["notes"])
    assert "exceeds the remaining gpu_hours" in notes and "recorded approval" in notes
    assert "suggestion: the upper estimate" in notes


def test_the_budget_note_counts_runs_already_queued(
    client: McpClient, make_job, jobs_root: Path
) -> None:
    job_id = make_job(max_iterations=1)
    first = client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)
    assert first["notes"] == []
    queue(Job.open(jobs_root, job_id), 1)

    second = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S1",
        overrides=[{"path": "FeatureExtraction.maxNbFeatures", "value": 5000, "reason": "r"}],
        reason="r",
        **HYPOTHESIS,
    )

    assert any("exceeds the remaining iterations" in n for n in second["notes"])


# --- object frames and mask sets ------------------------------------------------------------


@pytest.fixture(scope="module")
def scene():
    return synthetic_scene(cameras=6)


def _frame(job: Job, scene, node: str, *, accept: bool) -> ObjectFrame:
    frame = record_object_frame(
        job,
        derive_object_frame(scene.points, CameraRays.from_cameras(scene.cameras)),
        sfm=SfmIdentity(node=node, sha256="0" * 64),
        derived_from="experiment 1's sparse reconstruction",
        actor="agent",
        reason="test",
    )
    if accept:
        accept_object_frame(job, frame.version, reason="test")
    return frame


def _sfm_node(services: Services, job: Job, experiment: int) -> str:
    configuration = get_experiment(job, experiment).record.configuration
    folder = services.experiments.node_folders(job, configuration)[SFM_JSON_NODE]
    return f"{folder.parent.name}/{folder.name}"


def test_an_object_frame_reaches_the_configuration_and_an_unaccepted_one_is_noted(
    client: McpClient, services: Services, job_id: str, jobs_root: Path, scene
) -> None:
    client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)
    job = Job.open(jobs_root, job_id)
    node = _sfm_node(services, job, 1)
    accepted = _frame(job, scene, node, accept=True)
    other = _frame(job, scene, node, accept=False)

    bounded = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S2",
        parent=1,
        object_frame=accepted.version,
        reason="keep the floor out of the mesh",
        **HYPOTHESIS,
    )
    noted = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S2",
        parent=1,
        object_frame=other.version,
        reason="r",
        **HYPOTHESIS,
    )

    job = Job.open(jobs_root, job_id)
    configuration = get_experiment(job, bounded["experiment"]).record.configuration
    assert configuration.object_frame is not None
    assert configuration.object_frame.frame == accepted.name
    assert bounded["object_frame"] == accepted.name
    assert not any("not the accepted frame" in n for n in bounded["notes"])
    assert any(
        f"object frame {other.version} is not the accepted frame (accepted: {accepted.version})"
        in n
        for n in noted["notes"]
    )


def test_an_object_frame_from_another_solve_is_refused(
    client: McpClient, services: Services, job_id: str, jobs_root: Path, scene
) -> None:
    client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)
    job = Job.open(jobs_root, job_id)
    frame = _frame(job, scene, f"{SFM_JSON_NODE.split('_')[0]}/{'d' * 24}", accept=True)
    before = len(Job.open(jobs_root, job_id).ledger.entries())

    text = client.error(
        "propose_experiment",
        job_id=job_id,
        stage="S2",
        parent=1,
        object_frame=frame.version,
        reason="r",
        **HYPOTHESIS,
    )

    assert "experiment 1's sparse reconstruction" in text
    assert _sfm_node(services, job, 1) in text
    assert "Derive a frame from this solve" in text and "parent's SfM" in text
    assert len(Job.open(jobs_root, job_id).ledger.entries()) == before
