from pathlib import Path

from mcp_client import McpClient

from reconstruct_anything.experiments import ExperimentState, get_experiment
from reconstruct_anything.job import Job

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


def test_a_child_lists_the_stages_it_reruns_and_a_repeat_is_flagged(
    client: McpClient, job_id: str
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

    again = client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)
    assert any("same configuration as experiment(s) 1" in n for n in again["notes"])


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
