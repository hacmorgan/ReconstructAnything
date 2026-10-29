from pathlib import Path

import numpy as np
import pytest
from mcp_client import McpClient, images_of, parsed, text_of
from runs import FakeRunner

from reconstruct_anything.evaluation.dense_cloud import FusedOutput, FusionError, write_ply
from reconstruct_anything.evaluation.evidence import latest_evidence
from reconstruct_anything.experiments import ExperimentState, get_experiment
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, build_server, tools_evaluation

HYPOTHESIS = {"change": "baseline", "expectation": "the object is reconstructed"}


@pytest.fixture
def services(engine_services: Services) -> Services:
    return engine_services


@pytest.fixture
def job_id(make_job) -> str:
    return make_job(image_budget=20)


@pytest.fixture
def no_fusion(monkeypatch):
    def fuse(run_dir: Path, **_):
        raise FusionError(f"cannot fuse the run in {run_dir}: no depth maps (test)")

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)


def _job(jobs_root: Path, job_id: str) -> Job:
    return Job.open(jobs_root, job_id)


def _ran(client: McpClient, job_id: str, stage: str = "S1", **options) -> int:
    start = {k: options.pop(k) for k in ("override_reason",) if k in options}
    experiment = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage=stage,
        reason="next step",
        **{**HYPOTHESIS, **options},
    )["experiment"]
    client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r", **start)
    assert client.ok("wait_for_experiment", job_id=job_id, experiment=experiment)["finished"]
    return experiment


def _used(details: dict) -> tuple[int, int]:
    return details["images_used"], details["images_remaining"]


def test_evidence_is_numbers_first_and_collected_once(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)

    result = client.call(
        "get_evidence", job_id=job_id, experiment=preview, reason="did the preview mesh?"
    )

    assert not result.is_error, text_of(result)
    assert images_of(result) == []
    evidence = parsed(text_of(result))
    assert evidence["tier"] == 1 and evidence["state"] == "succeeded"
    assert evidence["metrics"]["mesh_triangles"] == 12
    assert {a["key"] for a in evidence["artefacts"]} == {"sfm:meshroom", "mesh:meshroom"}
    assert evidence["measured_against"]["sfm_node"].startswith("ConvertSfMFormat/")
    assert evidence["sampling"].startswith("numbers only")
    assert any("no fused dense cloud" in n for n in evidence["notes"])
    entries = _job(jobs_root, job_id).ledger.entries()
    assert (entries[-1].action, entries[-1].reason) == (
        "evidence.recorded",
        "did the preview mesh?",
    )

    again = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="again")
    assert again["evidence"] == evidence["evidence"]
    assert len(_job(jobs_root, job_id).ledger.entries()) == len(entries)
    refreshed = client.ok(
        "get_evidence", job_id=job_id, experiment=preview, reason="r", refresh=True
    )
    assert refreshed["evidence"] > evidence["evidence"]


def test_evidence_needs_a_run_that_ended(client: McpClient, job_id: str, services) -> None:
    proposed = client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)[
        "experiment"
    ]
    text = client.error("get_evidence", job_id=job_id, experiment=proposed, reason="r")
    assert "is proposed and never ran" in text

    fake: FakeRunner = services.experiments.runner  # type: ignore[assignment]
    fake.outcomes[proposed] = "running"
    client.ok("start_experiment", job_id=job_id, experiment=proposed, reason="r")
    text = client.error("get_evidence", job_id=job_id, experiment=proposed, reason="r")
    assert "still running" in text and "wait_for_experiment" in text


def test_a_meshroom_dense_run_brings_its_fused_cloud(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch, fake_scene
) -> None:
    fused_from: list[Path] = []

    def fuse(run_dir: Path, **_) -> FusedOutput:
        fused_from.append(run_dir)
        path = run_dir / "evaluation" / "fused_dense_cloud-test.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        points = fake_scene.points[:500]
        write_ply(path, points, np.full((len(points), 3), 180, np.uint8))
        return FusedOutput(path, len(points), 0.01, 3, reused=False)

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)

    numbers = client.ok("get_evidence", job_id=job_id, experiment=sparse, reason="r")
    assert "fused_dense_cloud:meshroom" not in {a["key"] for a in numbers["artefacts"]}
    result = client.call("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=2)

    assert not result.is_error, text_of(result)
    assert [p.name for p in fused_from] == [str(preview)]
    evidence = parsed(text_of(result))
    assert "fused_dense_cloud:meshroom" in {a["key"] for a in evidence["artefacts"]}
    (render,) = evidence["renders"]
    assert render["sources"] == ["mesh:meshroom", "fused_dense_cloud:meshroom"]
    assert render["kinds"] == ["mesh", "points"]


def test_tier_2_shows_the_fixed_views_once(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)

    first = client.call("get_evidence", job_id=job_id, experiment=sparse, reason="look", tier=2)

    assert not first.is_error, text_of(first)
    (image,) = images_of(first)
    assert image.mime_type == "image/jpeg"
    details = parsed(text_of(first))
    assert _used(details) == (1, 19)
    (render,) = details["renders"]
    assert render["frame"] == "fallback" and render["sources"] == ["sfm:meshroom"]
    assert details["sampling"].startswith("tier 2")

    again = client.call("get_evidence", job_id=job_id, experiment=sparse, reason="r", tier=2)
    assert images_of(again) == []
    assert any("already shown (render-1)" in n for n in parsed(text_of(again))["notes"])
    numbers = client.ok("get_evidence", job_id=job_id, experiment=sparse, reason="r")
    assert "renders" not in numbers and "above_this_tier" in numbers

    rerendered = client.call(
        "get_evidence", job_id=job_id, experiment=sparse, reason="r", tier=2, rerender=True
    )
    assert len(images_of(rerendered)) == 1
    assert [r["id"] for r in parsed(text_of(rerendered))["renders"]] == ["render-1", "render-2"]


def test_object_frames_are_proposed_adjusted_and_accepted(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)

    proposed = client.call(
        "propose_object_frame", job_id=job_id, experiment=sparse, reason="frame the object"
    )

    assert not proposed.is_error, text_of(proposed)
    assert len(images_of(proposed)) == 1
    details = parsed(text_of(proposed))
    frame = details["object_frame"]
    assert (frame["version"], frame["accepted"]) == (1, False)
    assert frame["derived_from"] == f"experiment {sparse}'s sparse reconstruction"
    assert details["shows"] == ["top", "front", "right"] and _used(details) == (1, 19)

    adjusted = client.call(
        "adjust_object_frame",
        job_id=job_id,
        version=1,
        adjustments=[{"kind": "face", "face": "top", "fraction": 0.1}],
        reason="the top is cut off",
    )
    assert not adjusted.is_error, text_of(adjusted)
    second = parsed(text_of(adjusted))["object_frame"]
    assert second["version"] == 2 and second["parent"] == 1
    assert second["adjustments"] == [{"kind": "face", "face": "top", "fraction": 0.1}]
    assert len(images_of(adjusted)) == 1

    bad = client.error(
        "adjust_object_frame",
        job_id=job_id,
        version=7,
        adjustments=[{"kind": "reach_floor"}],
        reason="r",
    )
    assert "no object frame 7; recorded object frames: 1, 2" in bad

    accepted = client.ok("accept_object_frame", job_id=job_id, version=2, reason="looks right")
    assert accepted["object_frame"]["accepted"] is True
    listed = client.ok("list_object_frames", job_id=job_id)
    assert [(f["version"], f["accepted"]) for f in listed["object_frames"]] == [
        (1, False),
        (2, True),
    ]

    evidence = client.ok("get_evidence", job_id=job_id, experiment=sparse, reason="r")
    assert evidence["measured_against"]["object_frame"] == 2


def test_an_evaluated_preview_lets_a_full_run_start(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)

    evaluated = client.ok(
        "record_evaluation",
        job_id=job_id,
        experiment=preview,
        hypothesis_held="yes",
        reason="the mesh is whole",
    )

    assert evaluated["state"] == "evaluated" and evaluated["metrics"]["mesh_triangles"] == 12
    experiment = get_experiment(_job(jobs_root, job_id), preview)
    assert experiment.evaluation is not None
    assert experiment.evaluation.hypothesis_held == "yes"
    full = _ran(client, job_id, stage="S3", parent=preview)
    start = get_experiment(_job(jobs_root, job_id), full).start
    assert start is not None and start.preview == preview


def _accepted_frame(client: McpClient, job_id: str, experiment: int) -> None:
    client.ok("propose_object_frame", job_id=job_id, experiment=experiment, reason="r")
    client.ok("accept_object_frame", job_id=job_id, version=1, reason="r")


def test_reprojection_scores_against_a_mask_set_or_overlays_without(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _ran(client, job_id, stage="S2", parent=sparse)

    overlays = client.call("get_reprojection", job_id=job_id, experiment=preview, reason="r")
    assert not overlays.is_error, text_of(overlays)
    plain = parsed(text_of(overlays))
    assert plain["scored"] is False and plain["mean_missing"] is None
    assert len(images_of(overlays)) == 1

    client.ok(
        "create_mask_set",
        job_id=job_id,
        name="box",
        experiment=sparse,
        reason="score the silhouettes",
        spot_check_views=1,
    )
    scored = client.call(
        "get_reprojection",
        job_id=job_id,
        experiment=preview,
        mask_set=1,
        sample=False,
        reason="is anything missing?",
    )

    assert not scored.is_error, text_of(scored)
    assert images_of(scored) == []
    details = parsed(text_of(scored))
    assert details["scored"] is True and details["relative_only"] is True
    assert details["scored_cameras"] == 6 and 0 <= details["mean_missing"] <= 1
    assert details["reprojection"] == "reprojection-2"
    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r")
    assert [r["id"] for r in evidence["reprojections"]] == ["reprojection-1", "reprojection-2"]


def test_render_view_draws_chosen_views_as_targeted_evidence(
    client: McpClient, job_id: str, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)

    rendered = client.call(
        "render_view",
        job_id=job_id,
        experiment=preview,
        views=["front"],
        custom_views=[{"name": "under", "azimuth_deg": 30, "elevation_deg": -10}],
        geometry="both",
        points="sparse",
        reason="are the legs there?",
    )

    assert not rendered.is_error, text_of(rendered)
    details = parsed(text_of(rendered))
    assert details["item"] == "image-1" and details["sources"] == ["mesh:meshroom", "sfm:meshroom"]
    assert details["shows"] == ["mesh:front", "mesh:under", "points:front", "points:under"]
    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=3)
    (image,) = evidence["images"]
    assert image["selection"].startswith("views front, under of mesh:meshroom, sfm:meshroom")

    text = client.error(
        "render_view", job_id=job_id, experiment=preview, views=["side"], reason="r"
    )
    assert "unknown views ['side']" in text and "low_oblique" in text
    no_mesh = client.error("render_view", job_id=job_id, experiment=sparse, reason="r")
    assert "has no mesh" in no_mesh and "points" in no_mesh


def test_experiments_compare_by_numbers_and_same_view_pairs(
    client: McpClient, job_id: str, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    a = _ran(client, job_id, stage="S2", parent=sparse)
    b = _ran(
        client,
        job_id,
        stage="S2",
        parent=sparse,
        overrides=[{"path": "Meshing.maxPoints", "value": 500_000, "reason": "lighter"}],
    )
    for experiment in (a, b):
        client.ok("get_evidence", job_id=job_id, experiment=experiment, reason="r", tier=2)

    compared = client.ok("compare_experiments", job_id=job_id, a=a, b=b)

    assert compared["relation"] == "siblings" and compared["common_ancestor"] == sparse
    assert compared["deltas"]["parent"] == a
    (pair,) = compared["render_pairs"]
    assert pair["pair"] == 0 and "front" in pair["views"]
    shown = client.call("show_render_pair", job_id=job_id, a=a, b=b, reason="side by side")
    assert not shown.is_error, text_of(shown)
    assert len(images_of(shown)) == 1

    engines = client.ok("compare_engines", job_id=job_id, a=a, b=b, reason="which dense engine?")
    assert engines["experiments"] == [a, b]
    assert "both ran the meshroom dense engine" in engines["notes"]


def test_goals_are_set_checked_and_judged_with_citations(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    assert "set_goals when the user states" in client.error(
        "check_goals", job_id=job_id, experiment=1
    )
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    goals = client.ok(
        "set_goals",
        job_id=job_id,
        goals=[
            {"kind": "presence", "id": "legs", "statement": "all four legs", "part": "legs"},
            {"kind": "dimension", "id": "height", "statement": "90 cm tall", "quantity": "h"},
        ],
        stated="I want all four legs, and it should be 90 cm tall",
        reason="the user's goals",
    )
    assert goals["version"] == 1
    client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=2)

    checks = {
        c["goal"]: c for c in client.ok("check_goals", job_id=job_id, experiment=preview)["checks"]
    }
    assert checks["legs"]["images"] == ["render-1"]
    assert checks["height"]["verdict"] == "cannot-evaluate"

    uncited = client.error(
        "record_goal_verdict",
        job_id=job_id,
        goal="legs",
        experiment=preview,
        verdict="fail",
        basis="no legs in the front view",
        reason="r",
    )
    assert "cites" in uncited
    verdict = client.ok(
        "record_goal_verdict",
        job_id=job_id,
        goal="legs",
        experiment=preview,
        verdict="fail",
        basis="no legs in the front view",
        items=["render-1"],
        reason="judged from the sheet",
    )
    assert verdict["verdict"] == "fail" and verdict["items"] == ["render-1"]
    assert verdict["evidence"] == latest_evidence(_job(jobs_root, job_id), preview).version


def test_without_a_renderer_images_are_refused_but_numbers_still_come(
    services: Services, job_id: str, no_fusion
) -> None:
    from dataclasses import replace

    client = McpClient(build_server(replace(services, renderer=None)))
    sparse = _ran(client, job_id)

    assert (
        client.ok("get_evidence", job_id=job_id, experiment=sparse, reason="r")["metrics"]
        is not None
    )
    text = client.error("get_evidence", job_id=job_id, experiment=sparse, reason="r", tier=2)
    assert "no renderer" in text
    assert get_experiment(Job.open(services.jobs_root, job_id), sparse).state == (
        ExperimentState.SUCCEEDED
    )
