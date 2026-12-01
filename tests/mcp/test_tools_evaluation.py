import os
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from mcp_client import McpClient, images_of, parsed, text_of
from runs import FakeRunner
from splat import SplatRenderer
from tuning_manifest import make_manifest

from reconstruct_anything.evaluation.dense_cloud import FusedOutput, FusionError, write_ply
from reconstruct_anything.evaluation.evidence import latest_evidence
from reconstruct_anything.evaluation.object_frame import OBJECT_FRAMES, FaceCheck, FrameCheck
from reconstruct_anything.evaluation.outputs import RunOutputs
from reconstruct_anything.experiments import ExperimentState, get_experiment
from reconstruct_anything.experiments._procs import try_gpu_lock, try_run_lock
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, build_server, tools_evaluation
from reconstruct_anything.tuning.commit import record_commit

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
        "get_evidence", job_id=job_id, experiment=preview, reason="did the preview mesh?", tier=1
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

    again = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="again", tier=1)
    assert again["evidence"] == evidence["evidence"]
    assert len(_job(jobs_root, job_id).ledger.entries()) == len(entries)
    refreshed = client.ok(
        "get_evidence", job_id=job_id, experiment=preview, reason="r", refresh=True, tier=1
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


def test_the_default_tier_is_numbers_for_a_solve_and_the_sheet_for_a_surface(
    client: McpClient, job_id: str, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)

    solve = client.call("get_evidence", job_id=job_id, experiment=sparse, reason="r")
    surface = client.call("get_evidence", job_id=job_id, experiment=preview, reason="r")

    assert images_of(solve) == [] and parsed(text_of(solve))["tier"] == 1
    assert len(images_of(surface)) == 1
    details = parsed(text_of(surface))
    assert details["tier"] == 2 and _used(details) == (1, 19)
    (render,) = details["renders"]
    assert render["sources"] == ["mesh:meshroom"]
    # Once per frame and solve, as an explicit tier 2.
    again = client.call("get_evidence", job_id=job_id, experiment=preview, reason="r")
    assert images_of(again) == []
    assert any("already shown" in n for n in parsed(text_of(again))["notes"])


def test_an_explicit_tier_overrides_the_default(client: McpClient, job_id: str, no_fusion) -> None:
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)

    numbers = client.call("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    sheet = client.call("get_evidence", job_id=job_id, experiment=sparse, reason="r", tier=2)

    assert images_of(numbers) == [] and parsed(text_of(numbers))["tier"] == 1
    assert len(images_of(sheet)) == 1


def test_a_default_sheet_falls_back_to_numbers_while_a_run_is_live(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    held = try_run_lock(_job(jobs_root, job_id).paths.run_lock_file)
    assert held is not None
    try:
        result = client.call("get_evidence", job_id=job_id, experiment=preview, reason="r")
        risked = client.call(
            "get_evidence", job_id=job_id, experiment=preview, reason="r", gpu_while_running=True
        )
    finally:
        os.close(held)

    assert not result.is_error, text_of(result)
    assert images_of(result) == []
    details = parsed(text_of(result))
    assert details["tier"] == 1 and "renders" not in details
    (note,) = [n for n in details["notes"] if "not the default sheet" in n]
    assert f"an engine run is live (job {job_id})" in note
    assert len(images_of(risked)) == 1


def test_a_default_sheet_falls_back_to_numbers_while_a_segmenter_holds_the_gpu(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    held = try_gpu_lock(_job(jobs_root, job_id).paths.gpu_lock_file, exclusive=True)
    assert held is not None
    try:
        result = client.call("get_evidence", job_id=job_id, experiment=preview, reason="r")
    finally:
        os.close(held)

    assert not result.is_error, text_of(result)
    details = parsed(text_of(result))
    assert details["tier"] == 1 and images_of(result) == []
    assert any("not the default sheet" in n and "segmenter" in n for n in details["notes"])


def test_a_default_sheet_falls_back_to_numbers_when_the_mesh_cannot_be_read(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    numbers = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    (mesh,) = [a for a in numbers["artefacts"] if a["key"] == "mesh:meshroom"]
    path = Path(mesh["path"])
    path = path if path.is_absolute() else jobs_root / job_id / path
    path.chmod(0)

    result = client.call("get_evidence", job_id=job_id, experiment=preview, reason="r")

    assert not result.is_error, text_of(result)
    details = parsed(text_of(result))
    assert details["tier"] == 1 and images_of(result) == []
    assert any("not the default sheet" in n for n in details["notes"])
    explicit = client.call("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=2)
    path.chmod(0o644)
    assert explicit.is_error


def test_only_what_the_sheet_can_draw_counts_as_a_surface(tmp_path: Path) -> None:
    def surface(**outputs) -> bool:
        located = SimpleNamespace(outputs=RunOutputs(**outputs))
        return tools_evaluation.built_surface(located, SimpleNamespace(artefacts=()))

    assert not surface(dense_cloud_abc=tmp_path / "densePointCloud.abc")
    assert surface(mesh=tmp_path / "mesh.obj")
    assert surface(textured_mesh=tmp_path / "texturedMesh.obj")
    assert surface(dense_cloud_ply=tmp_path / "scene_dense.ply")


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


def test_rendering_waits_for_a_live_run_unless_the_risk_is_accepted(
    services: Services, client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    held = try_run_lock(_job(jobs_root, job_id).paths.run_lock_file)
    assert held is not None
    try:
        text = client.error("get_evidence", job_id=job_id, experiment=sparse, reason="r", tier=2)
        assert f"an engine run is live (job {job_id})" in text
        assert "gpu_while_running=true" in text
        refused = client.error("propose_object_frame", job_id=job_id, experiment=sparse, reason="r")
        assert "an engine run is live" in refused

        risked = client.call(
            "get_evidence",
            job_id=job_id,
            experiment=sparse,
            reason="r",
            tier=2,
            gpu_while_running=True,
        )
        assert len(images_of(risked)) == 1
        assert parsed(text_of(risked))["rendered_on"].startswith("gpu (beside the live run")

        software = McpClient(
            build_server(replace(services, software_renderer=lambda: nullcontext(SplatRenderer())))
        )
        drawn = software.call(
            "render_view", job_id=job_id, experiment=sparse, geometry="points", reason="r"
        )
        assert not drawn.is_error, text_of(drawn)
        assert parsed(text_of(drawn))["rendered_on"].startswith("software")
    finally:
        os.close(held)


def test_rendering_is_refused_while_a_segmenter_holds_the_gpu(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    held = try_gpu_lock(_job(jobs_root, job_id).paths.gpu_lock_file, exclusive=True)
    assert held is not None
    try:
        text = client.error("get_evidence", job_id=job_id, experiment=sparse, reason="r", tier=2)
    finally:
        os.close(held)

    assert "a segmenter holds the GPU" in text
    shown = client.call("get_evidence", job_id=job_id, experiment=sparse, reason="r", tier=2)
    assert parsed(text_of(shown))["rendered_on"] == "gpu"


def test_a_missing_fused_cloud_is_made_when_fusion_becomes_possible(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch, fake_scene
) -> None:
    def broken(run_dir: Path, **_):
        raise FusionError("DepthMapFilter_1 is ERROR (test)")

    monkeypatch.setattr(tools_evaluation, "fuse_run", broken)
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    first = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    again = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    assert again["evidence"] == first["evidence"]
    assert again["notes"] == ["no fused dense cloud: DepthMapFilter_1 is ERROR (test)"]

    def fuse(run_dir: Path, **_) -> FusedOutput:
        path = run_dir / "evaluation" / "fused_dense_cloud-test.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        points = fake_scene.points[:200]
        write_ply(path, points, np.full((len(points), 3), 180, np.uint8))
        return FusedOutput(path, len(points), 0.01, 3, reused=path.exists())

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)
    rendered = client.call(
        "render_view", job_id=job_id, experiment=preview, views=["top"], reason="r"
    )

    notes = parsed(text_of(rendered))["evidence_notes"]
    assert notes[0].startswith(f"collected experiment {preview}'s evidence")
    assert "fused the run's depth maps into a dense cloud" in notes
    evidence = latest_evidence(_job(jobs_root, job_id), preview)
    assert "fused_dense_cloud:meshroom" in {a.key for a in evidence.artefacts}


def test_evidence_fuses_with_the_committed_max_sim(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch, fake_scene
) -> None:
    asked: list[float | None] = []

    def fuse(run_dir: Path, *, max_sim: float | None = None, **_) -> FusedOutput:
        asked.append(max_sim)
        path = run_dir / "evaluation" / f"fused_dense_cloud-{max_sim}.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        points = fake_scene.points[:200]
        write_ply(path, points, np.full((len(points), 3), 180, np.uint8))
        return FusedOutput(path, len(points), 0.01, 3, reused=False)

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    record_commit(
        _job(jobs_root, job_id), make_manifest(("max-sim",), n=preview), {"max-sim": 0.3}, None
    )

    client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    assert asked[0] is None and set(asked[1:]) == {0.3}
    evidence = latest_evidence(_job(jobs_root, job_id), preview)
    (fused,) = [a for a in evidence.artefacts if a.role == "fused_dense_cloud"]
    assert fused.path.endswith("fused_dense_cloud-0.3.ply")
    again = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    assert again["evidence"] == evidence.version


def test_a_committed_max_sim_cloud_that_cannot_be_made_is_named_in_the_notes(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch, fake_scene
) -> None:
    def fuse(run_dir: Path, *, max_sim: float | None = None, **_) -> FusedOutput:
        if max_sim is not None:
            raise FusionError("DepthMap_1 is ERROR (test)")
        path = run_dir / "evaluation" / "fused_dense_cloud-plain.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        points = fake_scene.points[:200]
        write_ply(path, points, np.full((len(points), 3), 180, np.uint8))
        return FusedOutput(path, len(points), 0.01, 3, reused=False)

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    record_commit(
        _job(jobs_root, job_id), make_manifest(("max-sim",), n=preview), {"max-sim": 0.3}, None
    )
    stale = (
        "the committed max_sim cloud could not be made: DepthMap_1 is ERROR (test); the fused "
        "cloud in this bundle ignores the commit"
    )

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    assert stale in evidence["notes"]

    evaluated = client.ok(
        "record_evaluation",
        job_id=job_id,
        experiment=preview,
        hypothesis_held="yes",
        reason="the mesh is whole",
    )
    assert stale in evaluated["notes"]


def test_a_fresh_bundle_without_the_committed_cloud_says_why(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    def fuse(run_dir: Path, *, max_sim: float | None = None, **_) -> FusedOutput:
        raise FusionError("DepthMap_1 is ERROR (test)")

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)
    sparse = _ran(client, job_id)
    preview = _ran(client, job_id, stage="S2", parent=sparse)
    record_commit(
        _job(jobs_root, job_id), make_manifest(("max-sim",), n=preview), {"max-sim": 0.3}, None
    )

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    assert (
        "no fused dense cloud: the committed max_sim cloud could not be made: DepthMap_1 is "
        "ERROR (test)" in evidence["notes"]
    )


# --- the dense-cloud check of the frame -------------------------------------------------------


def _fuse_through_top(
    monkeypatch,
    jobs_root: Path,
    job_id: str,
    version: int = 1,
    *,
    top: float = 1.3,
    shift: float = 0.0,
) -> None:
    """Fuse a synthetic cloud that fills the frame's box and runs on above its top face to
    `top` half extents, moved `shift` half extents along the frame's x."""

    def fuse(run_dir: Path, **_) -> FusedOutput:
        frame = OBJECT_FRAMES.load(_job(jobs_root, job_id), version)
        rng = np.random.default_rng(1)
        half = np.array(frame.half_extents)
        local = rng.uniform(-half, half, size=(60_000, 3))
        above = rng.uniform(-half, half, size=(8_000, 3))
        above[:, 2] = rng.uniform(half[2], top * half[2], size=len(above))
        local = np.vstack([local, above])
        local[:, 0] += shift * half[0]
        points = local @ np.array(frame.axes) + np.array(frame.centre)
        path = run_dir / "evaluation" / "fused_dense_cloud-test.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_ply(path, points, np.full((len(points), 3), 180, np.uint8))
        return FusedOutput(path, len(points), 0.01, 3, reused=False)

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)


def _bounded_preview(client: McpClient, job_id: str, sparse: int, frame: int | None) -> int:
    options = {} if frame is None else {"object_frame": frame}
    return _ran(client, job_id, stage="S2", parent=sparse, **options)


def test_collecting_a_dense_run_proposes_a_grown_frame(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _fuse_through_top(monkeypatch, jobs_root, job_id)
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    check = evidence["frame_check"]
    assert (check["frame_version"], check["proposed_version"]) == (1, 2)
    assert check["cloud"] == "fused_dense_cloud:meshroom"
    assert [f["face"] for f in check["faces"]] == ["top"]
    assert check["faces"][0]["capped"] is False
    assert check["points_checked"] == check["region_points"] > 0
    assert check["sampled_stride"] == 1
    assert all(v > 0 for v in (check["faces"][0]["fraction"], check["faces"][0]["move"]))
    note = next(n for n in evidence["notes"] if "runs out through" in n)
    assert "the top face of object frame 1: proposed object frame 2, which moves top out by" in note
    assert note.endswith("accept it (accept_object_frame) or adjust it, then re-run Meshing")
    listed = client.ok("list_object_frames", job_id=job_id)
    assert [(f["version"], f["accepted"]) for f in listed["object_frames"]] == [
        (1, True),
        (2, False),
    ]
    stored = latest_evidence(_job(jobs_root, job_id), preview)
    assert stored is not None and stored.frame_check is not None
    assert stored.frame_check.proposed_version == 2


def test_collecting_again_reuses_the_proposal(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _fuse_through_top(monkeypatch, jobs_root, job_id)
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)

    for _ in range(2):
        client.ok(
            "get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1, refresh=True
        )

    listed = client.ok("list_object_frames", job_id=job_id)
    assert [f["version"] for f in listed["object_frames"]] == [1, 2]


def test_a_proposal_already_accepted_says_to_run_again(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _fuse_through_top(monkeypatch, jobs_root, job_id)
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)
    client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)
    client.ok("accept_object_frame", job_id=job_id, version=2, reason="r")

    evidence = client.ok(
        "get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1, refresh=True
    )

    assert evidence["frame_check"]["proposed_version"] == 2
    note = next(n for n in evidence["notes"] if "runs out through" in n)
    assert ": object frame 2, which moves top out by" in note
    assert note.endswith("is already accepted; re-run Meshing")
    assert "accept it" not in note


def test_a_cloud_past_the_checked_region_says_the_face_may_move_further(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _fuse_through_top(monkeypatch, jobs_root, job_id, top=4.0)
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    (top,) = evidence["frame_check"]["faces"]
    assert top["face"] == "top" and top["capped"] is True
    note = next(n for n in evidence["notes"] if "runs out through" in n)
    assert "which moves top out by at least " in note


def test_a_cloud_away_from_the_frame_is_named_in_the_notes(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _fuse_through_top(monkeypatch, jobs_root, job_id, shift=20.0)
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    check = evidence["frame_check"]
    assert (check["region_points"], check["faces"]) == (0, [])
    assert check["points_checked"] > 0
    assert (
        "frame check: only 0 cloud points fall near object frame 1; the cloud and the frame "
        "may not match"
    ) in evidence["notes"]


@pytest.mark.parametrize(
    ("version", "reason"),
    [
        (7, "no frame check: the bounding object frame cannot be read: no recorded object frame 7"),
        (
            None,
            "no frame check: the bounding object frame cannot be read: the run was bounded by "
            "'object-frame-1', which is not a frame's name",
        ),
    ],
)
def test_a_bounding_frame_that_cannot_be_loaded_still_collects_evidence(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch, version, reason
) -> None:
    _fuse_through_top(monkeypatch, jobs_root, job_id)
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)
    monkeypatch.setattr(tools_evaluation, "frame_version_from_name", lambda name: version)

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    assert evidence["evidence"] == 1
    assert evidence["frame_check"] is None
    assert any(n.startswith(reason) for n in evidence["notes"])


def test_a_missing_dense_cloud_still_collects_evidence(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _fuse_through_top(monkeypatch, jobs_root, job_id)
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)

    def gone(path: Path):
        raise FileNotFoundError(2, "No such file or directory", str(path))

    monkeypatch.setattr(tools_evaluation, "read_ply_points", gone)

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    assert evidence["evidence"] == 1
    assert evidence["frame_check"] is None
    assert any(
        n.startswith("no frame check: the dense cloud cannot be read: [Errno 2]")
        for n in evidence["notes"]
    )


def test_the_frame_check_note_lists_three_faces_with_commas() -> None:
    def face(name: str, flagged: bool) -> FaceCheck:
        moved = 0.1 if flagged else None
        return FaceCheck(face=name, beyond=0, inner=0, share=0.0, fraction=moved, move=moved)

    faces = [("front", True), ("back", True), ("left", False), ("right", False), ("top", True)]
    check = FrameCheck(
        frame_version=1,
        cloud="dense_cloud:openmvs",
        points_checked=0,
        share_threshold=0.02,
        min_points=50,
        inner_band=0.1,
        faces=tuple(face(n, f) for n, f in faces),
        proposed_version=2,
    )

    note = tools_evaluation._frame_check_note(check, openmvs=True, accepted=False)

    assert note.startswith("the dense cloud runs out through the front, back and top faces of")


def test_no_check_without_a_frame_of_the_solve(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch, fake_scene
) -> None:
    def fuse(run_dir: Path, **_) -> FusedOutput:
        path = run_dir / "evaluation" / "fused_dense_cloud-test.ply"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_ply(path, fake_scene.points, np.full((len(fake_scene.points), 3), 180, np.uint8))
        return FusedOutput(path, len(fake_scene.points), 0.01, 3, reused=False)

    monkeypatch.setattr(tools_evaluation, "fuse_run", fuse)
    sparse = _ran(client, job_id)
    preview = _bounded_preview(client, job_id, sparse, None)

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    assert evidence["frame_check"] is None
    assert not any("runs out through" in n for n in evidence["notes"])
    assert client.ok("list_object_frames", job_id=job_id)["object_frames"] == []


def test_the_bounding_frame_comes_from_the_run_configuration(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _fuse_through_top(monkeypatch, jobs_root, job_id)
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)
    client.ok(
        "adjust_object_frame",
        job_id=job_id,
        version=1,
        adjustments=[{"kind": "face", "face": "top", "fraction": 0.5}],
        reason="a taller box",
    )
    client.ok("accept_object_frame", job_id=job_id, version=2, reason="r")

    evidence = client.ok("get_evidence", job_id=job_id, experiment=preview, reason="r", tier=1)

    assert evidence["measured_against"]["object_frame"] == 2
    assert evidence["frame_check"]["frame_version"] == 1
    assert evidence["frame_check"]["proposed_version"] == 3


def test_a_configured_frame_of_another_solve_does_not_bound_the_run(
    client: McpClient, job_id: str, jobs_root: Path, no_fusion
) -> None:
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    preview = _bounded_preview(client, job_id, sparse, 1)
    job = _job(jobs_root, job_id)
    located = tools_evaluation.locate(job, preview)
    assert located.sfm is not None
    assert tools_evaluation.bounding_frame(job, located) is not None

    other = located.sfm.model_copy(update={"sha256": "0" * 64})

    assert tools_evaluation.bounding_frame(job, replace(located, sfm=other)) is None
    assert tools_evaluation.bounding_frame(job, replace(located, sfm=None)) is None


def _openmvs_cloud(monkeypatch, jobs_root: Path, job_id: str, write) -> None:
    """Make every run write `write(frame_or_None, path)` as OpenMVS's dense cloud."""
    from reconstruct_anything.evaluation.outputs import OPENMVS_CLOUD_NODE

    original = FakeRunner._write_outputs

    def write_outputs(self, folders):
        original(self, folders)
        if OPENMVS_CLOUD_NODE in folders:
            write(folders[OPENMVS_CLOUD_NODE] / "scene_dense.ply")

    monkeypatch.setattr(FakeRunner, "_write_outputs", write_outputs)


def _cloud_through_top(frame, path: Path) -> None:
    rng = np.random.default_rng(1)
    half = np.array(frame.half_extents)
    local = rng.uniform(-half, half, size=(60_000, 3))
    above = rng.uniform(-half, half, size=(8_000, 3))
    above[:, 2] = rng.uniform(half[2], 1.3 * half[2], size=len(above))
    points = np.vstack([local, above]) @ np.array(frame.axes) + np.array(frame.centre)
    write_ply(path, points, np.full((len(points), 3), 180, np.uint8))


def test_an_openmvs_dense_cloud_is_checked_and_the_note_says_to_cut_again(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _openmvs_cloud(
        monkeypatch,
        jobs_root,
        job_id,
        lambda path: _cloud_through_top(OBJECT_FRAMES.load(_job(jobs_root, job_id), 1), path),
    )
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    dense = _ran(
        client, job_id, stage="S3", parent=sparse, dense_engine="openmvs", override_reason="test"
    )

    evidence = client.ok("get_evidence", job_id=job_id, experiment=dense, reason="r", tier=1)

    assert evidence["frame_check"]["cloud"] == "dense_cloud:openmvs"
    assert evidence["frame_check"]["proposed_version"] == 2
    note = next(n for n in evidence["notes"] if "runs out through" in n)
    assert note.endswith(
        "accept it (accept_object_frame) or adjust it, then cut the deliverables again"
    )


def test_an_unreadable_dense_cloud_still_collects_evidence(
    client: McpClient, job_id: str, jobs_root: Path, monkeypatch
) -> None:
    _openmvs_cloud(monkeypatch, jobs_root, job_id, lambda path: path.write_text("not a ply"))
    sparse = _ran(client, job_id)
    _accepted_frame(client, job_id, sparse)
    dense = _ran(
        client, job_id, stage="S3", parent=sparse, dense_engine="openmvs", override_reason="test"
    )

    evidence = client.ok("get_evidence", job_id=job_id, experiment=dense, reason="r", tier=1)

    assert evidence["frame_check"] is None
    assert any(n.startswith("no frame check:") for n in evidence["notes"])
