from pathlib import Path

import pytest
from lineage import cube, make_job, metrics, propose, sample
from pruning_job import build_scenario
from pydantic import ValidationError
from splat import SplatRenderer
from synthetic_scene import SyntheticScene, synthetic_scene
from synthetic_solve import Solve

from reconstruct_anything.capture.sampling import SampleResult
from reconstruct_anything.evaluation import evidence as evidence_module
from reconstruct_anything.evaluation.evidence import (
    EVIDENCE,
    Artefact,
    Evidence,
    EvidenceError,
    artefacts_from_outputs,
    attach_image,
    attach_reprojection,
    attach_views,
    check_references,
    collect_evidence,
    compare_evidence,
    evidence_versions,
    get_evidence,
    latest_evidence,
    load_evidence,
    render_pair_sheet,
)
from reconstruct_anything.evaluation.object_frame import (
    FaceAdjustment,
    FaceCheck,
    FrameCheck,
    ObjectFrame,
    SfmIdentity,
    adjust_object_frame,
)
from reconstruct_anything.evaluation.outputs import RunOutputs
from reconstruct_anything.evaluation.reprojection import (
    CameraScore,
    MaskSetRef,
    Reprojection,
    ReprojectionParams,
    SamplePick,
    SilhouetteScore,
)
from reconstruct_anything.evaluation.views import ViewFrame, ViewSheet, render_view_sheet
from reconstruct_anything.job import Job
from reconstruct_anything.storage.prune import prune
from reconstruct_anything.storage.references import run_plan_folders


@pytest.fixture(scope="module")
def scene() -> SyntheticScene:
    return synthetic_scene(cameras=8)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return make_job(tmp_path)


@pytest.fixture
def solve(tmp_path: Path, scene: SyntheticScene) -> Solve:
    return Solve(scene, tmp_path)


@pytest.fixture
def frame(job: Job, solve: Solve) -> ObjectFrame:
    return solve.record(job)


def _images_used(job: Job) -> int:
    (line,) = (r for r in job.record.budget.summary() if r.name == "images")
    return int(line.used)


def _sheet(job: Job, frame: ObjectFrame, experiment: int, size: float = 0.5) -> ViewSheet:
    return render_view_sheet(
        job, SplatRenderer(), ViewFrame.from_box(frame), mesh=cube(size), experiment=experiment
    )


def _mask_set(method: str = "refined", targets: tuple = ("object",), digest: str = "d" * 64):
    return MaskSetRef(
        version=1, name="masks", digest=digest, method=method, frame_version=1, targets=targets
    )


def _reprojection(
    sfm: SfmIdentity,
    missing: dict[str, float],
    *,
    method: str = "refined",
    targets: tuple = ("object",),
    experiment: int | None = None,
) -> Reprojection:
    cameras = tuple(
        CameraScore(
            view_id=v,
            image=None,
            model_share=0.2,
            score=SilhouetteScore(
                agreement=1 - m, missing=m, extra=0.0, mask_share=0.2, model_share=0.2
            ),
        )
        for v, m in missing.items()
    )
    worst = max(missing, key=missing.__getitem__)
    return Reprojection(
        experiment=experiment,
        sfm=sfm,
        mask_set=_mask_set(method, targets),
        targets=tuple("object" if t == "object" else f"neighbour {t}" for t in targets),
        scored=True,
        note="scored",
        params=ReprojectionParams(),
        cameras=cameras,
        picks=(SamplePick(view_id="0", reason="spread"), SamplePick(view_id=worst, reason="worst")),
    )


# --- tier 1 ---------------------------------------------------------------------------------


def test_collecting_evidence_records_numbers_only_and_spends_no_images(job: Job) -> None:
    root = propose(job)
    child = propose(job, parent=root, features=9)

    evidence = collect_evidence(job, child, metrics=metrics(child), reason="first look")

    assert evidence.tier == 1 and evidence.version == 1 and evidence.supersedes is None
    assert (evidence.experiment, evidence.parent, evidence.state) == (child, root, "proposed")
    assert evidence.headline()["sparse_points"] == 1000.0
    assert evidence.sampled() == ()
    assert "numbers only" in evidence.sampling_note()
    assert _images_used(job) == 0
    assert get_evidence(job, child) == evidence
    assert latest_evidence(job, root) is None
    with pytest.raises(KeyError, match="no evidence"):
        get_evidence(job, root)


def test_metrics_of_another_experiment_are_refused(job: Job) -> None:
    root = propose(job)

    with pytest.raises(ValidationError, match="metrics are for experiment 7"):
        collect_evidence(job, root, metrics=metrics(7), reason="wrong")


def test_images_need_numbers_first(job: Job, frame: ObjectFrame) -> None:
    root = propose(job)

    with pytest.raises(EvidenceError, match="collect its numbers"):
        attach_views(job, root, _sheet(job, frame, root), frame_version=1, sources=(), reason="r")


# --- tiers 2 and 3, and what was sampled ----------------------------------------------------


def test_tier_2_and_3_are_added_on_request_and_shown_only_at_their_tier(
    job: Job, frame: ObjectFrame, solve: Solve
) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=metrics(root), sfm=solve.identity, reason="numbers")
    attach_views(
        job,
        root,
        _sheet(job, frame, root),
        frame_version=1,
        sources=("mesh:meshroom",),
        reason="check the legs",
    )
    report = _reprojection(solve.identity, {"0": 0.1, "1": 0.3})
    report = report.model_copy(update={"sample": sample(job, "reprojection", ("0", "1"))})
    attach_reprojection(job, root, report, reason="legs look thin")
    evidence = attach_image(
        job,
        root,
        sample(job),
        kind="photo",
        selection="the photo nearest the legs",
        reason="compare with the photo",
    )

    assert evidence.tier == 3 and evidence.version == 4 and evidence.supersedes == 3
    assert evidence_versions(job, root) == (1, 2, 3, 4)
    tier1, tier2 = get_evidence(job, root), get_evidence(job, root, tier=2)
    assert tier1.tier == 1 and tier1.renders == () and tier1.images == ()
    # Reprojection scores are numbers: kept at tier 1, without the sheet.
    (scores,) = tier1.reprojections
    assert scores.sheet is None and scores.report.scores["1"].missing == 0.3
    assert tier2.tier == 2 and len(tier2.renders) == 1 and tier2.images == ()
    assert get_evidence(job, root, tier=3) == evidence


def test_every_image_records_what_it_shows_how_it_was_chosen_and_why(
    job: Job, frame: ObjectFrame, solve: Solve
) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=metrics(root), sfm=solve.identity, reason="numbers")
    attach_views(
        job,
        root,
        _sheet(job, frame, root),
        frame_version=1,
        sources=("mesh:meshroom",),
        reason="first look at the mesh",
    )
    report = _reprojection(solve.identity, {"0": 0.1, "5": 0.4})
    report = report.model_copy(update={"sample": sample(job, "reprojection", ("0", "5"))})
    evidence = attach_reprojection(job, root, report, reason="where are the legs")

    views, overlays = evidence.sampled()
    assert (views.item, views.tier, views.reason) == ("render-1", 2, "first look at the mesh")
    assert "object frame 1" in views.selection and "mesh:front" in views.shows
    assert (overlays.item, overlays.tier, overlays.shows) == ("reprojection-1", 3, ("0", "5"))
    assert overlays.selection == "scored; cameras 0 (spread), 5 (worst)"
    assert overlays.reason == "where are the legs"
    assert "render-1" in evidence.sampling_note() and "where are the legs" in (
        evidence.sampling_note()
    )
    for row in evidence.sampled():
        assert not Path(row.image.path).is_absolute()  # job-relative, so a moved Job resolves


def test_bundles_are_stable_to_re_read_and_report_changed_artefacts(
    job: Job, frame: ObjectFrame, solve: Solve
) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=metrics(root), reason="numbers")
    renderer = SplatRenderer()
    sheet = render_view_sheet(job, renderer, ViewFrame.from_box(frame), mesh=cube())
    first = attach_views(job, root, sheet, frame_version=1, sources=(), reason="look")
    calls = len(renderer.calls)

    again = collect_evidence(job, root, metrics=metrics(root, points=2000), reason="recount")

    assert len(renderer.calls) == calls  # nothing re-rendered
    assert again.renders == first.renders  # earlier images carried over
    assert load_evidence(job, first.version) == first  # an older version reads as it did
    assert check_references(job, again) == ()
    sheet.sample.path.write_bytes(b"edited")
    (problem,) = check_references(job, again)
    assert problem.startswith("render-1:") and "changed" in problem
    sheet.sample.path.unlink()
    assert "missing" in check_references(job, again)[0]


def test_artefacts_are_referenced_by_path_and_digest_per_engine_and_target(
    job: Job, tmp_path: Path
) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "sfm.json").write_text("{}")
    (run / "mesh.obj").write_text("v 0 0 0\n")
    outputs = RunOutputs(sfm_json=run / "sfm.json", mesh=run / "mesh.obj")

    found = artefacts_from_outputs(job, outputs)
    cut = Artefact.of(job, "mesh", run / "mesh.obj", engine="openmvs", target="object")

    assert [a.key for a in found] == ["sfm:meshroom", "mesh:meshroom"]
    assert cut.key == "mesh:openmvs:object" and cut.bytes == 8
    root = propose(job)
    evidence = collect_evidence(job, root, metrics=None, artefacts=(*found, cut), reason="r")
    assert check_references(job, evidence) == ()
    with pytest.raises(ValidationError, match="artefact keys must be unique"):
        Evidence.model_validate(
            evidence.model_dump() | {"artefacts": [a.model_dump() for a in (*found, found[0])]}
        )


def test_artefacts_deleted_by_pruning_are_reported_as_pruned(tmp_path: Path) -> None:
    job = build_scenario(tmp_path)
    (own,) = (
        f
        for f in run_plan_folders(job, 3) - run_plan_folders(job, 2)
        if f.startswith("cache/DepthMapFilter/")
    )
    artefact = Artefact.of(job, "dense_cloud", job.paths.root / own / "output.bin")
    evidence = collect_evidence(job, 3, metrics=None, artefacts=(artefact,), reason="numbers")
    assert check_references(job, evidence) == ()

    prune(job, experiments=[3], reason="free space")

    (problem,) = check_references(job, evidence)
    assert problem.startswith(f"dense_cloud:meshroom: {own}/output.bin was pruned")
    assert "re-run" in problem


def test_a_sheet_must_name_the_object_frame_it_was_framed_on(job: Job, frame: ObjectFrame) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=None, reason="r")
    sheet = _sheet(job, frame, root)
    adjust_object_frame(job, 1, [FaceAdjustment(face="top", fraction=0.2)], reason="taller")

    with pytest.raises(EvidenceError, match="must name its version"):
        attach_views(job, root, sheet, frame_version=None, sources=(), reason="r")
    with pytest.raises(EvidenceError, match="not framed on object frame 2"):
        attach_views(job, root, sheet, frame_version=2, sources=(), reason="r")


def test_a_reprojection_of_another_experiment_or_solve_is_refused(job: Job, solve: Solve) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=None, sfm=solve.identity, reason="r")
    other = SfmIdentity(node=None, sha256="e" * 64)

    with pytest.raises(EvidenceError, match="of experiment 9"):
        attach_reprojection(
            job, root, _reprojection(solve.identity, {"0": 0.1}, experiment=9), reason="r"
        )
    with pytest.raises(EvidenceError, match="another solve"):
        attach_reprojection(job, root, _reprojection(other, {"0": 0.1}), reason="r")


# --- comparison -----------------------------------------------------------------------------


def _siblings(job: Job, solve: Solve) -> tuple[int, int, int]:
    root = propose(job)
    a = propose(job, parent=root, stage="S2", features=9)
    b = propose(job, parent=root, stage="S2", features=8)
    for experiment, points in ((a, 1000), (b, 1500)):
        collect_evidence(
            job,
            experiment,
            metrics=metrics(experiment, points=points),
            sfm=solve.identity,
            frame_version=1,
            reason="numbers",
        )
    return root, a, b


def test_siblings_compare_by_metric_deltas_and_same_view_pairs(
    job: Job, frame: ObjectFrame, solve: Solve
) -> None:
    root, a, b = _siblings(job, solve)
    attach_views(
        job, a, _sheet(job, frame, a), frame_version=1, sources=("mesh:meshroom",), reason="r"
    )
    attach_views(
        job,
        b,
        _sheet(job, frame, b, 0.4),
        frame_version=1,
        sources=("mesh:openmvs",),
        reason="r",
    )

    comparison = compare_evidence(job, a, b)

    assert (comparison.relation, comparison.common_ancestor) == ("siblings", root)
    assert comparison.deltas is not None and comparison.deltas.parent == a
    changes = {c.name: c.delta for c in comparison.deltas.changes}
    assert changes["sparse_points"] == 500.0 and changes["mesh_holes"] == 0.0
    (pair,) = comparison.render_pairs
    assert (pair.a, pair.b, pair.frame_version) == ("render-1", "render-1", 1)
    assert (pair.a_sources, pair.b_sources) == (("mesh:meshroom",), ("mesh:openmvs",))
    assert len(pair.views) == 8 and comparison.notes == ()


def test_sheets_on_different_frame_versions_are_not_paired_and_the_difference_is_named(
    job: Job, frame: ObjectFrame, solve: Solve
) -> None:
    _, a, b = _siblings(job, solve)
    taller = adjust_object_frame(job, 1, [FaceAdjustment(face="top", fraction=0.2)], reason="r")
    attach_views(job, a, _sheet(job, frame, a), frame_version=1, sources=(), reason="r")
    attach_views(job, b, _sheet(job, taller, b), frame_version=2, sources=(), reason="r")

    comparison = compare_evidence(job, a, b)

    assert comparison.render_pairs == ()
    (note,) = comparison.notes
    assert "object frame 1 against object frame 2" in note


def test_missing_renders_and_different_regions_are_named(job: Job, solve: Solve) -> None:
    root = propose(job)
    child = propose(job, parent=root, stage="S2")
    collect_evidence(job, root, metrics=metrics(root), reason="r")
    collect_evidence(
        job, child, metrics=metrics(child, region_version="object-frame-2"), reason="r"
    )

    comparison = compare_evidence(job, root, child)

    assert (comparison.relation, comparison.common_ancestor) == ("parent", root)
    assert any("different regions" in n for n in comparison.notes)
    assert any(
        f"experiment {root} and {child} has no fixed-view sheet" in n for n in comparison.notes
    )
    assert "dense_on_object_share.object-frame-1" in comparison.deltas.only_parent
    with pytest.raises(EvidenceError, match="no evidence"):
        compare_evidence(job, root, propose(job, parent=root, features=7))


def test_reprojections_compare_on_the_same_mask_set_and_target(job: Job, solve: Solve) -> None:
    _, a, b = _siblings(job, solve)
    attach_reprojection(
        job,
        a,
        _reprojection(solve.identity, {"0": 0.3, "1": 0.3, "2": 0.3}, method="projection"),
        reason="r",
    )
    attach_reprojection(
        job,
        b,
        _reprojection(solve.identity, {"0": 0.2, "1": 0.5, "3": 0.1}, method="projection"),
        reason="r",
    )

    (change,) = compare_evidence(job, a, b).reprojections

    assert change.cameras == 2 and change.relative_only
    assert change.missing_a == pytest.approx(0.3) and change.missing_b == pytest.approx(0.35)
    assert change.worse == ("1",)


def test_a_pair_sheet_composites_the_stored_sheets_into_one_budgeted_image(
    job: Job, frame: ObjectFrame, solve: Solve
) -> None:
    _, a, b = _siblings(job, solve)
    attach_views(job, a, _sheet(job, frame, a), frame_version=1, sources=(), reason="r")
    sheet_b = _sheet(job, frame, b, 0.4)
    attach_views(job, b, sheet_b, frame_version=1, sources=(), reason="r")
    comparison = compare_evidence(job, a, b)
    used = _images_used(job)

    result = render_pair_sheet(job, comparison, max_side=800)

    assert _images_used(job) == used + 1
    assert max(result.width, result.height) <= 800
    assert result.images == (f"{a}:render-1", f"{b}:render-1")
    sheet_b.sample.path.write_bytes(b"edited")
    with pytest.raises(EvidenceError, match="changed"):
        render_pair_sheet(job, comparison)
    with pytest.raises(EvidenceError, match="no render pair 3"):
        render_pair_sheet(job, comparison, 3)


def test_evidence_items_are_what_verdicts_can_cite(job: Job, solve: Solve) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=metrics(root), sfm=solve.identity, reason="r")
    evidence = attach_reprojection(job, root, _reprojection(solve.identity, {"0": 0.1}), reason="r")

    assert isinstance(evidence, Evidence)
    assert evidence.items == {"metrics", "reprojection-1"}
    assert evidence.image_items == frozenset()
    assert evidence.reprojection("reprojection-1").report.experiment == root
    with pytest.raises(KeyError, match="no render 'render-1'"):
        evidence.render("render-1")


# --- review fixes ---------------------------------------------------------------------------

OTHER_SFM = SfmIdentity(node=None, sha256="e" * 64)


def _fallback_sheet(job: Job, experiment: int) -> ViewSheet:
    frame = ViewFrame(
        centre=(0.0, 0.0, 0.0),
        axes=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        half_extents=(0.5, 0.5, 0.5),
        source="robust_core",
    )
    return render_view_sheet(job, SplatRenderer(), frame, mesh=cube(), experiment=experiment)


def test_a_sheet_on_an_object_frame_of_another_solve_is_refused(
    job: Job, solve: Solve, frame: ObjectFrame
) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=None, sfm=OTHER_SFM, reason="r")

    with pytest.raises(EvidenceError, match="another solve"):
        attach_views(job, root, _sheet(job, frame, root), frame_version=1, sources=(), reason="r")


def test_the_fallback_frame_is_tied_to_the_solve_it_was_first_used_with(job: Job) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=None, reason="r")
    with pytest.raises(EvidenceError, match="solve"):
        attach_views(
            job, root, _fallback_sheet(job, root), frame_version=None, sources=(), reason="r"
        )

    a, b = propose(job, features=9), propose(job, features=8)
    collect_evidence(job, a, metrics=None, sfm=SfmIdentity(node=None, sha256="a" * 64), reason="r")
    collect_evidence(job, b, metrics=None, sfm=OTHER_SFM, reason="r")
    first = attach_views(
        job, a, _fallback_sheet(job, a), frame_version=None, sources=(), reason="r"
    )

    assert first.renders[0].sfm == first.sfm
    with pytest.raises(EvidenceError, match="fallback frame"):
        attach_views(job, b, _fallback_sheet(job, b), frame_version=None, sources=(), reason="r")


def test_renders_of_different_solves_are_never_paired(
    job: Job, frame: ObjectFrame, solve: Solve
) -> None:
    _, a, b = _siblings(job, solve)
    attach_views(job, a, _sheet(job, frame, a), frame_version=1, sources=(), reason="r")
    eb = attach_views(job, b, _sheet(job, frame, b), frame_version=1, sources=(), reason="r")
    ea = latest_evidence(job, a)
    moved = eb.model_copy(
        update={"renders": (eb.renders[0].model_copy(update={"sfm": OTHER_SFM}),)}
    )

    pairs, notes = evidence_module._pair_renders(ea, moved)

    assert pairs == () and "solve" in notes[0]


def test_ancestors_and_descendants_are_not_called_parents(job: Job) -> None:
    root = propose(job)
    child = propose(job, parent=root, features=9)
    grandchild = propose(job, parent=child, features=8)
    for experiment in (root, grandchild):
        collect_evidence(job, experiment, metrics=None, reason="r")

    assert compare_evidence(job, root, grandchild).relation == "ancestor"
    assert compare_evidence(job, grandchild, root).relation == "descendant"


def test_reprojection_changes_match_the_source_and_are_not_duplicated(
    job: Job, solve: Solve
) -> None:
    _, a, b = _siblings(job, solve)
    attach_reprojection(job, a, _reprojection(solve.identity, {"0": 0.3}), reason="r")
    attach_reprojection(
        job,
        a,
        _reprojection(solve.identity, {"0": 0.6}),
        source="textured_mesh:meshroom",
        reason="r",
    )
    for missing in (0.5, 0.2):
        attach_reprojection(job, b, _reprojection(solve.identity, {"0": missing}), reason="r")

    (change,) = compare_evidence(job, a, b).reprojections

    assert (change.a, change.b) == ("reprojection-1", "reprojection-2")
    assert change.missing_a == pytest.approx(0.3) and change.missing_b == pytest.approx(0.2)


def test_malformed_ledger_entries_do_not_break_reading_evidence(job: Job) -> None:
    root = propose(job)
    evidence = collect_evidence(job, root, metrics=None, reason="r")
    with job.locked():
        job.log_event("server", EVIDENCE.action, "forged", {"experiment": root})
        job.log_event("server", EVIDENCE.action, "forged", {"experiment": root, "version": True})

    assert evidence_versions(job, root) == (evidence.version,)
    assert latest_evidence(job, root) == evidence


def test_only_a_delivered_sample_can_be_attached(job: Job, tmp_path: Path) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=None, reason="r")
    stray = job.paths.evidence_dir / "samples" / "999999-image.jpg"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(sample(job).path.read_bytes())
    fake = SampleResult(
        path=stray,
        width=64,
        height=48,
        images=("IMG_0.jpg",),
        images_used=1,
        image_budget=None,
        images_remaining=None,
        over_budget=False,
    )

    with pytest.raises(EvidenceError, match="not a delivered sample"):
        attach_image(job, root, fake, kind="photo", selection="s", reason="r")


def test_unreadable_references_are_reported_not_raised(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = propose(job)
    collect_evidence(job, root, metrics=None, reason="r")
    evidence = attach_image(job, root, sample(job), kind="photo", selection="s", reason="r")

    def denied(path: Path) -> str:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(evidence_module, "_sha256", denied)

    (problem,) = check_references(job, evidence)
    assert "unreadable" in problem and "Permission denied" in problem


def test_hashes_are_reused_until_the_file_changes(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "mesh.obj"
    path.write_bytes(b"v 0 0 0\n")
    hashed: list[Path] = []
    real = evidence_module._hash_file

    def counting(p: Path) -> str:
        hashed.append(p)
        return real(p)

    monkeypatch.setattr(evidence_module, "_hash_file", counting)
    first = evidence_module._sha256(path)
    assert evidence_module._sha256(path) == first and len(hashed) == 1

    path.write_bytes(b"v 1 1 1\nv 2 2 2\n")
    assert evidence_module._sha256(path) != first and len(hashed) == 2


def _frame_check() -> FrameCheck:
    return FrameCheck(
        frame_version=1,
        cloud="dense",
        points_checked=1000,
        share_threshold=0.5,
        min_points=50,
        inner_band=0.05,
        faces=(FaceCheck(face="front", beyond=500, inner=100, share=0.8, fraction=0.2, move=0.5),),
    )


def test_evidence_records_the_frame_check(job: Job) -> None:
    root = propose(job)
    check = _frame_check()

    evidence = collect_evidence(job, root, metrics=metrics(root), frame_check=check, reason="r")

    assert evidence.frame_check == check
    assert load_evidence(job, evidence.version).frame_check == check


def test_evidence_without_a_frame_check_loads(job: Job) -> None:
    root = propose(job)
    evidence = collect_evidence(job, root, metrics=metrics(root), reason="r")

    document = evidence.model_dump(mode="json", exclude={"frame_check"})

    assert Evidence.model_validate(document).frame_check is None


def test_attaching_evidence_keeps_the_frame_check(job: Job, solve: Solve) -> None:
    root = propose(job)
    check = _frame_check()
    collect_evidence(
        job, root, metrics=metrics(root), sfm=solve.identity, frame_check=check, reason="r"
    )

    attach_reprojection(job, root, _reprojection(solve.identity, {"0": 0.1}), reason="r")
    evidence = attach_image(
        job, root, sample(job), kind="photo", selection="the nearest photo", reason="r"
    )

    assert evidence.frame_check == check
    assert load_evidence(job, evidence.version).frame_check == check
