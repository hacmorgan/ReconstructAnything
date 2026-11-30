import hashlib
import os
from pathlib import Path

import pytest
from pruning_job import build_scenario, node_folder
from tuning_manifest import make_manifest
from two_objects import two_objects

from reconstruct_anything.deliverables import Source, cut_deliverables
from reconstruct_anything.evaluation.dense_cloud import write_ply
from reconstruct_anything.evaluation.evidence import Artefact, collect_evidence
from reconstruct_anything.evaluation.goals import PresenceGoal, set_goals
from reconstruct_anything.experiments import get_experiment
from reconstruct_anything.job import Approval, Job
from reconstruct_anything.report import (
    REPORT_WRITTEN,
    ExperimentNote,
    ReportContent,
    check_content,
    render_report,
    write_report,
)
from reconstruct_anything.storage.prune import end_job
from reconstruct_anything.tuning.commit import record_commit

CONTENT = ReportContent(
    summary="Experiment 2's preview kept the legs; nothing better came after it.",
    capture_advice=("Photograph the legs from knee height, 20 more shots around the stand.",),
    open_issues=("The resonators are thin and partly missing.",),
    experiment_notes=(ExperimentNote(experiment=3, note="downscale 8 ran out of memory anyway"),),
)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return build_scenario(tmp_path)


def _sections(text: str) -> dict[str, str]:
    parts = text.split("\n## ")
    return {p.split("\n", 1)[0]: p.split("\n", 1)[1] for p in parts[1:]}


def _with_evidence(job: Job, experiment: int) -> Path:
    fingerprint = dict(get_experiment(job, experiment).record.configuration.node_fingerprints)
    mesh = node_folder(job, "MeshFiltering_1", fingerprint["MeshFiltering_1"]) / "mesh.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    collect_evidence(
        job,
        experiment,
        metrics=None,
        artefacts=[Artefact.of(job, "mesh", mesh)],
        reason="numbers",
    )
    return mesh


def _approvals(job: Job) -> None:
    job.record_approval(
        Approval(
            subject="use 3 GPU hours more than planned",
            decision="approved",
            source="user (elicited)",
            timestamp=job.clock(),
            user_answer="approved in the dialog",
            evidence=("evidence 4: metrics", "Approve 3 more GPU hours?\nEstimate: 2.5 h"),
        ),
        reason="over the ask threshold",
    )
    job.record_approval(
        Approval(
            subject="drop the carpet photos",
            decision="declined",
            source="relayed by agent",
            timestamp=job.clock(),
            user_answer="no, keep them all",
        ),
        reason="curation changes the capture",
    )


def test_the_report_has_every_section_from_the_records_and_the_agents_words(job: Job):
    _with_evidence(job, 2)
    _approvals(job)
    set_goals(
        job,
        [PresenceGoal(id="legs", statement="the legs are there", part="legs")],
        stated="I want the legs",
        reason="the user said so",
    )
    end_job(job, best=2, outcome="capture-limited", reason="the legs never came")

    text = render_report(job, CONTENT)

    sections = _sections(text)
    assert list(sections) == [
        "Summary",
        "Best experiment and its artefacts",
        "Per-object deliverables",
        "Goals",
        "Lineage",
        "Approvals",
        "Tuning",
        "Capture advice",
        "Open issues",
        "Budget",
        "Storage",
    ]
    header = text.split("\n## ")[0]
    assert "**Best experiment**: 2" in header and "Capture-limited" in header
    assert CONTENT.summary in sections["Summary"]
    best = sections["Best experiment and its artefacts"]
    assert "Experiment 2 (kept)" in best and "| mesh:meshroom |" in best and "| present |" in best
    lineage = sections["Lineage"]
    assert "- **Experiment 1** (S1, evaluated, evidence-only)" in lineage
    assert "  - **Experiment 3** (S2, evaluated, evidence-only)" in lineage
    assert "Failure: out-of-gpu-memory" in lineage and "downscale 8 ran out of memory" in lineage
    assert "- **Experiment 6** (S1, proposed, active)" in lineage
    approvals = sections["Approvals"]
    assert "approved, user (elicited)" in approvals
    assert "  > Approve 3 more GPU hours?\n  > Estimate: 2.5 h" in approvals
    assert "Evidence cited: evidence 4: metrics" in approvals
    assert "declined, relayed by agent" in approvals and '"no, keep them all"' in approvals
    assert "legs" in sections["Goals"] and "no verdict recorded" in sections["Goals"]
    assert "knee height" in sections["Capture advice"]
    assert "resonators" in sections["Open issues"]
    assert "Pruned to evidence-only: 1, 3, 5" in sections["Storage"]
    assert "Auto-prune at the end: experiments 1, 3, 5 to evidence-only" in sections["Storage"]
    assert "None were cut." in sections["Per-object deliverables"]


def test_the_deliverables_are_listed_with_dimensions_and_previews(job: Job):
    scene = two_objects(gap=0.1)
    cloud = job.paths.root / "experiments" / "2" / "evaluation" / "fused.ply"
    write_ply(cloud, scene.points, scene.colors)
    cut_deliverables(
        job,
        scene.frame,
        [Source(2, "fused_dense_cloud", "meshroom", cloud)],
        ("object", 1),
        reason="the user wants each instrument",
    )

    section = _sections(render_report(job, CONTENT))["Per-object deliverables"]

    assert "### object" in section and "### neighbour-1" in section
    assert "plan-view lines through the gap" in section
    assert "- object | neighbour-1: normal (" in section
    assert "| `deliverables/1/object/fused_dense_cloud-meshroom-e2.ply` | experiment 2" in section
    assert "-plan.png`" in section and "-side.png`" in section
    assert "overview-plan.png" in section


def test_a_draft_before_the_end_says_so(job: Job):
    text = render_report(job, CONTENT)
    assert "not ended; this is a draft" in text
    assert "No best experiment has been named" in text


def test_writing_the_report_ledgers_its_hash_and_content(job: Job):
    path = write_report(job, CONTENT, reason="draft for the user")

    entry = job.ledger.entries()[-1]
    assert path == job.paths.report_file
    assert (entry.action, entry.reason) == (REPORT_WRITTEN, "draft for the user")
    assert entry.details["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert entry.details["content"]["summary"] == CONTENT.summary


def test_notes_on_unknown_experiments_are_refused(job: Job):
    content = CONTENT.model_copy(
        update={"experiment_notes": (ExperimentNote(experiment=9, note="x"),)}
    )
    with pytest.raises(ValueError, match=r"notes on experiments \[9\]"):
        render_report(job, content)


def test_a_refused_auto_prune_is_read_back_from_the_ledger(job: Job):
    from reconstruct_anything.experiments._procs import try_run_lock

    held = try_run_lock(job.paths.run_lock_file)
    try:
        ended = end_job(job, best=2, outcome="plateau", reason="no better")
    finally:
        os.close(held)
    assert ended.prune_refused

    header = render_report(job, CONTENT).split("\n## ")[0]
    assert "**Auto-prune**: not done (PruneRefusedError: an engine run holds" in header


def test_free_text_cannot_make_headings_or_break_list_items(job: Job):
    content = ReportContent(
        summary="Fine overall.\n# Not a heading\n> nor a quote",
        capture_advice=("Shoot the legs\n# again\nfrom below",),
        open_issues=("#3 is missing",),
    )

    text = render_report(job, content)

    sections = _sections(text)
    assert list(sections)[0] == "Summary" and "Not a heading" not in list(sections)
    assert "\\# Not a heading\n\\> nor a quote" in sections["Summary"]
    assert "- Shoot the legs # again from below" in sections["Capture advice"]
    assert "- \\#3 is missing" in sections["Open issues"]


def test_check_content_refuses_unknown_experiments(job: Job):
    content = CONTENT.model_copy(
        update={"experiment_notes": (ExperimentNote(experiment=9, note="x"),)}
    )
    with pytest.raises(ValueError, match=r"notes on experiments \[9\]"):
        check_content(job, content)
    check_content(job, CONTENT)


def test_report_lists_commits_next_to_approvals(job: Job):
    assert "No tuning commits" in _sections(render_report(job, CONTENT))["Tuning"]
    manifest = make_manifest(("min-consistent-cams", "max-sim"))
    record_commit(job, manifest, {"min-consistent-cams": 3, "max-sim": 0.4}, "keep the bow")
    text = _sections(render_report(job, CONTENT))
    assert "user, in the tuning viewer" in text["Tuning"]
    assert "min-consistent-cams" in text["Tuning"] and "0.4" in text["Tuning"]
    assert "keep the bow" in text["Tuning"]
    assert list(text).index("Tuning") == list(text).index("Approvals") + 1
