"""Deliverables and the report: cut the results per object, write the report, end the job.

- `cut_deliverables` cuts the chosen experiments' clouds and meshes to Object Frame targets
  (`deliverables.py`) and shows one sheet of the cuts (one image from the budget).
- `write_report` writes the report as the job stands (a draft until the job ends).
- `end_job` ends the job naming its best experiment and stop reason, auto-prunes failed and
  superseded experiments, and writes the report. Cut deliverables first: the prune deletes
  superseded experiments' outputs (cuts already made are copies and stay).
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ..capture.sampling import DEFAULT_MAX_SIDE, DEFAULT_QUALITY, deliver_sample
from ..deliverables import (
    CutParams,
    DeliverableSet,
    Source,
    SourceRole,
    check_deliverables,
    deliverables_sheet,
    plan_deliverables_prune,
    prepare_cut,
    prune_deliverables,
    record_cut,
)
from ..evaluation.evidence import latest_evidence
from ..evaluation.object_frame import OBJECT_FRAMES, ObjectFrame, accepted_object_frame
from ..experiments import get_experiment
from ..job import Job
from ..report import ExperimentNote, ReportContent, check_content, write_report
from ..storage.policy import format_bytes
from ..storage.prune import EndedJob, end_job
from ..storage.retention import StopReason
from ..tuning.commit import Commit, commit_by_seq, committed_max_sim, follow_ups
from .services import Services, image_result, known, tool_errors
from .tools_evaluation import Located, fusable, fused_cloud_with, locate
from .tools_experiments import ExperimentId
from .tools_job import JobId, Reason
from .tools_storage import plan_summary

logger = logging.getLogger(__name__)

TargetId = Literal["object"] | Annotated[int, Field(ge=1)]
Summary = Annotated[
    str, Field(min_length=1, description="What was made and how good it is, for the user.")
]
CaptureAdvice = Annotated[
    tuple[str, ...],
    Field(description="Specific reshoot advice, one item each; empty if the capture was fine."),
]
OpenIssues = Annotated[
    tuple[str, ...], Field(description="What is still wrong or unknown, one item each.")
]
Notes = Annotated[
    dict[int, str],
    Field(description="Your note on an experiment, by id, added to its line in the lineage."),
]


def _content(
    summary: str,
    capture_advice: tuple[str, ...],
    open_issues: tuple[str, ...],
    experiment_notes: dict[int, str],
) -> ReportContent:
    return ReportContent(
        summary=summary,
        capture_advice=capture_advice,
        open_issues=open_issues,
        experiment_notes=tuple(
            ExperimentNote(experiment=k, note=v) for k, v in sorted(experiment_notes.items())
        ),
    )


def _frame(job: Job, version: int | None) -> ObjectFrame:
    if version is None:
        accepted = accepted_object_frame(job)
        if accepted is None:
            raise ToolError("no object frame is accepted; accept one or name frame_version")
        return accepted
    recorded = OBJECT_FRAMES.recorded(job)
    if version not in recorded:
        raise ToolError(f"no object frame {version}; {known('object frames', recorded)}")
    return OBJECT_FRAMES.load(job, version)


def _fused_cloud(job: Job, located: Located, max_sim: float | None, *, make: bool) -> Path | None:
    """The fused cloud the agent sees in evidence. With a highest similarity cost (`_max_sim`)
    it is the cloud fused with it, made here if need be, so a cut never uses an older cloud."""
    if max_sim is None:
        evidence = latest_evidence(job, located.id)
        fused = next(
            (a for a in (evidence.artefacts if evidence else ()) if a.role == "fused_dense_cloud"),
            None,
        )
        if fused is not None or not make:
            return None if fused is None else fused.resolve(job)
    if not fusable(located):
        return None
    return fused_cloud_with(located, max_sim).path


def _max_sim(job: Job, located: Located, commit: Commit | None) -> float | None:
    """The highest similarity cost of the experiment's fused cloud in a cut: the commit the cut
    follows, if it holds one, else the experiment's committed one."""
    if commit is not None:
        held = follow_ups(commit).fused_cloud.get("max_sim")
        if held is not None:
            return held
    return committed_max_sim(job, located.id)


def _check_follows(job: Job, commit: Commit, experiments: list[int]) -> None:
    """ToolError unless an experiment cut is the commit's own or a child proposed from it."""
    for experiment in experiments:
        if experiment == commit.experiment:
            return
        try:
            named = get_experiment(job, experiment).record.tuning_commit
        except KeyError:
            continue
        if named == commit.seq:
            return
    raise ToolError(
        f"tuning commit #{commit.seq} was made on experiment {commit.experiment}; none of the "
        f"experiments cut ({sorted(experiments)}) is it or a child proposed with "
        f"tuning_commit={commit.seq}. Cut one of those, or leave tuning_commit out"
    )


def _reference(job: Job, located: Located, max_sim: float | None) -> Path:
    if located.outputs.engine == "meshroom":
        path = _fused_cloud(job, located, max_sim, make=True)
        what = "fused cloud (a finished Meshroom dense run's depth maps)"
    else:
        path = located.outputs.dense_cloud_ply
        what = "dense cloud (scene_dense.ply)"
    if path is None:
        raise ToolError(
            f"experiment {located.id}'s meshes need its {what} to measure max_cloud_distance "
            "against, and it has none"
        )
    return path


def _sources(
    job: Job,
    located: Located,
    roles: tuple[SourceRole, ...],
    max_sim: float | None,
    *,
    measured: bool = False,
) -> list[Source]:
    """The experiment's outputs to cut; with `measured`, each mesh with its reference cloud."""
    outputs = located.outputs
    found: list[Source] = []
    fused = (
        _fused_cloud(job, located, max_sim, make=False) if "fused_dense_cloud" in roles else None
    )
    candidates: list[tuple[SourceRole, str, Path | None]] = [
        ("fused_dense_cloud", "meshroom", fused),
        ("dense_cloud", outputs.engine, outputs.dense_cloud_ply),
        ("mesh", outputs.engine, outputs.mesh),
        ("textured_mesh", outputs.engine, outputs.textured_mesh),
    ]
    for role, engine, path in candidates:
        if role in roles and path is not None:
            mesh = role in ("mesh", "textured_mesh")
            reference = _reference(job, located, max_sim) if measured and mesh else None
            found.append(Source(located.id, role, engine, path, reference=reference))
    return found


def deliverables_summary(job: Job, recorded: DeliverableSet) -> dict[str, Any]:
    return {
        "version": recorded.version,
        "folder": recorded.folder,
        "frame_version": recorded.frame_version,
        "floor_cut": round(recorded.floor_cut, 5),
        "max_cloud_distance": recorded.params.max_cloud_distance,
        "tuning_commit": recorded.tuning_commit,
        "overview": recorded.overview.path,
        "deliverables": [
            {
                "label": d.label,
                "targets": list(d.targets),
                "method": d.method,
                "lines": [
                    {
                        "between": [line.first, line.second],
                        "angle_deg": round(line.angle_deg, 2),
                        "offset": round(line.offset, 5),
                        "gap": round(line.gap, 5),
                    }
                    for line in d.lines
                ],
                "files": [
                    {
                        "path": f.path,
                        "from": f"experiment {f.experiment} {f.role} ({f.engine})",
                        "points": f.points,
                        "faces": f.faces,
                        "dimensions_model_units": [round(v, 4) for v in f.dimensions],
                        "top_above_floor": round(f.top_above_floor, 4),
                        "previews": [f.plan_preview.path, f.side_preview.path],
                    }
                    for f in d.files
                ],
                "notes": list(d.notes),
            }
            for d in recorded.deliverables
        ],
        "notes": list(recorded.notes),
        "problems": list(check_deliverables(job, recorded)),
    }


def _ended_summary(ended: EndedJob) -> dict[str, Any]:
    return {
        "best": ended.best,
        "auto_prune": None if ended.prune is None else plan_summary(ended.prune.plan),
        "auto_prune_refused": ended.prune_refused,
    }


def register(server: MCPServer, services: Services) -> None:
    @server.tool(name="cut_deliverables", structured_output=False)
    @tool_errors
    def cut(
        job_id: JobId,
        reason: Reason,
        experiments: Annotated[
            list[ExperimentId],
            Field(
                min_length=1,
                description="The experiments whose outputs to cut (e.g. the best Meshroom run "
                "for its fused cloud and the best OpenMVS run for its meshes); all must be of "
                "the frame's solve.",
            ),
        ],
        targets: Annotated[
            tuple[TargetId, ...],
            Field(
                min_length=1,
                description="'object' and/or neighbour ids from the object frame; each gets "
                "its own cut (touching ones a combined cut).",
            ),
        ] = ("object",),
        roles: Annotated[
            tuple[SourceRole, ...],
            Field(min_length=1, description="Which outputs to cut, where an experiment has them."),
        ] = ("fused_dense_cloud", "dense_cloud", "mesh", "textured_mesh"),
        frame_version: Annotated[
            int | None, Field(ge=1, description="Default: the accepted object frame.")
        ] = None,
        margin: Annotated[
            float,
            Field(
                ge=0,
                le=0.5,
                description="Grow every target box by this share of its extent per side "
                "(when a cut misses parts outside the sparse box).",
            ),
        ] = 0.0,
        max_cloud_distance: Annotated[
            float | None,
            Field(
                gt=0,
                description="Keep a mesh face only when its centroid is this close to the "
                "reference cloud (a Meshroom mesh's fused cloud, an OpenMVS mesh's dense "
                "cloud). Default: the tuning commit's cut setting, if any; else no filter.",
            ),
        ] = None,
        tuning_commit: Annotated[
            int | None,
            Field(
                ge=1,
                description="The tuning.committed ledger sequence number this cut follows; "
                "recorded with the deliverables. One experiment cut must be the commit's own or "
                "a child proposed with it. Its max-sim, if any, sets the fused cloud cut and "
                "measured against.",
            ),
        ] = None,
        show: Annotated[
            bool, Field(description="Show one sheet of the cuts (one image from the budget).")
        ] = True,
        max_side: Annotated[int, Field(ge=256, le=DEFAULT_MAX_SIDE)] = DEFAULT_MAX_SIDE,
    ) -> list[Any] | dict[str, Any]:
        """Cut the experiments' dense clouds and meshes to each target, floor removed, in the
        SfM frame, keeping UVs and materials; written once under the job and never pruned.
        Targets whose boxes overlap are separated by a plan-view line through the gap
        between their footprints; touching targets are cut together and say so. Returns
        each file's dimensions and top-above-floor height (model units) and its previews."""
        job = services.job(job_id, read_only=True)
        frame = _frame(job, frame_version)
        chosen = list(dict.fromkeys(experiments))
        notes: list[str] = []
        commit = None
        if tuning_commit is not None:
            commit = commit_by_seq(job, tuning_commit)
            _check_follows(job, commit, chosen)
            committed = follow_ups(commit).cut
            if max_cloud_distance is None:
                max_cloud_distance = committed.get("max_cloud_distance")
                if max_cloud_distance is None:
                    notes.append(
                        f"commit #{tuning_commit} sets no cut value; no face filter applied"
                    )
        sources: list[Source] = []
        for experiment in chosen:
            located = locate(job, experiment)
            if located.sfm != frame.sfm:
                raise ToolError(
                    f"experiment {experiment} is of another solve than object frame "
                    f"{frame.version} ({frame.derived_from}); cut it with a frame of its own solve"
                )
            max_sim = _max_sim(job, located, commit)
            found = _sources(job, located, roles, max_sim, measured=max_cloud_distance is not None)
            if not found:
                raise ToolError(
                    f"experiment {experiment} has none of {', '.join(roles)} (a fused cloud "
                    "comes from get_evidence on a Meshroom dense run)"
                )
            meshroom = located.outputs.engine == "meshroom"
            uses_fused = any(
                s.role == "fused_dense_cloud" or (meshroom and s.reference is not None)
                for s in found
            )
            if uses_fused and max_sim is not None:
                notes.append(f"experiment {experiment}'s fused cloud applies max_sim {max_sim:g}")
            sources.extend(found)
        if max_cloud_distance is not None and not any(
            s.role in ("mesh", "textured_mesh") for s in sources
        ):
            notes.append(
                f"max_cloud_distance {max_cloud_distance:g} filtered nothing: no mesh was cut"
            )
        prepared = prepare_cut(
            job,
            frame,
            sources,
            targets,
            CutParams(margin=margin, max_cloud_distance=max_cloud_distance),
            policy=services.policy,
            tuning_commit=tuning_commit,
        )
        if notes:
            prepared = dataclasses.replace(prepared, notes=(*prepared.notes, *notes))
        recorded = record_cut(services.job(job_id), prepared, actor="agent", reason=reason)
        summary = deliverables_summary(job, recorded)
        if not show:
            return summary
        job = services.job(job_id)
        sample = deliver_sample(
            job,
            deliverables_sheet(job, recorded, max_side=max_side),
            "deliverables",
            tuple(d.label for d in recorded.deliverables),
            DEFAULT_QUALITY,
            f"deliverables {recorded.version}: {reason}",
            {"deliverables": recorded.version},
        )
        return image_result(sample, summary)

    @server.tool(name="write_report", structured_output=False)
    @tool_errors
    def write(
        job_id: JobId,
        reason: Reason,
        summary: Summary,
        capture_advice: CaptureAdvice = (),
        open_issues: OpenIssues = (),
        experiment_notes: Notes | None = None,
    ) -> dict[str, Any]:
        """Write the job's report (jobs://{job_id}/report) as the job stands: a draft until
        the job ends (end_job writes the final one). Replaces any earlier report."""
        job = services.job(job_id)
        content = _content(summary, capture_advice, open_issues, experiment_notes or {})
        path = write_report(job, content, reason=reason)
        return {"report": str(path), "resource": f"jobs://{job_id}/report"}

    @server.tool(name="end_job", structured_output=False)
    @tool_errors
    def end(
        job_id: JobId,
        reason: Reason,
        outcome: Annotated[
            StopReason,
            Field(
                description="satisfied (goals pass, evidence sufficient), budget-exhausted, "
                "plateau, or capture-limited (give capture_advice)."
            ),
        ],
        best: Annotated[
            int | None,
            Field(ge=1, description="The best experiment: its outputs are kept."),
        ],
        summary: Summary,
        capture_advice: CaptureAdvice = (),
        open_issues: OpenIssues = (),
        experiment_notes: Notes | None = None,
    ) -> dict[str, Any]:
        """End the job: name the best experiment and why the work stopped, auto-prune failed
        and superseded experiments to evidence-only (the best and pinned ones are kept), and
        write the final report. Refused while a run is in flight. Cut deliverables first."""
        content = _content(summary, capture_advice, open_issues, experiment_notes or {})
        job = services.job(job_id)
        check_content(job, content)
        ended = end_job(
            job,
            best=best,
            outcome=outcome,
            actor="agent",
            reason=reason,
            resolve_queued=services.experiments.resolve_queued,
        )
        result: dict[str, Any] = {"ended": True, "outcome": outcome, **_ended_summary(ended)}
        try:
            path = write_report(services.job(job_id), content, reason=reason)
        except Exception as err:  # the end stands; the report can be written again
            logger.warning("report after ending job %s failed", job_id, exc_info=True)
            result["report_error"] = (
                f"{type(err).__name__}: {err}; the job has ended; call write_report to write it"
            )
            return result
        result["report"] = str(path)
        result["resource"] = f"jobs://{job_id}/report"
        return result

    @server.tool(name="prune_deliverables", structured_output=False)
    @tool_errors
    def prune_cuts(
        job_id: JobId,
        reason: Reason,
        apply: Annotated[
            bool, Field(description="Delete. Without it this is a dry run that deletes nothing.")
        ] = False,
    ) -> dict[str, Any]:
        """Delete superseded deliverable sets: all but the latest and any a written report
        lists (their records stay). Deliverables are never pruned otherwise, so this is how
        their space is freed. A dry run unless apply=true."""
        job = services.job(job_id, read_only=not apply)
        plan = (
            prune_deliverables(job, actor="agent", reason=reason)
            if apply
            else plan_deliverables_prune(job)
        )
        return {
            "versions": list(plan.versions),
            "kept": list(plan.kept),
            "size": format_bytes(plan.bytes),
            **({} if apply else {"dry_run": "nothing deleted; call again with apply=true"}),
        }
