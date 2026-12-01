"""Evaluation tools: object frames, evidence, reprojection, renders, comparison and goals (spec 6).

Evidence is numbers-first: tier 1 (metrics and deltas from the parent, reprojection scores,
artefacts with their hashes, the failure) is computed over all the data at no image cost.
`get_evidence` defaults to it for a camera solve (S1), and to tier 2, which adds the fixed-view
sheet (one budgeted image, once per frame and solve), for a run that built a mesh or dense cloud;
a default tier 2 falls back to tier 1, with a note, when rendering is refused (a live run). Other
images come only on request, one budgeted image per call: a reprojection sample
(`get_reprojection`), chosen views (`render_view`), a same-view pair (`show_render_pair`).

Collecting an experiment's numbers locates its outputs from its run plan, measures on-object
shares against the accepted Object Frame when it is of the same solve, and, for a Meshroom run
with filtered depth maps, fuses them into the coloured dense cloud (kept as an artefact and
drawn in its renders). Bundles are re-collected when the accepted frame or the solve they were
measured against changes, or on request.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ..alicevision import Mesh, PointCloud, read_ply_points, read_sfm_json
from ..capture.sampling import DEFAULT_MAX_SIDE
from ..capture.segmenter import live_engine_jobs
from ..evaluation.dense_cloud import (
    DEPTH_NODE,
    FusedOutput,
    FusionError,
    fuse_run,
    fused_artefact,
)
from ..evaluation.engine_comparison import record_engine_comparison
from ..evaluation.evidence import (
    Artefact,
    Evidence,
    ReprojectionRecord,
    Tier,
    artefacts_from_outputs,
    attach_image,
    attach_reprojection,
    attach_views,
    check_references,
    collect_evidence,
    compare_evidence,
    latest_evidence,
    render_pair_sheet,
)
from ..evaluation.goals import (
    Goal,
    Verdict,
    current_goals,
    goal_checks,
    record_goal_verdict,
    set_goals,
)
from ..evaluation.metrics import evaluate_experiment
from ..evaluation.object_frame import (
    OBJECT_FRAMES,
    Adjustment,
    CameraRays,
    FrameCheck,
    FrameParams,
    ObjectFrame,
    SfmIdentity,
    accept_object_frame,
    accepted_frame_for,
    accepted_object_frame,
    adjust_object_frame,
    and_list,
    check_frame,
    frame_version_from_name,
    object_frame_sheet,
    propose_grown_frame,
    propose_object_frame,
)
from ..evaluation.outputs import RunOutputs, locate_outputs, read_run_mesh, run_folders
from ..evaluation.reprojection import Reprojection, reproject
from ..evaluation.views import (
    DEFAULT_VIEW_SET,
    FixedView,
    ViewFrame,
    ViewSet,
    job_fallback_frame,
    render_view_sheet,
)
from ..experiments import Evaluation, Experiment, ExperimentState, get_experiment
from ..experiments._procs import try_gpu_lock
from ..experiments.experiment import HypothesisHeld, record_evaluation
from ..job import Job, NotRecordedError
from ..render.cameras import cameras_from_sfm
from ..render.renderer import SceneRenderer
from ..tuning.commit import committed_max_sim
from .services import Services, image_result, known, tool_errors
from .tools_capture import solve_sfm_json
from .tools_experiments import ExperimentId
from .tools_job import READ_ONLY, JobId, Reason

MaxSide = Annotated[int, Field(ge=256, le=DEFAULT_MAX_SIDE, description="Longest side, px.")]
FrameVersion = Annotated[
    int | None,
    Field(ge=1, description="Object frame version; default: the accepted one, if of this solve."),
]
Geometry = Literal["mesh", "points", "both"]
PointsSource = Literal["auto", "fused", "dense", "sparse"]
WORST_SHOWN = 3
logger = logging.getLogger(__name__)
SEGMENTER_ON_GPU = (
    "a segmenter holds the GPU (a mask set being refined); call again once the mask set is made"
)
GpuWhileRunning = Annotated[
    bool,
    Field(
        description="Render on the GPU even while an engine run is live (it can run the run out "
        "of GPU memory); without it such a call is refused unless the server can render in "
        "software."
    ),
]


@dataclass(frozen=True)
class Located:
    """An experiment whose run has ended, with its outputs found through its run plan."""

    experiment: Experiment
    run_dir: Path
    folders: dict[str, Path]
    outputs: RunOutputs
    sfm: SfmIdentity | None

    @property
    def id(self) -> int:
        return self.experiment.id

    @property
    def derived_from(self) -> str:
        return f"experiment {self.id}'s sparse reconstruction"

    def sfm_json(self) -> Path:
        if self.outputs.sfm_json is None:
            why = "; ".join(r for _, r in self.outputs.unavailable) or "no SfM in its graph"
            raise ToolError(f"experiment {self.id} has no SfM output: {why}")
        return self.outputs.sfm_json


def locate(job: Job, experiment_id: int) -> Located:
    experiment = get_experiment(job, experiment_id)
    if experiment.state == ExperimentState.RUNNING:
        raise ToolError(
            f"experiment {experiment_id} is still running; wait_for_experiment until it ends"
        )
    if experiment.run is None:
        raise ToolError(
            f"experiment {experiment_id} is {experiment.state} and never ran, so it has no "
            "outputs to evaluate"
        )
    run_dir = Path(experiment.run.run_dir)
    try:
        folders = run_folders(run_dir)
    except FileNotFoundError as err:
        raise ToolError(f"experiment {experiment_id}'s outputs cannot be found: {err}") from None
    outputs = locate_outputs(folders)
    sfm = None if outputs.sfm_json is None else SfmIdentity.of_file(outputs.sfm_json)
    return Located(experiment, run_dir, folders, outputs, sfm)


def frame_of(job: Job, located: Located, version: int | None) -> ObjectFrame | None:
    """The named frame, which must be of the experiment's solve, or the accepted one if it is."""
    if version is None:
        return None if located.sfm is None else accepted_frame_for(job, located.sfm)
    recorded = OBJECT_FRAMES.recorded(job)
    if version not in recorded:
        raise ToolError(f"no object frame {version}; {known('object frames', recorded)}")
    frame = OBJECT_FRAMES.load(job, version)
    if frame.sfm != located.sfm:
        raise ToolError(
            f"object frame {version} was derived from {frame.derived_from}, another solve than "
            f"experiment {located.id}'s; its box means nothing there. Propose a frame from "
            f"experiment {located.id} (propose_object_frame)"
        )
    return frame


def bounding_frame(job: Job, located: Located) -> ObjectFrame | None:
    """The frame that bounded the run's Meshing, when it had one, else the accepted frame
    (deliverables are cut to it); None when the frame is not of the run's solve.

    Raises `NotRecordedError` when the configured frame is not recorded, and `ValueError` when
    its name is not a frame's or its document cannot be read."""
    bounds = located.experiment.record.configuration.object_frame
    if bounds is None:
        return frame_of(job, located, None)
    version = frame_version_from_name(bounds.frame)
    if version is None:
        raise ValueError(f"the run was bounded by {bounds.frame!r}, which is not a frame's name")
    frame = OBJECT_FRAMES.load(job, version)
    return frame if located.sfm is not None and frame.sfm == located.sfm else None


# --- summaries ------------------------------------------------------------------------------


def frame_summary(job: Job, frame: ObjectFrame) -> dict[str, Any]:
    accepted = accepted_object_frame(job)
    return {
        "version": frame.version,
        "accepted": accepted is not None and accepted.version == frame.version,
        "derived_from": frame.derived_from,
        "sfm_node": frame.sfm.node,
        "parent": frame.parent,
        "adjustments": [a.model_dump(mode="json") for a in frame.adjustments],
        "dimensions_model_units": [round(d, 4) for d in frame.dimensions],
        "top_above_floor": round(frame.points_top_above_floor, 4),
        "box_floor_gap": round(frame.box_floor_gap, 4),
        "points_reach_floor": frame.points_reach_floor,
        "neighbours": [
            {
                "id": n.id,
                "points": n.points,
                "side": n.side,
                "gap": round(n.gap, 4),
                "inside_share": round(n.inside_share, 3),
            }
            for n in frame.neighbours
        ],
        "notes": [{"kind": n.kind, "text": n.text, "warn": n.warn} for n in frame.notes()],
    }


def _scores(report: Reprojection) -> dict[str, Any]:
    scores = report.scores
    missing = [s.missing for s in scores.values()]
    agreement = [s.agreement for s in scores.values()]
    return {
        "scored": report.scored,
        "note": report.note,
        "mask_set": None
        if report.mask_set is None
        else {
            "version": report.mask_set.version,
            "name": report.mask_set.name,
            "method": report.mask_set.method,
        },
        "targets": list(report.targets),
        "clip_notes": list(report.clip_notes),
        "cameras": len(report.cameras),
        "scored_cameras": len(scores),
        "mean_missing": round(float(np.mean(missing)), 4) if missing else None,
        "mean_agreement": round(float(np.mean(agreement)), 4) if agreement else None,
        "worst": [
            {
                "view": v,
                "missing": round(scores[v].missing, 4),
                "agreement": round(scores[v].agreement, 4),
            }
            for v in report.worst(WORST_SHOWN)
        ],
        "relative_only": report.mask_set is not None and report.mask_set.method == "projection",
    }


def _reprojection_line(record: ReprojectionRecord) -> dict[str, Any]:
    return {"id": record.id, "source": record.source, **_scores(record.report)}


def _frame_check_summary(check: FrameCheck | None) -> dict[str, Any] | None:
    if check is None:
        return None
    return {
        "frame_version": check.frame_version,
        "cloud": check.cloud,
        "proposed_version": check.proposed_version,
        "points_checked": check.points_checked,
        "region_points": check.region_points,
        "sampled_stride": check.sampled_stride,
        "faces": [
            {
                "face": f.face,
                "beyond": f.beyond,
                "share": round(f.share, 4),
                "fraction": round(f.fraction, 4),
                "move": round(f.move, 4),
                "capped": f.capped,
            }
            for f in check.faces
            if f.flagged
        ],
    }


def _frame_check_note(check: FrameCheck, *, openmvs: bool, accepted: bool) -> str:
    flagged = [f for f in check.faces if f.flagged]
    names = and_list([f.face for f in flagged])
    moves = ", ".join(
        f"{f.face} out by {'at least ' if f.capped else ''}{f.move:.4f} ({f.fraction:.0%})"
        for f in flagged
    )
    then = "cut the deliverables again" if openmvs else "re-run Meshing"
    proposal = (
        f"object frame {check.proposed_version}, which moves {moves}, is already accepted; {then}"
        if accepted
        else f"proposed object frame {check.proposed_version}, which moves {moves}; accept it "
        f"(accept_object_frame) or adjust it, then {then}"
    )
    return (
        f"the dense cloud runs out through the {names} {'face' if len(flagged) == 1 else 'faces'} "
        f"of object frame {check.frame_version}: {proposal}"
    )


def _degenerate_check_note(check: FrameCheck) -> str:
    return (
        f"frame check: only {check.region_points} cloud points fall near object frame "
        f"{check.frame_version}; the cloud and the frame may not match"
    )


def evidence_summary(job: Job, evidence: Evidence, tier: Tier) -> dict[str, Any]:
    shown = evidence.at_tier(tier)
    metrics = evidence.metrics
    summary: dict[str, Any] = {
        "experiment": evidence.experiment,
        "evidence": evidence.version,
        "tier": tier,
        "state": evidence.state,
        "stage_reached": evidence.stage_reached,
        "failure": evidence.failure.model_dump(mode="json") if evidence.failure else None,
        "metrics": shown.headline(),
        "deltas": None
        if metrics is None or metrics.deltas is None
        else metrics.deltas.model_dump(mode="json"),
        "deltas_absent": None if metrics is None else metrics.deltas_absent,
        "run_warnings": [] if metrics is None else list(metrics.warnings),
        "measured_against": {
            "object_frame": evidence.frame_version,
            "sfm_node": None if evidence.sfm is None else evidence.sfm.node,
        },
        "artefacts": [
            {"key": a.key, "path": a.path, "megabytes": round(a.bytes / 1e6, 2)}
            for a in evidence.artefacts
        ],
        "reprojections": [_reprojection_line(r) for r in shown.reprojections],
        "sampling": shown.sampling_note(),
        "reference_problems": list(check_references(job, evidence)),
        "frame_check": _frame_check_summary(evidence.frame_check),
    }
    if tier >= 2:
        summary["renders"] = [
            {
                "id": r.id,
                "frame": f"object frame {r.frame_version}" if r.frame_version else "fallback",
                "kinds": list(r.kinds),
                "sources": list(r.sources),
                "empty_views": list(r.empty_views),
                "sheet": r.sheet.path,
            }
            for r in shown.renders
        ]
    if tier >= 3:
        summary["images"] = [
            {"id": i.id, "kind": i.kind, "shows": list(i.shows), "selection": i.selection}
            for i in shown.images
        ]
    hidden = len(evidence.sampled()) - len(shown.sampled())
    if hidden:
        summary["above_this_tier"] = f"{hidden} image item(s); ask for a higher tier to list them"
    return summary


# --- geometry -------------------------------------------------------------------------------


def _fused(evidence: Evidence | None) -> Artefact | None:
    if evidence is None:
        return None
    return next((a for a in evidence.artefacts if a.role == "fused_dense_cloud"), None)


def built_surface(located: Located, evidence: Evidence) -> bool:
    """Whether the run made a surface the fixed-view sheet can draw: a mesh, OpenMVS's dense
    cloud or the fused cloud. Meshroom's densePointCloud.abc is not drawn, so it does not count."""
    outputs = located.outputs
    made = (outputs.mesh, outputs.textured_mesh, outputs.dense_cloud_ply)
    return any(p is not None for p in made) or _fused(evidence) is not None


def load_points(
    job: Job, located: Located, evidence: Evidence | None, source: PointsSource
) -> tuple[PointCloud, str]:
    """A point cloud to draw and its artefact key: by default the fused dense cloud, else the
    engine's dense cloud in the SfM frame, else the sparse points."""
    fused = _fused(evidence)
    dense = located.outputs.dense_cloud_ply
    if source in ("auto", "fused") and fused is not None:
        return read_ply_points(fused.resolve(job)), fused.key
    if source in ("auto", "dense") and dense is not None:
        return read_ply_points(dense), f"dense_cloud:{located.outputs.engine}"
    if source in ("auto", "sparse"):
        sfm = read_sfm_json(located.sfm_json())
        return PointCloud(sfm.landmarks, sfm.landmark_colors), "sfm:meshroom"
    raise ToolError(
        f"experiment {located.id} has no {source} point cloud"
        + ("" if fused is not None else "; a fused cloud needs a Meshroom run's depth maps")
    )


IGNORES_COMMIT = "the fused cloud in this bundle ignores the commit"


def _fusion_failure(job: Job, located: Located, err: FusionError) -> str:
    if committed_max_sim(job, located.id) is None:
        return str(err)
    return f"the committed max_sim cloud could not be made: {err}"


def fusable(located: Located) -> bool:
    """A Meshroom dense run that did not fail: its filtered depth maps can be fused."""
    return (
        located.outputs.engine == "meshroom"
        and DEPTH_NODE in located.folders
        and located.experiment.failure is None
    )


def fused_cloud_with(located: Located, max_sim: float | None) -> FusedOutput:
    """The run's fused cloud with this highest similarity cost, made once (`fuse_run`);
    FusionError if it cannot be made."""
    return fuse_run(located.run_dir, max_sim=max_sim)


def committed_fused_cloud(job: Job, located: Located) -> FusedOutput:
    """The run's fused cloud with the experiment's committed highest similarity cost."""
    return fused_cloud_with(located, committed_max_sim(job, located.id))


def load_mesh(located: Located) -> tuple[Mesh, str]:
    mesh = read_run_mesh(located.outputs)
    if mesh is None:
        raise ToolError(
            f"experiment {located.id} has no mesh (stage {located.experiment.record.stage}); "
            "draw its points instead"
        )
    return mesh, f"mesh:{located.outputs.engine}"


def view_frame(job: Job, located: Located, frame: ObjectFrame | None) -> ViewFrame:
    if frame is not None:
        return ViewFrame.from_box(frame)
    sfm = read_sfm_json(located.sfm_json())
    return job_fallback_frame(
        job, sfm.landmarks, cameras_from_sfm(sfm), derived_from=located.derived_from
    )


def register(server: MCPServer, services: Services) -> None:
    install = services.experiments.install

    def render_refusal(job: Job, gpu_while_running: bool) -> str | None:
        """Why a render would be refused now (no renderer, a live run, a segmenter on the GPU),
        if it would. The GPU lock is only probed: `renderer` takes it to draw."""
        if services.renderer is None:
            return "this server has no renderer, so it cannot draw images"
        live = live_engine_jobs(services.jobs_root)
        if live and services.software_renderer is not None:
            return None
        if live and not gpu_while_running:
            return (
                f"an engine run is live (job {', '.join(live)}); rendering on the GPU beside it "
                "can run the run out of GPU memory. Wait for it (wait_for_experiment), or call "
                "again with gpu_while_running=true to accept that risk"
            )
        fd = try_gpu_lock(job.paths.gpu_lock_file, exclusive=False)
        if fd is None:
            return SEGMENTER_ON_GPU
        os.close(fd)
        return None

    @contextmanager
    def renderer(job: Job, gpu_while_running: bool) -> Iterator[tuple[SceneRenderer, str]]:
        """A renderer for one call, and where it draws.

        While any engine run on this machine is live, rendering in software when the server
        has a software renderer; otherwise refused unless the agent accepts the risk (a render
        beside a running DepthMap can run it out of GPU memory on a small card). The GPU lock
        is held shared while drawing on the GPU, so a segmenter never overlaps it.
        """
        refused = render_refusal(job, gpu_while_running)
        if refused is not None:
            raise ToolError(refused)
        assert services.renderer is not None
        live = live_engine_jobs(services.jobs_root)
        if live and services.software_renderer is not None:
            with services.software_renderer() as made:
                yield made, f"software (an engine run is live: job {', '.join(live)})"
            return
        fd = try_gpu_lock(job.paths.gpu_lock_file, exclusive=False)
        if fd is None:
            raise ToolError(SEGMENTER_ON_GPU)
        try:
            with services.renderer() as made:
                yield (
                    made,
                    "gpu"
                    + (
                        f" (beside the live run of job {', '.join(live)}, as asked)" if live else ""
                    ),
                )
        finally:
            os.close(fd)

    def collect(
        job: Job, located: Located, reason: str, *, fuse: bool
    ) -> tuple[Evidence, list[str]]:
        notes: list[str] = []
        frame = frame_of(job, located, None)
        metrics = evaluate_experiment(job, located.id, region=frame, install=install)
        artefacts = list(artefacts_from_outputs(job, located.outputs))
        cloud: tuple[Path, str] | None = None
        if located.outputs.dense_cloud_ply is not None:
            cloud = (located.outputs.dense_cloud_ply, f"dense_cloud:{located.outputs.engine}")
        if fuse and fusable(located):
            try:
                fused = committed_fused_cloud(job, located)
                artefacts.append(fused_artefact(job, fused))
                cloud = (fused.path, "fused_dense_cloud:meshroom")
            except FusionError as err:
                notes.append(f"no fused dense cloud: {_fusion_failure(job, located, err)}")
        frame_check: FrameCheck | None = None
        if cloud is not None:
            path, key = cloud
            bounding: ObjectFrame | None = None
            points: np.ndarray | None = None
            try:
                bounding = bounding_frame(job, located)
                if bounding is not None:
                    points = read_ply_points(path).points
            # ValueError covers a frame name that is not one, a frame document that fails to
            # load (the store wraps its ValidationError) and OutputFormatError from the read.
            except (NotRecordedError, ValueError, OSError) as err:
                what = "the bounding object frame" if bounding is None else "the dense cloud"
                notes.append(f"no frame check: {what} cannot be read: {err}")
            if bounding is not None and points is not None:
                frame_check = check_frame(
                    bounding, points, cloud=key, frame_version=bounding.version
                )
                if frame_check.degenerate:
                    notes.append(_degenerate_check_note(frame_check))
                proposed = propose_grown_frame(
                    job,
                    bounding,
                    frame_check,
                    reason=f"dense-cloud check of experiment {located.id}",
                )
                if proposed is not None:
                    frame_check = frame_check.model_copy(
                        update={"proposed_version": proposed.version}
                    )
                    accepted = accepted_object_frame(job)
                    notes.append(
                        _frame_check_note(
                            frame_check,
                            openmvs=located.outputs.engine == "openmvs",
                            accepted=accepted is not None and accepted.version == proposed.version,
                        )
                    )
        evidence = collect_evidence(
            job,
            located.id,
            metrics=metrics,
            frame_version=None if frame is None else frame.version,
            sfm=located.sfm,
            frame_check=frame_check,
            artefacts=artefacts,
            reason=reason,
        )
        notes.insert(0, f"collected experiment {located.id}'s evidence (v{evidence.version})")
        return evidence, notes

    def current_evidence(
        job: Job, located: Located, reason: str, *, refresh: bool = False, fuse: bool = True
    ) -> tuple[Evidence, list[str]]:
        """The experiment's bundle, collected first when there is none, it was measured
        against another frame or solve, or it lacks the fused cloud a fusion can now make
        (or its fused cloud predates the experiment's committed highest similarity cost).
        The notes say what was collected or why there is no fused cloud."""
        latest = latest_evidence(job, located.id)
        frame = frame_of(job, located, None)
        stale = latest is None or (
            latest.sfm != located.sfm
            or latest.frame_version != (None if frame is None else frame.version)
        )
        if refresh or stale:
            return collect(job, located, reason, fuse=fuse)
        assert latest is not None
        if not (fuse and fusable(located)):
            return latest, []
        fused = _fused(latest)
        max_sim = committed_max_sim(job, located.id)
        if fused is not None and max_sim is None:
            return latest, []
        try:
            made = fuse_run(located.run_dir, max_sim=max_sim)
        except FusionError as err:
            if fused is not None:
                # The bundle's cloud predates the commit: never let it pass as current.
                return latest, [f"{_fusion_failure(job, located, err)}; {IGNORES_COMMIT}"]
            return latest, [f"no fused dense cloud: {_fusion_failure(job, located, err)}"]
        if fused is not None and fused.resolve(job).resolve() == made.path.resolve():
            return latest, []
        evidence, notes = collect(job, located, reason, fuse=True)
        what = "fused the run's depth maps into a dense cloud"
        if max_sim is not None:
            what += f" with the committed highest similarity cost {max_sim:g}"
        return evidence, [*notes, what]

    # --- object frames ---

    @server.tool(name="propose_object_frame", structured_output=False)
    @tool_errors
    def propose_frame(
        job_id: JobId,
        experiment: ExperimentId,
        reason: Reason,
        params: Annotated[
            FrameParams | None,
            Field(description="Derivation settings; default ones unless re-deriving."),
        ] = None,
        gpu_while_running: GpuWhileRunning = False,
    ) -> list[Any]:
        """Derive an Object Frame (an oriented box around the object, with the floor and
        neighbouring objects) from an experiment's sparse reconstruction, record it and show
        one annotated sheet (top, front, right; one image). Notes say what to check: legs
        not reconstructed, an overhanging neighbour, the whole scene in one cluster."""
        job = services.job(job_id)
        located = locate(job, experiment)
        sfm_json = located.sfm_json()
        sfm = read_sfm_json(sfm_json)
        with renderer(job, gpu_while_running) as (drawing, rendered_on):
            proposal = propose_object_frame(
                job,
                drawing,
                PointCloud(sfm.landmarks, sfm.landmark_colors),
                CameraRays.from_sfm(sfm),
                sfm=SfmIdentity.of_file(sfm_json),
                derived_from=located.derived_from,
                params=params,
                reason=reason,
            )
        return image_result(
            proposal.sheet,
            {"object_frame": frame_summary(job, proposal.frame), "rendered_on": rendered_on},
        )

    @server.tool(name="adjust_object_frame", structured_output=False)
    @tool_errors
    def adjust_frame(
        job_id: JobId,
        version: Annotated[int, Field(ge=1, description="The frame version to adjust.")],
        adjustments: Annotated[
            list[Adjustment],
            Field(
                min_length=1,
                description="Move a face by a share of the box's extent (out positive), take "
                "in a neighbour, or lower the bottom to the floor.",
            ),
        ],
        reason: Reason,
        experiment: Annotated[
            int | None,
            Field(
                ge=1,
                description="The experiment whose SfM the frame was derived from, "
                "if its solve is no longer in the job cache.",
            ),
        ] = None,
        show: Annotated[bool, Field(description="Show the adjusted sheet (one image).")] = True,
        gpu_while_running: GpuWhileRunning = False,
    ) -> list[Any] | dict[str, Any]:
        """Record a new frame version with the adjustments applied, in the object's own terms
        (faces as seen from the front), and show it."""
        job = services.job(job_id)
        recorded = OBJECT_FRAMES.recorded(job)
        if version not in recorded:
            raise ToolError(f"no object frame {version}; {known('object frames', recorded)}")
        frame = adjust_object_frame(job, version, adjustments, reason=reason)
        details = {"object_frame": frame_summary(job, frame)}
        if not show:
            return details
        sfm = read_sfm_json(solve_sfm_json(job, frame, experiment))
        with renderer(job, gpu_while_running) as (drawing, rendered_on):
            sheet = object_frame_sheet(
                job,
                drawing,
                frame,
                PointCloud(sfm.landmarks, sfm.landmark_colors),
                reason=f"object frame {frame.version} after adjusting: {reason}",
            )
        return image_result(sheet, {**details, "rendered_on": rendered_on})

    @server.tool(name="accept_object_frame", structured_output=False)
    @tool_errors
    def accept_frame(
        job_id: JobId,
        version: Annotated[int, Field(ge=1, description="The frame version to accept.")],
        reason: Reason,
    ) -> dict[str, Any]:
        """Accept a frame version: it frames the fixed views, bounds meshing and on-object
        metrics for experiments of its solve, and mask sets are made from it."""
        job = services.job(job_id)
        recorded = OBJECT_FRAMES.recorded(job)
        if version not in recorded:
            raise ToolError(f"no object frame {version}; {known('object frames', recorded)}")
        frame = accept_object_frame(job, version, reason=reason)
        return {
            "object_frame": frame_summary(services.job(job_id, read_only=True), frame),
            "next": "create_mask_set, or pass object_frame to propose_experiment for "
            "experiments of this solve",
        }

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def list_object_frames(job_id: JobId) -> dict[str, Any]:
        """Every recorded Object Frame version, which one is accepted, its dimensions (model
        units: there is no scale), neighbours and notes."""
        job = services.job(job_id, read_only=True)
        frames = OBJECT_FRAMES.list(job).documents
        return {"job": job.id, "object_frames": [frame_summary(job, f) for f in frames]}

    # --- evidence ---

    @server.tool(structured_output=False)
    @tool_errors
    def get_evidence(
        job_id: JobId,
        experiment: ExperimentId,
        reason: Reason,
        tier: Annotated[
            Tier | None,
            Field(
                description="1: numbers only (no image). 2: also the fixed-view sheet of mesh "
                "and points (one image, rendered if not yet shown on the current frame). 3: "
                "also list targeted images already taken. Default: 2 for a run that built a "
                "surface (a mesh or dense cloud: S2-S4, either engine), 1 for a camera solve "
                "(S1); a default 2 falls back to 1 when rendering is refused."
            ),
        ] = None,
        refresh: Annotated[
            bool, Field(description="Measure the outputs again even if nothing changed.")
        ] = False,
        fuse_depth_maps: Annotated[
            bool,
            Field(
                description="For a Meshroom dense run, fuse its filtered depth maps into a "
                "coloured cloud (it keeps thin, weakly seen parts); made once per run."
            ),
        ] = True,
        rerender: Annotated[
            bool, Field(description="Tier 2: render the sheet again even if already shown.")
        ] = False,
        max_side: MaxSide = DEFAULT_MAX_SIDE,
        gpu_while_running: GpuWhileRunning = False,
    ) -> list[Any] | dict[str, Any]:
        """An experiment's evidence, numbers first: stage metrics and their deltas from the
        parent, reprojection scores, artefacts (mesh, dense and fused clouds) and the failure,
        computed over all the data. Collected (and ledgered) when first asked or when the
        accepted frame changes. By default a run that built a surface also brings its
        fixed-view sheet (tier 2, once per frame and solve); a camera solve brings numbers
        only."""
        job = services.job(job_id)
        located = locate(job, experiment)
        evidence, notes = current_evidence(
            job, located, reason, refresh=refresh, fuse=fuse_depth_maps
        )
        defaulted = tier is None
        if tier is None:
            tier = 2 if built_surface(located, evidence) else 1
        if tier < 2:
            return {**evidence_summary(job, evidence, tier), "notes": notes}
        frame = frame_of(job, located, None)
        version = None if frame is None else frame.version
        shown = [r for r in evidence.renders if r.frame_version == version and r.sfm == located.sfm]
        if shown and not rerender:
            notes.append(
                f"the fixed views on this frame were already shown ({shown[-1].id}); no image "
                "sent. Pass rerender=true to see them again (one image)"
            )
            return {**evidence_summary(job, evidence, tier), "notes": notes}

        def draw() -> tuple[Any, list[str], str]:
            mesh = points = None
            sources = []
            if located.outputs.mesh is not None:
                mesh, key = load_mesh(located)
                sources.append(key)
            dense = _fused(evidence) is not None or located.outputs.dense_cloud_ply is not None
            if located.outputs.mesh is None or dense:
                points, key = load_points(job, located, evidence, "auto")
                sources.append(key)
            with renderer(job, gpu_while_running) as (drawing, rendered_on):
                sheet = render_view_sheet(
                    job,
                    drawing,
                    view_frame(job, located, frame),
                    mesh=mesh,
                    points=points,
                    experiment=experiment,
                    max_side=max_side,
                    reason=reason,
                )
            return sheet, sources, rendered_on

        if not defaulted:
            sheet, sources, rendered_on = draw()
        else:
            # Asked for no tier, the agent still gets the numbers when the sheet cannot be made.
            why = render_refusal(job, gpu_while_running)
            if why is None:
                try:
                    sheet, sources, rendered_on = draw()
                except Exception as err:
                    logger.warning("default fixed-view sheet not made: %s", err, exc_info=True)
                    why = str(err) or type(err).__name__
            if why is not None:
                notes.append(f"numbers only (tier 1), not the default sheet (tier 2): {why}")
                return {**evidence_summary(job, evidence, 1), "notes": notes}
        evidence = attach_views(
            job, experiment, sheet, frame_version=version, sources=sources, reason=reason
        )
        summary = evidence_summary(job, evidence, tier)
        return image_result(sheet.sample, {**summary, "notes": notes, "rendered_on": rendered_on})

    @server.tool(name="record_evaluation", structured_output=False)
    @tool_errors
    def evaluate(
        job_id: JobId,
        experiment: ExperimentId,
        hypothesis_held: Annotated[
            HypothesisHeld, Field(description="Whether the experiment's hypothesis held.")
        ],
        reason: Reason,
    ) -> dict[str, Any]:
        """Mark a finished run evaluated, with its headline metrics (from its evidence) and
        the agent's judgement of its hypothesis. An S3 run needs an evaluated S2 preview."""
        job = services.job(job_id)
        located = locate(job, experiment)
        evidence, notes = current_evidence(job, located, reason)
        metrics = evidence.metrics
        evaluation = (
            Evaluation(hypothesis_held=hypothesis_held)
            if metrics is None
            else metrics.evaluation(hypothesis_held)
        )
        done = record_evaluation(job, experiment, evaluation, reason=reason)
        return {
            "experiment": experiment,
            "state": done.state,
            "hypothesis_held": hypothesis_held,
            "evidence": evidence.version,
            "metrics": dict(evaluation.metrics),
            "notes": notes,
        }

    @server.tool(structured_output=False)
    @tool_errors
    def get_reprojection(
        job_id: JobId,
        experiment: ExperimentId,
        reason: Reason,
        mask_set: Annotated[
            int | None,
            Field(
                ge=1,
                description="Score against this mask set (of the experiment's "
                "solve); without one, overlays only.",
            ),
        ] = None,
        frame_version: FrameVersion = None,
        textured: Annotated[bool, Field(description="Reproject the textured mesh.")] = False,
        sample: Annotated[
            bool,
            Field(
                description="Show the composited sample: 4 spread cameras and the 2 "
                "worst (one image). Scores are recorded either way."
            ),
        ] = True,
        max_side: MaxSide = DEFAULT_MAX_SIDE,
        gpu_while_running: GpuWhileRunning = False,
    ) -> list[Any] | dict[str, Any]:
        """Render the experiment's mesh from every solved camera and compare it with the
        photos: with a mask set, per-camera silhouette agreement and "present in photo,
        missing in model" (the signal for lost legs or keys); otherwise overlays only.
        Scores are added to the experiment's evidence."""
        job = services.job(job_id)
        located = locate(job, experiment)
        frame = frame_of(job, located, frame_version)
        mesh = read_run_mesh(located.outputs, textured=textured)
        role = "textured_mesh" if textured else "mesh"
        if mesh is None:
            raise ToolError(f"experiment {experiment} has no {role.replace('_', ' ')}")
        _, evidence_notes = current_evidence(job, located, reason)
        with renderer(job, gpu_while_running) as (drawing, rendered_on):
            report = reproject(
                job,
                drawing,
                mesh,
                located.sfm_json(),
                mask_set=mask_set,
                frame_version=None if mask_set is not None or frame is None else frame.version,
                experiment=experiment,
                sample=sample,
                max_side=max_side,
                reason=reason,
            )
        evidence = attach_reprojection(
            job, experiment, report, source=f"{role}:{located.outputs.engine}", reason=reason
        )
        details = {
            "experiment": experiment,
            "evidence": evidence.version,
            "reprojection": evidence.reprojections[-1].id,
            **_scores(report),
            "picks": [{"view": p.view_id, "why": p.reason} for p in report.picks],
            "rendered_on": rendered_on,
            "evidence_notes": evidence_notes,
        }
        if report.sample is None:
            return details
        return image_result(report.sample, details)

    @server.tool(structured_output=False)
    @tool_errors
    def render_view(
        job_id: JobId,
        experiment: ExperimentId,
        reason: Reason,
        views: Annotated[
            list[str] | None,
            Field(
                description="Fixed views by name; default: all of them. Names: "
                + ", ".join(v.name for v in DEFAULT_VIEW_SET.views)
            ),
        ] = None,
        custom_views: Annotated[
            tuple[FixedView, ...],
            Field(
                description="Extra views on the same frame: azimuth from the front "
                "towards the right side, elevation, and aim height within the box."
            ),
        ] = (),
        geometry: Geometry = "mesh",
        points: Annotated[
            PointsSource, Field(description="Which cloud to draw; auto prefers the fused one.")
        ] = "auto",
        frame_version: FrameVersion = None,
        max_side: MaxSide = DEFAULT_MAX_SIDE,
        gpu_while_running: GpuWhileRunning = False,
    ) -> list[Any]:
        """A targeted render (tier 3): chosen views of the mesh and/or a point cloud, framed
        on the object frame (or the job's fallback frame), as one image added to the
        experiment's evidence."""
        job = services.job(job_id)
        located = locate(job, experiment)
        frame = frame_of(job, located, frame_version)
        by_name = {v.name: v for v in DEFAULT_VIEW_SET.views}
        unknown = [n for n in views or () if n not in by_name]
        if unknown:
            raise ToolError(f"unknown views {unknown}; fixed views: {', '.join(by_name)}")
        chosen = [by_name[n] for n in views] if views is not None else []
        if views is None and not custom_views:
            chosen = list(DEFAULT_VIEW_SET.views)
        chosen += list(custom_views)
        if not chosen:
            raise ToolError("name at least one view")
        view_set = ViewSet.model_validate(
            {
                **DEFAULT_VIEW_SET.model_dump(),
                "views": [v.model_dump() for v in chosen],
                "columns": min(DEFAULT_VIEW_SET.columns, len(chosen)),
            }
        )
        evidence, evidence_notes = current_evidence(job, located, reason)
        mesh = cloud = None
        sources = []
        if geometry in ("mesh", "both"):
            mesh, key = load_mesh(located)
            sources.append(key)
        if geometry in ("points", "both"):
            cloud, key = load_points(job, located, evidence, points)
            sources.append(key)
        with renderer(job, gpu_while_running) as (drawing, rendered_on):
            sheet = render_view_sheet(
                job,
                drawing,
                view_frame(job, located, frame),
                mesh=mesh,
                points=cloud,
                experiment=experiment,
                view_set=view_set,
                max_side=max_side,
                reason=reason,
            )
        where = f"object frame {frame.version}" if frame else "the job's fallback frame"
        evidence = attach_image(
            job,
            experiment,
            sheet.sample,
            kind="views",
            selection=f"views {', '.join(v.name for v in chosen)} of {', '.join(sources)} on "
            f"{where}",
            reason=reason,
        )
        return image_result(
            sheet.sample,
            {
                "experiment": experiment,
                "evidence": evidence.version,
                "item": evidence.images[-1].id,
                "sources": sources,
                "frame": where,
                "empty_views": [f"{t.kind}:{t.view}" for t in sheet.tiles if not t.coverage],
                "rendered_on": rendered_on,
                "evidence_notes": evidence_notes,
            },
        )

    # --- comparison ---

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def compare_experiments(
        job_id: JobId,
        a: Annotated[int, Field(ge=1, description="The baseline experiment.")],
        b: Annotated[int, Field(ge=1, description="The experiment compared with it.")],
    ) -> dict[str, Any]:
        """Diff b against a from their evidence: their relation in the lineage, metric
        deltas, same-view render pairs (same cameras, frame and solve only; anything else is
        named in notes), and reprojection changes against the same mask set and target.
        No image; show a pair with show_render_pair."""
        job = services.job(job_id, read_only=True)
        comparison = compare_evidence(job, a, b)
        return {
            **comparison.model_dump(
                mode="json", exclude={"render_pairs": {"__all__": {"a_sheet", "b_sheet"}}}
            ),
            "render_pairs": [
                {"pair": i, "views": list(p.views), "kinds": list(p.kinds), "a": p.a, "b": p.b}
                for i, p in enumerate(comparison.render_pairs)
            ],
        }

    @server.tool(structured_output=False)
    @tool_errors
    def show_render_pair(
        job_id: JobId,
        a: Annotated[int, Field(ge=1)],
        b: Annotated[int, Field(ge=1)],
        reason: Reason,
        pair: Annotated[int, Field(ge=0, description="From compare_experiments.")] = 0,
    ) -> list[Any]:
        """The same views of two experiments, one above the other, from their stored sheets
        (nothing is re-rendered); one image."""
        job = services.job(job_id)
        comparison = compare_evidence(job, a, b)
        sheet = render_pair_sheet(job, comparison, pair, reason=reason)
        return image_result(sheet, {"a": a, "b": b, "pair": pair})

    @server.tool(structured_output=False)
    @tool_errors
    def compare_engines(
        job_id: JobId,
        a: Annotated[int, Field(ge=1, description="One dense engine's experiment.")],
        b: Annotated[int, Field(ge=1, description="The other's, on the same solve.")],
        reason: Reason,
    ) -> dict[str, Any]:
        """Compare two dense engines (Meshroom, OpenMVS) run on the same solve: dense time,
        quality metrics, reprojection scores and the fused cloud, recorded as the evidence for
        choosing one per object."""
        job = services.job(job_id)
        return record_engine_comparison(job, a, b, reason=reason).model_dump(mode="json")

    # --- goals ---

    @server.tool(name="set_goals", structured_output=False)
    @tool_errors
    def set_job_goals(
        job_id: JobId,
        goals: Annotated[
            list[Goal],
            Field(
                description="Presence (a part is there), completeness (no holes in a "
                "part) or dimension goals, each with an id and the user's statement."
            ),
        ],
        stated: Annotated[str, Field(min_length=1, description="The user's own words, verbatim.")],
        reason: Reason,
    ) -> dict[str, Any]:
        """Record the user's goals as structured criteria, replacing any earlier set (kept).
        Only when the user states goals."""
        recorded = set_goals(services.job(job_id), goals, stated=stated, reason=reason)
        return recorded.model_dump(mode="json")

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def check_goals(
        job_id: JobId,
        experiment: ExperimentId,
        baseline: Annotated[
            int | None,
            Field(ge=1, description="Compare projection-mask completeness with this one."),
        ] = None,
    ) -> dict[str, Any]:
        """Where each current goal stands for an experiment before a verdict: the images the
        agent can judge presence from, and for completeness the server's measure and its
        suggestion (never the verdict). Dimensions cannot be evaluated in v1."""
        job = services.job(job_id, read_only=True)
        goals = current_goals(job)
        if goals is None:
            raise ToolError("the job has no goals; set_goals when the user states some")
        return {
            "goal_set": goals.version,
            "checks": [
                c.model_dump(mode="json") for c in goal_checks(job, experiment, baseline=baseline)
            ],
        }

    @server.tool(name="record_goal_verdict", structured_output=False)
    @tool_errors
    def goal_verdict(
        job_id: JobId,
        goal: Annotated[str, Field(description="The goal's id.")],
        experiment: ExperimentId,
        verdict: Verdict,
        basis: Annotated[str, Field(min_length=1, description="What the verdict rests on.")],
        reason: Reason,
        items: Annotated[
            tuple[str, ...],
            Field(
                description="Evidence items cited: 'metrics', render-N, reprojection-N, "
                "image-N. A pass or fail cites at least one."
            ),
        ] = (),
        evidence: Annotated[
            int | None, Field(ge=1, description="Evidence version; default the latest.")
        ] = None,
        baseline: Annotated[int | None, Field(ge=1)] = None,
    ) -> dict[str, Any]:
        """Record the agent's verdict on a goal for an experiment, citing the evidence it
        rests on."""
        recorded = record_goal_verdict(
            services.job(job_id),
            goal,
            experiment,
            verdict,
            basis=basis,
            items=items,
            evidence=evidence,
            baseline=baseline,
            reason=reason,
        )
        return recorded.model_dump(mode="json")
