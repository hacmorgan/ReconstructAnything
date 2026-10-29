"""Capture tools: inspect, sample images, scene assessment, selections and mask sets (spec 6)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ..capture import (
    ImageSet,
    SceneAssessmentInput,
    TraitClaim,
    contact_sheet,
    curation,
    latest_inspection,
    masking,
    sample_image,
    scene_assessment,
)
from ..capture.masking import MaskSet, mask_set_spot_check
from ..capture.sampling import DEFAULT_MAX_SIDE
from ..capture.segmenter import DevicePolicy
from ..evaluation.object_frame import OBJECT_FRAMES, ObjectFrame, accepted_object_frame
from ..evaluation.outputs import locate_outputs, run_folders
from ..experiments import get_experiment
from ..job import Job
from ..traits import SCENE_TRAITS
from .services import Services, image_result, known, logger, tool_errors
from .tools_job import JobId, Reason

SFM_FILE = "sfm.json"

ImageIds = Annotated[
    list[str] | None,
    Field(description="Image ids from inspect_capture; default: the images it flagged."),
]
MaxSide = Annotated[int, Field(ge=64, le=DEFAULT_MAX_SIDE, description="Longest side, px.")]


def inspected_image_set(job: Job) -> ImageSet:
    inspection = latest_inspection(job)
    if inspection is None:
        raise ToolError(f"job {job.id}'s capture has not been inspected yet; call inspect_capture")
    return inspection.report.image_set


def _object_frame(job: Job, version: int | None) -> ObjectFrame:
    if version is not None:
        recorded = OBJECT_FRAMES.recorded(job)
        if version not in recorded:
            raise ToolError(f"no object frame {version}; {known('object frames', recorded)}")
        return OBJECT_FRAMES.load(job, version)
    frame = accepted_object_frame(job)
    if frame is None:
        raise ToolError(
            "no object frame has been accepted on this job; accept one first, or name a "
            f"frame_version ({known('object frames', OBJECT_FRAMES.recorded(job))})"
        )
    return frame


def solve_sfm_json(job: Job, frame: ObjectFrame, experiment: int | None) -> Path:
    """The SfM output the masks project through: the named experiment's, or the frame's own
    when it is still in the job cache."""
    if experiment is not None:
        run = get_experiment(job, experiment).run
        if run is None:
            raise ToolError(f"experiment {experiment} has not run, so it has no SfM output")
        try:
            outputs = locate_outputs(run_folders(Path(run.run_dir)))
        except FileNotFoundError as err:
            raise ToolError(f"experiment {experiment}'s outputs cannot be found: {err}") from None
        if outputs.sfm_json is None:
            why = "; ".join(reason for _, reason in outputs.unavailable) or "no SfM in its graph"
            raise ToolError(f"experiment {experiment} has no SfM output: {why}")
        return outputs.sfm_json
    if frame.sfm.node is not None:
        path = job.paths.cache_dir / frame.sfm.node / SFM_FILE
        if path.is_file():
            return path
    raise ToolError(
        f"object frame {frame.version}'s SfM output ({frame.derived_from}) is not in the job "
        "cache; name the experiment whose SfM it was derived from"
    )


def mask_set_summary(mask_set: MaskSet) -> dict[str, Any]:
    least, mean, most = mask_set.coverage
    return {
        "version": mask_set.version,
        "name": mask_set.name,
        "digest": mask_set.digest,
        "method": mask_set.method,
        "frame_version": mask_set.frame_version,
        "targets": list(mask_set.targets),
        "selection": mask_set.selection,
        "views": len(mask_set.views),
        "coverage": {"least": least, "mean": mean, "most": most},
        "fallback_views": [v.view_id for v in mask_set.views if v.fallback],
        "segmenter": mask_set.segmenter.model_dump(mode="json") if mask_set.segmenter else None,
    }


def register(server: MCPServer, services: Services) -> None:
    @server.tool(structured_output=False)
    @tool_errors
    def inspect_capture(job_id: JobId, reason: Reason) -> dict[str, Any]:
        """Inspect the job's photos (blur, exposure, lens switches, near-duplicates, motion
        photos, ...) and prepare working copies; a new inspection is recorded only when the
        photos changed. Returns the findings and the images worth looking at, with reasons.
        The server reports facts; what the scene contains is the agent's judgement."""
        job = services.job(job_id)
        capture = services.experiments.prepare_capture(job, reason=reason, actor="agent")
        report = capture.inspection.report
        return {
            "inspection_version": capture.inspection.version,
            "images": len(capture.image_set.images),
            "image_ids": list(capture.image_set.capture_order()),
            "lens_groups": [
                {"lens": g.key.model_dump(mode="json"), "images": g.count}
                for g in report.lens_groups
            ],
            "findings": [f.model_dump(mode="json") for f in report.findings],
            "attention": [a.model_dump(mode="json") for a in report.attention],
            "selection": capture.selection.name,
            "scene_traits": dict(SCENE_TRAITS),
        }

    @server.tool(structured_output=False)
    @tool_errors
    def sample_images(
        job_id: JobId,
        reason: Reason,
        image_ids: ImageIds = None,
        captions: Annotated[
            dict[str, str] | None,
            Field(description="A caption per image id, shown under its tile."),
        ] = None,
        max_side: MaxSide = DEFAULT_MAX_SIDE,
    ) -> list[Any]:
        """One downscaled image: a single photo, or a labelled contact sheet of several.
        Costs one image from the job's advisory image budget, reported with the image."""
        job = services.job(job_id)
        image_set = inspected_image_set(job)
        if image_ids is None:
            attention = latest_inspection(job).report.attention  # type: ignore[union-attr]
            if not attention:
                raise ToolError("the inspection flagged no images; name image_ids to sample")
            image_ids = [a.image for a in attention]
            captions = {a.image: "; ".join(a.reasons) for a in attention} | (captions or {})
        if len(image_ids) == 1:
            sample = sample_image(job, image_set, image_ids[0], max_side=max_side, reason=reason)
        else:
            sample = contact_sheet(
                job, image_set, image_ids, captions=captions, max_side=max_side, reason=reason
            )
        return image_result(sample, {"kind": "image" if len(image_ids) == 1 else "contact sheet"})

    @server.tool(structured_output=False)
    @tool_errors
    def record_scene_assessment(
        job_id: JobId,
        reason: Reason,
        traits: Annotated[
            list[TraitClaim],
            Field(description="Each claimed scene trait, citing findings and/or image ids."),
        ],
        doubts: Annotated[
            tuple[str, ...], Field(description="Open questions the evidence does not settle.")
        ] = (),
        summary: str | None = None,
        inspection_version: Annotated[
            int | None, Field(ge=1, description="Default: the latest inspection.")
        ] = None,
    ) -> dict[str, Any]:
        """Record the agent's scene assessment (a new version; earlier ones stay). Every
        trait must come from the trait vocabulary and cite evidence the job has."""
        job = services.job(job_id)
        assessment = scene_assessment.record_scene_assessment(
            job,
            SceneAssessmentInput(
                traits=tuple(traits),
                doubts=doubts,
                summary=summary,
                inspection_version=inspection_version,
            ),
            reason=reason,
        )
        return {
            "version": assessment.version,
            "inspection_version": assessment.inspection_version,
            "traits": {c.trait: c.confidence for c in assessment.traits},
            "doubts": list(assessment.doubts),
        }

    @server.tool(structured_output=False)
    @tool_errors
    def create_selection(
        job_id: JobId,
        name: Annotated[str, Field(description="1-64 lowercase letters, digits or '-'.")],
        reason: Reason,
        include: Annotated[
            list[str] | None, Field(description="Image ids; default: every image not excluded.")
        ] = None,
        exclude: Annotated[
            dict[str, str] | None, Field(description="Image id -> why it is left out.")
        ] = None,
        description: str = "",
        motivated_by: Annotated[
            tuple[str, ...], Field(description="Finding ids that motivated it.")
        ] = (),
    ) -> dict[str, Any]:
        """Record a named, immutable image selection for experiments to use."""
        job = services.job(job_id)
        selection = curation.create_selection(
            job,
            inspected_image_set(job),
            name=name,
            reason=reason,
            include=include,
            exclusions=exclude or {},
            description=description,
            motivated_by=motivated_by,
        )
        return {
            "selection": selection.name,
            "included": len(selection.included),
            "excluded": {e.image: e.reason for e in selection.exclusions},
        }

    @server.tool(structured_output=False)
    @tool_errors
    def create_mask_set(
        job_id: JobId,
        name: Annotated[str, Field(description="1-64 lowercase letters, digits or '-'.")],
        reason: Reason,
        frame_version: Annotated[
            int | None, Field(ge=1, description="Default: the accepted object frame.")
        ] = None,
        experiment: Annotated[
            int | None,
            Field(ge=1, description="The experiment whose SfM the frame was derived from."),
        ] = None,
        targets: Annotated[
            tuple[Literal["object"] | Annotated[int, Field(ge=1)], ...],
            Field(description="'object' and/or neighbour ids from the object frame."),
        ] = ("object",),
        method: Annotated[
            Literal["projection", "refined"],
            Field(description="Projected boxes and points, or refined by the segmenter."),
        ] = "projection",
        device: DevicePolicy = "auto",
        selection: Annotated[
            str | None, Field(description="Mask only this selection's views.")
        ] = None,
        description: str = "",
        spot_check_views: Annotated[int, Field(ge=1, le=16)] = 4,
    ) -> list[Any] | dict[str, Any]:
        """Make a mask set from an object frame, one mask per solved view, and show a
        composited spot check of overlays (one image from the budget). Refined masks are
        always united with the object's own reconstructed points, so thin parts survive."""
        job = services.job(job_id)
        frame = _object_frame(job, frame_version)
        segmenter = None
        if method == "refined":
            if services.segmenter is None:
                raise ToolError(
                    "refined masks need a segmenter and none is installed on this server; use "
                    "method 'projection'"
                )
            segmenter = services.segmenter(device)
        mask_set = masking.create_mask_set(
            job,
            name,
            frame_version=frame.version,
            sfm_json=solve_sfm_json(job, frame, experiment),
            targets=targets,
            segmenter=segmenter,
            selection=selection,
            description=description,
            actor="agent",
            reason=reason,
        )
        details = {
            "mask_set": mask_set_summary(mask_set),
            "use": f"pass mask_set={mask_set.version} to propose_experiment",
        }
        try:
            sheet = mask_set_spot_check(
                job,
                mask_set.version,
                count=spot_check_views,
                reason=f"spot check of mask set {mask_set.version} ({mask_set.name}): {reason}",
            )
        except Exception as err:
            # The mask set is recorded by now; an error here would hide that it exists.
            logger.warning("spot check of mask set %s failed", mask_set.version, exc_info=True)
            return {**details, "spot_check": f"not shown, no image charged: {err}"}
        return image_result(sheet, details)
