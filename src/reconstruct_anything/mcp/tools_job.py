"""Job tools: create, list, open (reattaching to runs in flight) and status (spec 6).

Requesting approval is in `approvals`, beside the elicitation it needs.
"""

from __future__ import annotations

from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from ..capture import latest_inspection, latest_scene_assessment, list_selections
from ..capture.masking import MASK_SETS
from ..deliverables import latest_deliverables
from ..experiments import ExperimentState, list_experiments
from ..experiments.runner import RunProgress
from ..experiments.service import DEFAULT_LIMITS, CaptureState, job_records
from ..job import BudgetLimits, Job
from ..storage.retention import retention
from .services import Services, tool_errors

READ_ONLY = ToolAnnotations(read_only_hint=True)
RECENT_ENTRIES = 8

Reason = Annotated[
    str, Field(min_length=1, description="Why: recorded verbatim in the job's ledger.")
]
JobId = Annotated[str, Field(description="The job id, as create_job or list_jobs gave it.")]


def _quantity(value: float | int | timedelta | None) -> float | int | None:
    if isinstance(value, timedelta):
        return round(value.total_seconds() / 3600, 4)
    return value


def budget_lines(job: Job) -> list[dict[str, Any]]:
    """Used and remaining per resource; wall clock in hours. Hard limits are enforced, the
    token and image budgets are advisory."""
    return [
        {
            "name": "wall_clock_hours" if line.name == "wall_clock" else line.name,
            "hard": line.hard,
            "used": _quantity(line.used),
            "limit": _quantity(line.limit),
            "remaining": _quantity(line.remaining),
        }
        for line in job.record.budget.summary()
    ]


def capture_summary(capture: CaptureState) -> dict[str, Any]:
    report = capture.inspection.report
    return {
        "images": len(capture.image_set.images),
        "inspection_version": capture.inspection.version,
        "findings": [
            {"id": f.id, "severity": f.severity, "summary": f.summary} for f in report.findings
        ],
        "attention": len(report.attention),
        "selection": capture.selection.name,
    }


def progress_summary(progress: RunProgress) -> dict[str, Any]:
    return progress.model_dump(
        mode="json", exclude_defaults=True, exclude={"result": {"node_seconds"}}
    )


def job_status(job: Job) -> dict[str, Any]:
    experiments = list_experiments(job)
    states = Counter(e.state for e in experiments)
    held = retention(job)
    entries = job.ledger.entries()
    inspection = latest_inspection(job)
    assessment = latest_scene_assessment(job)
    mask_sets = MASK_SETS.list(job).documents
    deliverables = latest_deliverables(job)
    record = job.record
    return {
        "job": job.id,
        "prompt": record.prompt,
        "data_path": record.data_path,
        "goals": list(record.goals),
        "budget": budget_lines(job),
        "ask_threshold_hours": record.ask_threshold_hours,
        "plateau_length": record.plateau_length,
        "experiments": {
            "total": len(experiments),
            "by_state": {state.value: states[state] for state in ExperimentState if states[state]},
            "in_flight": [
                e.id
                for e in experiments
                if e.state in (ExperimentState.QUEUED, ExperimentState.RUNNING)
            ],
        },
        "best": held.best,
        "ended": held.ended.model_dump(mode="json") if held.ended else None,
        "pinned": list(held.pinned),
        "pruned": list(held.pruned),
        "capture": {
            "inspection_version": inspection.version if inspection else None,
            "scene_assessment_version": assessment.version if assessment else None,
            "selections": [s.name for s in list_selections(job).selections],
            "mask_sets": [
                {"version": m.version, "name": m.name, "method": m.method, "targets": m.targets}
                for m in mask_sets
            ],
        },
        "approvals": len(record.approvals),
        "report": job.paths.report_file.is_file(),
        "deliverables": None if deliverables is None else deliverables.version,
        "ledger": {
            "entries": len(entries),
            "by_actor": dict(Counter(e.actor for e in entries)),
            "recent": [
                {
                    "seq": e.seq,
                    "at": e.timestamp.isoformat(timespec="seconds"),
                    "actor": e.actor,
                    "action": e.action,
                    "reason": e.reason,
                }
                for e in entries[-RECENT_ENTRIES:]
            ],
        },
    }


def register(server: MCPServer, services: Services) -> None:
    @server.tool(structured_output=False)
    @tool_errors
    def create_job(
        images: Annotated[
            str, Field(description="The absolute path of the folder of photos to reconstruct.")
        ],
        prompt: Annotated[str, Field(min_length=1, description="The user's request, verbatim.")],
        reason: Reason,
        name: Annotated[str | None, Field(description="Short name for the job id.")] = None,
        goals: Annotated[
            tuple[str, ...], Field(description="The user's stated goals, in their words.")
        ] = (),
        max_iterations: Annotated[int | None, Field(ge=0)] = DEFAULT_LIMITS.max_iterations,
        max_wall_clock_hours: Annotated[float | None, Field(ge=0)] = (
            DEFAULT_LIMITS.max_wall_clock.total_seconds() / 3600
            if DEFAULT_LIMITS.max_wall_clock
            else None
        ),
        max_gpu_hours: Annotated[float | None, Field(ge=0)] = DEFAULT_LIMITS.max_gpu_hours,
        token_budget: Annotated[int | None, Field(ge=0, description="Advisory.")] = None,
        image_budget: Annotated[int | None, Field(ge=0, description="Advisory.")] = None,
        ask_threshold_hours: Annotated[
            float | None, Field(ge=0, description="Ask before runs estimated above this.")
        ] = None,
        plateau_length: Annotated[int, Field(ge=1)] = 3,
    ) -> dict[str, Any]:
        """Create a job over a folder of photos and prepare its capture: inspect it, make
        working copies and record the 'all' selection. Hard limits (iterations, wall clock,
        GPU hours) are enforced by the server; the token and image budgets are advisory."""
        folder = Path(images).expanduser()
        if not folder.is_absolute():
            raise ToolError(
                f"images must be an absolute path (the server runs in {Path.cwd()}, so "
                f"{images!r} would mean {Path.cwd() / folder}); give the folder's full path"
            )
        earlier = [r.id for r in job_records(services.jobs_root, folder)]
        limits = BudgetLimits(
            max_iterations=max_iterations,
            max_wall_clock=(
                None if max_wall_clock_hours is None else timedelta(hours=max_wall_clock_hours)
            ),
            max_gpu_hours=max_gpu_hours,
            token_budget=token_budget,
            image_budget=image_budget,
        )
        job, capture = services.experiments.create_job_with_capture(
            folder,
            prompt=prompt,
            limits=limits,
            name=name,
            goals=goals,
            ask_threshold_hours=ask_threshold_hours,
            plateau_length=plateau_length,
            actor="agent",
            reason=reason,
        )
        return {
            "job": job.id,
            "directory": str(job.paths.root),
            "budget": budget_lines(job),
            "capture": capture_summary(capture),
            "earlier_jobs_over_this_folder": earlier,
        }

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def list_jobs(
        data_path: Annotated[
            str | None, Field(description="Only jobs over this folder of photos.")
        ] = None,
    ) -> dict[str, Any]:
        """The jobs under the server's jobs root, oldest first."""
        folder = None if data_path is None else Path(data_path).expanduser()
        return {
            "jobs_root": str(services.jobs_root),
            "jobs": [
                {
                    "job": r.id,
                    "created_at": r.created_at.isoformat(timespec="seconds"),
                    "prompt": r.prompt,
                    "data_path": r.data_path,
                }
                for r in job_records(services.jobs_root, folder)
            ],
        }

    @server.tool(structured_output=False)
    @tool_errors
    def open_job(job_id: JobId) -> dict[str, Any]:
        """Resume a job: reattach to any run still in flight (a run that ended meanwhile is
        recorded now) and report the job's status. Use at the start of a session."""
        services.job(job_id, read_only=True)
        _, reattachment = services.experiments.open_job(job_id)
        job = services.job(job_id)  # reattaching may have recorded runs' ends
        return {
            **job_status(job),
            "runs_in_flight": [progress_summary(p) for p in reattachment.runs],
            "orphan": reattachment.orphan.message if reattachment.orphan else None,
        }

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def get_job_status(job_id: JobId) -> dict[str, Any]:
        """Budget used and remaining, experiments by state, the best experiment once the job
        has ended, pins and prunes, the capture's records, and the latest ledger entries."""
        return job_status(services.job(job_id, read_only=True))
