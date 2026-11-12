"""Experimentation tools: start, wait, status, cancel, withdraw, re-run, list and describe (spec 6).

Starting enforces the hard rules (spec 4.3) and returns at once; the agent then waits with a
timeout. The server never retries a run, and never starts one on its own.
"""

from __future__ import annotations

import time
from typing import Annotated, Any

import anyio.from_thread
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ..engine.pipeline_config import invalidated_stages
from ..experiments import (
    Experiment,
    ExperimentState,
    LineageNode,
    get_experiment,
    withdraw_experiment,
)
from ..experiments.experiment import IN_FLIGHT
from ..experiments.service import Proposal, configured_stages
from ..job import Job, StaleJobError
from ..storage.retention import refuse_if_ended, rerun_from_record
from .approvals import supports_elicitation
from .services import Services, tool_errors
from .tools_engine import proposal_summary
from .tools_job import READ_ONLY, JobId, Reason, progress_summary

MAX_WAIT_SECONDS = 600.0
WAIT_SLICE_SECONDS = 5.0
DEFAULT_WAIT_SECONDS = 300.0

ExperimentId = Annotated[int, Field(ge=1, description="The experiment's id.")]
OptionalReason = Annotated[str | None, Field(min_length=1)]


def stop_if_cancelled() -> None:
    """Raise the cancellation if the client cancelled this call; a sync tool runs in a worker
    thread the SDK cannot interrupt, so a long wait checks between slices."""
    try:
        anyio.from_thread.check_cancelled()
    except RuntimeError:
        pass  # not in a worker thread: called directly, nothing to cancel


def _hours(seconds: float) -> float:
    return round(seconds / 3600, 4)


def lineage_node(node: LineageNode) -> dict[str, Any]:
    return {
        "experiment": node.id,
        "stage": node.stage,
        "state": node.state,
        "change": node.hypothesis.change,
        "expectation": node.hypothesis.expectation,
        "hypothesis_held": node.hypothesis_held,
        "metrics": dict(node.metrics),
        "failure": node.failure_class,
        "children": [lineage_node(c) for c in node.children],
    }


def approval_lines(job: Job, experiment: Experiment) -> dict[str, Any]:
    decisions = [
        {
            "index": i,
            "decision": a.decision,
            "source": a.source,
            "at": a.timestamp.isoformat(timespec="seconds"),
            "user_answer": a.user_answer,
            "for_latest_request": experiment.request is not None
            and a.projected == experiment.request.projected,
        }
        for i, a in enumerate(job.record.approvals)
        if a.experiment == experiment.id
    ]
    return {"requests": len(experiment.requests), "decisions": decisions}


def answered(job: Job, experiment: Experiment) -> bool:
    """Whether the experiment's latest approval request has been approved."""
    if experiment.request is None:
        return False
    mine = [a for a in job.record.approvals if a.experiment == experiment.id]
    return bool(mine) and (
        mine[-1].decision == "approved" and mine[-1].projected == experiment.request.projected
    )


def describe(job: Job, experiment: Experiment) -> dict[str, Any]:
    record = experiment.record
    configuration = record.configuration
    start, result = experiment.start, experiment.result
    run = experiment.run
    return {
        "experiment": experiment.id,
        "state": experiment.state,
        "stage": record.stage,
        "parent": record.parent,
        "created_at": record.created_at.isoformat(timespec="seconds"),
        "change": record.hypothesis.change,
        "expectation": record.hypothesis.expectation,
        "fingerprint": record.fingerprint,
        "dense_engine": configuration.dense_engine,
        "selection": configuration.selection,
        "images": len(configuration.images),
        "mask_set": configuration.mask_set.name if configuration.mask_set else None,
        "object_frame": configuration.object_frame.frame if configuration.object_frame else None,
        "recipes": [f"{r.id} v{r.version}" for r in configuration.recipes],
        "changes": {s.path: s.describe() for s in configuration.settings if s.source != "pipeline"},
        "proposed_estimate_hours": None
        if record.estimate is None
        else {
            "expected": _hours(record.estimate.time_seconds.expected),
            "upper": _hours(record.estimate.time_seconds.upper),
        },
        "approvals": approval_lines(job, experiment),
        "start": None
        if start is None
        else {
            "estimate_upper_hours": _hours(start.estimate.time_seconds.upper),
            "approval": start.approval,
            "preview": start.preview,
            "override_reason": start.override_reason,
            "preview_rejections": list(start.preview_rejections),
            "rerun_reason": start.rerun_reason,
            "repeats": list(start.repeats),
            "admission_override_reason": start.admission_override_reason,
            "admission_overridden": list(start.admission_overridden),
        },
        "run": None
        if run is None
        else {"host": run.host, "run_dir": run.run_dir, "started_at": run.started_at.isoformat()},
        "result": None
        if result is None
        else {
            "stage_reached": result.stage_reached,
            "wall_clock_hours": _hours(result.wall_clock.total_seconds()),
            "gpu_hours": round(result.gpu_hours, 4),
            "computed_nodes": list(result.computed_nodes),
            "reused_nodes": len(result.reused_nodes),
            "warnings": list(result.warnings),
        },
        "failure": experiment.failure.model_dump(mode="json") if experiment.failure else None,
        "evaluation": experiment.evaluation.model_dump(mode="json")
        if experiment.evaluation
        else None,
        "steps": [
            {
                "at": s.timestamp.isoformat(timespec="seconds"),
                "actor": s.actor,
                "to": s.state,
                "reason": s.reason,
            }
            for s in experiment.steps
        ],
    }


def _next(state: ExperimentState) -> str | None:
    if state in (ExperimentState.SUCCEEDED, ExperimentState.FAILED):
        return "collect its evidence with get_evidence, then record_evaluation"
    if state == ExperimentState.RUNNING:
        return "still running: call wait_for_experiment again"
    return None


def register(server: MCPServer, services: Services) -> None:
    experiments = services.experiments

    @server.tool(structured_output=False)
    @tool_errors
    def start_experiment(
        job_id: JobId,
        experiment: ExperimentId,
        reason: Reason,
        ctx: Context,
        override_reason: Annotated[
            OptionalReason,
            Field(
                description="Why an S3/S4 run may go ahead without an evaluated S2 preview of "
                "the same settings (the no-blind-full-run rule)."
            ),
        ] = None,
        rerun_reason: Annotated[
            OptionalReason,
            Field(
                description="Why the same configuration runs again (a repeat, or a re-run "
                "from a record): SfM is not bit-reproducible, so a re-run must be deliberate."
            ),
        ] = None,
        admission_override_reason: Annotated[
            OptionalReason,
            Field(
                description="Why the run may start though free GPU memory looks too small "
                "(an out-of-memory failure destroys nothing). The disk floor is never "
                "overridable."
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Start a proposed experiment: re-estimate it, enforce the hard rules (budget needs a
        recorded approval, no blind full runs, the disk floor, repeats need a rerun reason)
        and launch it. Returns at once; follow it with wait_for_experiment."""
        job = services.job(job_id)
        current = get_experiment(job, experiment)
        if current.state == ExperimentState.AWAITING_APPROVAL and not answered(job, current):
            how = (
                "ask again with request_approval, which shows the user a dialog"
                if supports_elicitation(ctx)
                else "relay the question and record the reply with record_relayed_approval"
            )
            raise ToolError(
                f"experiment {experiment} awaits the user's answer to its approval request; "
                f"{how} before starting it"
            )
        started = experiments.start(
            job,
            experiment,
            reason=reason,
            override_reason=override_reason,
            rerun_reason=rerun_reason,
            admission_override_reason=admission_override_reason,
        )
        record = started.experiment
        assert record.start is not None
        estimate = started.estimate.estimate
        services.show_progress(job_id)
        return {
            "experiment": experiment,
            "state": started.progress.state,
            "stage": record.record.stage,
            "estimate_hours": {
                "expected": _hours(estimate.time_seconds.expected),
                "upper": _hours(estimate.time_seconds.upper),
            },
            "approval": record.start.approval,
            "preview": record.start.preview,
            "override_reason": record.start.override_reason,
            "repeats": list(record.start.repeats),
            "admission_overridden": list(record.start.admission_overridden),
            "progress": progress_summary(started.progress),
            "next": f"wait_for_experiment(experiment={experiment}) with a timeout",
        }

    @server.tool(structured_output=False)
    @tool_errors
    def wait_for_experiment(
        job_id: JobId,
        experiment: ExperimentId,
        timeout_seconds: Annotated[
            float,
            Field(ge=0, le=MAX_WAIT_SECONDS, description="Return after this long at most."),
        ] = DEFAULT_WAIT_SECONDS,
    ) -> dict[str, Any]:
        """Wait until the run ends or the timeout passes, whichever is first, and report its
        progress: nodes done, the current node, a log excerpt, and on its end the result or
        the classified failure with suggested remedies. A run that ended is recorded."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            stop_if_cancelled()
            # Reopened each slice: another tool's write meanwhile would leave a held handle
            # stale, and the run's end could not be recorded through it.
            job = services.job(job_id)
            remaining = max(0.0, deadline - time.monotonic())
            try:
                progress = experiments.wait(job, experiment, min(WAIT_SLICE_SECONDS, remaining))
            except StaleJobError:
                if remaining > 0:
                    continue
                progress = experiments.status(services.job(job_id), experiment)
            if progress.finished or deadline <= time.monotonic():
                break
        return {
            **progress_summary(progress),
            "finished": progress.finished,
            "next": _next(progress.state),
        }

    @server.tool(structured_output=False)
    @tool_errors
    def get_experiment_status(job_id: JobId, experiment: ExperimentId) -> dict[str, Any]:
        """Where an experiment stands now, without waiting: a running one's progress (a run
        that ended meanwhile is recorded now), otherwise its recorded state."""
        job = services.job(job_id)
        progress = experiments.status(job, experiment)
        return {
            **progress_summary(progress),
            "finished": progress.finished,
            "next": _next(progress.state),
        }

    @server.tool(structured_output=False)
    @tool_errors
    def cancel_experiment(
        job_id: JobId, experiment: ExperimentId, reason: Reason
    ) -> dict[str, Any]:
        """Cancel a queued experiment, or stop a running one (the engine and its children
        are stopped, unfinished node folders cleaned). A proposed one is withdrawn instead."""
        job = services.job(job_id)
        state = get_experiment(job, experiment).state
        if state not in IN_FLIGHT:
            hint = (
                "; withdraw it with withdraw_experiment"
                if state in (ExperimentState.PROPOSED, ExperimentState.AWAITING_APPROVAL)
                else ""
            )
            raise ToolError(
                f"experiment {experiment} is {state}; only a queued or running one can be "
                f"cancelled{hint}"
            )
        progress = experiments.cancel(job, experiment, reason=reason)
        return progress_summary(progress)

    @server.tool(name="withdraw_experiment", structured_output=False)
    @tool_errors
    def withdraw(job_id: JobId, experiment: ExperimentId, reason: Reason) -> dict[str, Any]:
        """Withdraw a proposed (or awaiting-approval) experiment that will not be run."""
        withdrawn = withdraw_experiment(services.job(job_id), experiment, reason=reason)
        return {"experiment": withdrawn.id, "state": withdrawn.state}

    @server.tool(name="rerun_from_record", structured_output=False)
    @tool_errors
    def rerun(job_id: JobId, experiment: ExperimentId, reason: Reason) -> dict[str, Any]:
        """Propose an experiment again from its record: the same configuration over the same
        images, as a new proposed experiment (for one pruned to evidence-only, or to test
        reproducibility). Starting it is a repeat, so start_experiment needs a rerun_reason.
        Refused if the job's working copies are no longer the images it was recorded with."""
        job = services.job(job_id)
        # The service refuses to start anything once the job has ended, so a re-run proposed
        # then could never run.
        refuse_if_ended(job, f"re-run experiment {experiment}")
        estimated = experiments.estimate(job, get_experiment(job, experiment).record.configuration)
        record = rerun_from_record(job, experiment, reason=reason, estimate=estimated.estimate)
        configuration = record.configuration
        if record.parent is None:
            changed = configured_stages(configuration)
        else:
            changed = invalidated_stages(
                get_experiment(job, record.parent).record.configuration, configuration
            )
        proposal = Proposal(
            record=record,
            estimate=estimated,
            invalidated_stages=changed,
        )
        summary = proposal_summary(services.job(job_id, read_only=True), proposal, None)
        return {**summary, "rerun_of": experiment}

    @server.tool(name="list_experiments", structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def list_job_experiments(job_id: JobId) -> dict[str, Any]:
        """The lineage tree: every experiment under its parent, with its hypothesis, state,
        whether the hypothesis held, headline metrics and failure class."""
        job = services.job(job_id, read_only=True)
        return {"job": job.id, "lineage": [lineage_node(n) for n in experiments.lineage(job)]}

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def describe_experiment(job_id: JobId, experiment: ExperimentId) -> dict[str, Any]:
        """One experiment in full: its configuration changes, hypothesis, estimate, approvals,
        the checks its start passed, its run's result or failure, its evaluation and every
        step with its reason."""
        job = services.job(job_id, read_only=True)
        return describe(job, get_experiment(job, experiment))
