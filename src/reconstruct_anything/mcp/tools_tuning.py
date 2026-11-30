"""Tuning tools: open a tuning session on an experiment, wait for the user's commit, cancel.

The server holds at most one session (`Services.tuning`). Opening and cancelling write nothing
to the job; the user's commit is the only ledger entry (`tuning.committed`). A finished
session's web server keeps serving the "session ended" page, so a stale URL says so; it stops
when the next session opens, when the MCP server exits, or after its ended idle timeout.
"""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ..experiments import get_experiment
from ..job import Job
from ..tuning.commit import Commit, follow_ups
from ..tuning.knobs import StoppingPoint, knob
from ..tuning.package import Manifest, build_package, manifest_path
from ..tuning.session import SessionInfo, TuningSession
from .services import Services, tool_errors
from .tools_evaluation import locate
from .tools_experiments import (
    DEFAULT_WAIT_SECONDS,
    MAX_WAIT_SECONDS,
    WAIT_SLICE_SECONDS,
    ExperimentId,
    stop_if_cancelled,
)
from .tools_job import JobId, Reason

logger = logging.getLogger(__name__)

INSTRUCTION = "Show the user the ssh command and the URL; then call wait_for_tuning."


def _knobs(manifest: Manifest) -> list[dict[str, Any]]:
    return [
        {
            "id": info.knob,
            "label": knob(info.knob).label,
            "kind": knob(info.knob).kind,
            "stock": info.stock,
            "range": [info.minimum, info.maximum],
            "translation": knob(info.knob).translation,
        }
        for info in manifest.knobs
    ]


def _commit_steps(job: Job, commit: Commit) -> dict[str, Any]:
    follow = follow_ups(commit)
    steps = []
    if follow.overrides:
        try:
            configuration = get_experiment(job, commit.experiment).record.configuration
        except KeyError:
            raise ToolError(
                f"tuning commit #{commit.seq} names experiment {commit.experiment}, but there is "
                f"no experiment {commit.experiment} in job {job.id}"
            ) from None
        steps.append(
            f"Propose a child of experiment {commit.experiment} on its stage and engine: "
            f'propose_experiment(stage="{configuration.stage}", '
            f'dense_engine="{configuration.dense_engine}", parent={commit.experiment}, '
            f"overrides=follow_ups.overrides, tuning_commit={commit.seq}), with a hypothesis "
            "of what the run should show. The commit is not an approval to spend: the run "
            "follows the normal rules."
        )
    if follow.fused_cloud:
        steps.append(
            f"The max_sim filter already applies to experiment {commit.experiment}'s fused "
            "cloud: collect evidence again (get_evidence) to see it."
        )
    if follow.cut:
        values = ", ".join(f"{k}={v:g}" for k, v in follow.cut.items())
        if follow.overrides:
            # The viewer showed the cut on the mesh the new engine settings would leave.
            steps.append(
                f"Cut the child once it has run: cut_deliverables(experiments=[<the child>], "
                f"..., tuning_commit={commit.seq}) applies {values}. The user chose the cut "
                "together with the engine settings, so cutting experiment "
                f"{commit.experiment} itself would not give what the viewer showed."
            )
        else:
            steps.append(
                f"Cut with it: cut_deliverables(..., tuning_commit={commit.seq}) applies {values}."
            )
    if follow.notes:
        steps.append(
            "Tell the user what each note means before proposing: a translation is not the "
            "same setting as the viewer's, and an estimate may not give the same result."
        )
    return {
        "commit": {
            "seq": commit.seq,
            "experiment": commit.experiment,
            "stopping_point": commit.stopping_point,
            "values": [v.model_dump(mode="json") for v in commit.values],
            "comment": commit.comment,
            "at": commit.at.isoformat(timespec="seconds"),
        },
        "follow_ups": follow.model_dump(mode="json"),
        "next": steps,
    }


def _outcome(job: Job, info: SessionInfo) -> dict[str, Any]:
    result: dict[str, Any] = {
        "state": info.state,
        "reason": info.reason,
        "job": info.job,
        "experiment": info.experiment,
        "stopping_point": info.stopping_point,
    }
    if info.state == "open":
        steps = ["Still tuning, or a commit is being recorded: call wait_for_tuning again."]
        if info.last_error is not None:
            steps.insert(
                0,
                f"The user tried to commit, and it failed: {info.last_error}. Tell the user; "
                "they can commit again from the page.",
            )
        return {
            **result,
            "url": info.url,
            "ssh_command": info.ssh_command,
            "last_error": info.last_error,
            "next": steps,
        }
    if info.commit is not None:
        return {**result, **_commit_steps(job, info.commit)}
    return {**result, "next": ["No commit: carry on without the tuning session."]}


def register(server: MCPServer, services: Services) -> None:
    host = services.tuning

    def session_for(job_id: str) -> TuningSession:
        session = host.current()
        if session is None:
            raise ToolError(
                f"no tuning session for job {job_id}; open one with open_tuning_session"
            )
        held = session.info().job
        if held != job_id:
            raise ToolError(
                f"no tuning session for job {job_id}; the tuning session is for job {held}"
            )
        return session

    @server.tool(structured_output=False)
    @tool_errors
    def open_tuning_session(
        job_id: JobId,
        experiment: ExperimentId,
        stopping_point: Annotated[
            StoppingPoint,
            Field(description="dense-cloud for the depth-map filter, mesh for the final mesh."),
        ],
        reason: Reason,
    ) -> dict[str, Any]:
        """Open a tuning session on a succeeded experiment: the user drags knobs over its
        geometry in a browser and commits values or cancels. Builds the package if needed
        (a few minutes at most, no GPU) and returns the URL and ssh command for the user, and
        the knobs. One session at a time. Records nothing until the user commits."""
        job = services.job(job_id, read_only=True)
        # Before the build, which can take minutes.
        host.check_can_open()
        locate(job, experiment)
        manifest = build_package(job, experiment, stopping_point)
        info = host.open(job.paths.root, manifest_path(job, manifest))
        logger.info("tuning session open for job %s experiment %d: %s", job_id, experiment, reason)
        return {
            "job": info.job,
            "experiment": info.experiment,
            "stopping_point": info.stopping_point,
            "url": info.url,
            "ssh_command": info.ssh_command,
            "knobs": _knobs(manifest),
            "notes": list(manifest.notes),
            "instruction": INSTRUCTION,
        }

    @server.tool(structured_output=False)
    @tool_errors
    def wait_for_tuning(
        job_id: JobId,
        timeout_seconds: Annotated[
            float,
            Field(ge=0, le=MAX_WAIT_SECONDS, description="Return after this long at most."),
        ] = DEFAULT_WAIT_SECONDS,
    ) -> dict[str, Any]:
        """Wait until the user commits or cancels the tuning session, or the timeout passes.
        On a commit: its values and the follow-ups (overrides for propose_experiment, the
        fused-cloud and cut settings, notes on translations and estimates)."""
        session = session_for(job_id)
        job = services.job(job_id, read_only=True)
        deadline = time.monotonic() + timeout_seconds
        while True:
            stop_if_cancelled()
            remaining = max(0.0, deadline - time.monotonic())
            info = session.wait(min(WAIT_SLICE_SECONDS, remaining))
            if info.state != "open" or deadline <= time.monotonic():
                break
        return _outcome(job, info)

    @server.tool(structured_output=False)
    @tool_errors
    def cancel_tuning(job_id: JobId, reason: Reason) -> dict[str, Any]:
        """Cancel the open tuning session. A commit the user already made wins and is
        returned instead."""
        session = session_for(job_id)
        job = services.job(job_id, read_only=True)
        info = session.cancel(reason)
        result = _outcome(job, info)
        if info.state == "open":
            result["note"] = (
                "Not cancelled: the user's commit is still being recorded. Call "
                "wait_for_tuning for it."
            )
            result["next"] = ["Call wait_for_tuning for the commit."]
        return result
