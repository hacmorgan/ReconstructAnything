"""The ReconstructAnything MCP server: the tool groups and the read-only resources (spec 6).

Run over stdio with `reconstruct-anything serve`. Resources:

- `recipes://library`: every recipe, summarised; `recipes://{recipe_id}`: one in full.
- `jobs://{job_id}/ledger`: the job's ledger, one JSON entry per line.
- `jobs://{job_id}/report`: the job's Markdown report, or a note that none is written yet.

Prompt: `reconstruct`, the playbook (`playbook.md`) with the task.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError

from ..capture.segmenter import DevicePolicy, SegmenterChoice, bundled_sam_checkpoint, sam_choice
from ..config import load_pane_enabled
from ..engine.meshroom_api import MeshroomInstall
from ..engine.recipes import RecipeError
from ..experiments.service import ExperimentService
from ..job import Job
from ..render.renderer import Renderer
from ..storage import StoragePolicy, load_policy
from ..tuning.session import TuningHost
from ..watch.pane import PaneHost, watch_command, watch_executable
from . import (
    approvals,
    job_creation,
    prompts,
    tools_capture,
    tools_engine,
    tools_evaluation,
    tools_experiments,
    tools_job,
    tools_report,
    tools_storage,
    tools_tuning,
)
from .services import SegmenterFactory, Services

logger = logging.getLogger(__name__)

# How long shutdown waits for a tuning commit in flight to be recorded.
_SETTLE_SECONDS = 10.0

INSTRUCTIONS = """\
ReconstructAnything runs photogrammetry (AliceVision through Meshroom, OpenMVS for dense \
stages) on a folder of photos. The server owns facts, execution and records; every judgement \
is yours. Tools are stateless: pass the job id to each. Every tool that changes a job takes a \
`reason`, recorded verbatim in the job's ledger. Image-returning tools report the job's image \
budget. Proposing an experiment never runs it; starting one enforces the hard rules and returns \
at once, then wait with a timeout. get_evidence defaults to numbers (tier 1) for a camera \
solve and adds one fixed-view sheet (tier 2) for a run that built a surface; other images only \
on request. Approvals are the user's: request_approval asks them in a dialog where the client \
supports it, and create_job asks before limits above the defaults or a fresh budget over \
photos another job covers. open_tuning_session lets the user set filter thresholds by eye; \
show them its ssh command and URL, then wait_for_tuning. Cut per-object deliverables before \
end_job, which prunes and writes the report. The `reconstruct` prompt holds the full \
playbook. Resources: recipes://library, recipes://{recipe_id}, jobs://{job_id}/ledger and \
jobs://{job_id}/report."""


def sam_segmenter(install: MeshroomInstall) -> SegmenterFactory:
    """Refined masks with the SAM checkpoint bundled with the installed Meshroom."""
    checkpoint = bundled_sam_checkpoint(install.engine_root)

    def build(device: DevicePolicy) -> SegmenterChoice:
        return sam_choice(checkpoint, device=device)

    return build


def local_services(policy: StoragePolicy, *, jobs_root: Path | None = None) -> Services:
    experiments = ExperimentService.local(policy, jobs_root=jobs_root)
    install = experiments.install or MeshroomInstall.from_env()
    return Services(
        policy=policy,
        experiments=experiments,
        segmenter=sam_segmenter(install),
        renderer=Renderer,
    )


def build_server(services: Services) -> MCPServer:
    server = MCPServer(
        "reconstruct-anything",
        version=version("reconstruct-anything"),
        instructions=INSTRUCTIONS,
    )
    groups = (
        job_creation,
        tools_job,
        tools_capture,
        tools_engine,
        tools_storage,
        tools_experiments,
        tools_evaluation,
        tools_report,
        tools_tuning,
        approvals,
        prompts,
    )
    for group in groups:
        group.register(server, services)
    _register_resources(server, services)
    return server


def _register_resources(server: MCPServer, services: Services) -> None:
    library = services.experiments.library

    @server.resource("recipes://library", mime_type="application/json")
    def recipe_library() -> str:
        """Every recipe the engine version supports, summarised; unsupported ones say why."""
        return json.dumps(tools_engine.recipes_listing(library), indent=2)

    @server.resource("recipes://{recipe_id}", mime_type="application/json")
    def recipe(recipe_id: str) -> str:
        """One recipe in full: its changes with reasons, effects and conflicts."""
        try:
            return json.dumps(tools_engine.recipe_detail(library.get(recipe_id)), indent=2)
        except RecipeError as err:
            raise ResourceNotFoundError(str(err)) from None

    def job(job_id: str) -> Job:
        try:
            return services.job(job_id, read_only=True)
        except ToolError as err:
            raise ResourceNotFoundError(str(err)) from None

    @server.resource("jobs://{job_id}/ledger", mime_type="application/x-ndjson")
    def ledger(job_id: str) -> str:
        """Every change to the job, in order: who, when, what and the stated reason."""
        return "".join(e.model_dump_json() + "\n" for e in job(job_id).ledger.entries())

    @server.resource("jobs://{job_id}/report", mime_type="text/markdown")
    def report(job_id: str) -> str:
        """The job's report, written when the job ends."""
        path = job(job_id).paths.report_file
        if path.is_file():
            return path.read_text(encoding="utf-8")
        return (
            f"# No report yet\n\nJob {job_id} has no report: it is written when the job ends, "
            "with the best experiment, the lineage narrative, approvals and capture advice.\n"
        )


def serve(config: Path | None = None, jobs_root: Path | None = None) -> int:
    """Serve the local engines over stdio until the client disconnects."""
    services = local_services(load_policy(config), jobs_root=jobs_root)
    services = replace(services, tuning=TuningHost(config))
    pane = _progress_pane(services.jobs_root, config)
    if pane is not None:
        services = replace(services, progress_pane=pane)
    try:
        build_server(services).run("stdio")
    finally:
        try:
            services.tuning.stop("the MCP server is stopping", settle_seconds=_SETTLE_SECONDS)
        finally:
            if pane is not None:
                pane.close()
    return 0


def _progress_pane(jobs_root: Path, config: Path | None) -> PaneHost | None:
    """The pane host, or None when the pane is off, cannot run, or this is not tmux. A bad setting
    is logged, not raised: the pane is never a reason for the server to fail."""
    try:
        enabled = load_pane_enabled(config)
    except ValueError as err:
        logger.warning("no progress pane: %s", err)
        return None
    if not enabled:
        return None
    executable = watch_executable()
    if not os.access(executable, os.X_OK):
        logger.warning("no progress pane: %s is not an executable program", executable)
        return None
    return PaneHost.from_environment(watch_command(jobs_root, config))
