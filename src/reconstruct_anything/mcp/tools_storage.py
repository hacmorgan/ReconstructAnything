"""Storage tools: disk usage, prune (a dry run unless asked to delete), pin and unpin (spec 3.6).

The same operations as the `reconstruct-anything` command line, ledgered as the agent's.
"""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from ..experiments import list_experiments
from ..storage import archive_status, format_bytes, job_usage
from ..storage.policy import disk_free
from ..storage.prune import PrunePlan, plan_prune, prune
from ..storage.retention import pin_experiment, retention, unpin_experiment
from .services import Services, tool_errors
from .tools_job import READ_ONLY, JobId, Reason

ExperimentId = Annotated[int, Field(ge=1)]


def plan_summary(plan: PrunePlan) -> dict[str, Any]:
    return {
        "ended": plan.ended,
        "best": plan.best,
        "pinned": list(plan.pinned),
        "experiments_to_prune": list(plan.experiments),
        "delete": [
            {"folder": i.folder, "size": format_bytes(i.bytes), "experiments": list(i.experiments)}
            for i in plan.items
        ],
        "delete_total": format_bytes(plan.bytes),
        "kept_for_others": [
            {"folder": i.folder, "size": format_bytes(i.bytes), "for": list(i.experiments)}
            for i in plan.kept
        ],
        "notes": list(plan.notes),
        "refused": plan.refused,
    }


def register(server: MCPServer, services: Services) -> None:
    policy = services.policy
    resolve_queued = services.experiments.resolve_queued

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def disk_usage(job_id: JobId) -> dict[str, Any]:
        """Disk used by the job (engine cache, and run files per experiment), each
        experiment's retention class, and free space on the hot disk against the floor runs
        must leave."""
        job = services.job(job_id, read_only=True)
        usage = job_usage(job.paths)
        held = retention(job)
        run_files = {u.id: u.bytes for u in usage.experiments}
        free = disk_free(policy.hot_root)
        archive = archive_status(policy)
        return {
            "job": job.id,
            "total": format_bytes(usage.total),
            "engine_cache": format_bytes(usage.cache),
            "deliverables": format_bytes(usage.deliverables),
            "other": format_bytes(usage.other),
            "unreadable_paths": usage.skipped,
            "experiments": [
                {
                    "experiment": e.id,
                    "state": e.state,
                    "retention": held.class_of(e.id),
                    "run_files": format_bytes(run_files.get(str(e.id), 0)),
                }
                for e in list_experiments(job)
            ],
            "hot_disk": {
                "root": str(policy.hot_root),
                "free": format_bytes(free),
                "floor": format_bytes(policy.free_space_floor),
                "headroom": format_bytes(free - policy.free_space_floor),
                "job_quota": None if policy.job_quota is None else format_bytes(policy.job_quota),
            },
            "archive": {"root": str(policy.archive_root), **archive.model_dump(mode="json")},
            "note": "the engine cache is shared by experiments that reuse nodes, so it is not "
            "split between them; prune's dry run says what each folder is used by",
        }

    @server.tool(name="prune", structured_output=False)
    @tool_errors
    def prune_experiments(
        job_id: JobId,
        reason: Reason,
        experiments: Annotated[
            list[ExperimentId] | None,
            Field(
                description="Experiments to prune to evidence-only; default: failed and "
                "cancelled runs (and, once the job has ended, superseded ones)."
            ),
        ] = None,
        apply: Annotated[
            bool, Field(description="Delete. Without it this is a dry run that deletes nothing.")
        ] = False,
    ) -> dict[str, Any]:
        """Prune experiments to evidence-only: their records, metrics and renders stay, and
        engine cache folders no kept, queued or running experiment uses are deleted. A dry
        run by default, listing what would go and its size; deletes only with apply=true."""
        job = services.job(job_id, read_only=not apply)
        if not apply:
            plan = plan_prune(job, experiments=experiments, resolve_queued=resolve_queued)
            return {
                **plan_summary(plan),
                "dry_run": "nothing deleted; call again with apply=true to delete",
            }
        result = prune(
            job,
            experiments=experiments,
            actor="agent",
            reason=reason,
            resolve_queued=resolve_queued,
        )
        return {
            **plan_summary(result.plan),
            "freed": format_bytes(result.freed_bytes),
            "problems": list(result.problems),
        }

    @server.tool(name="pin_experiment", structured_output=False)
    @tool_errors
    def pin_experiment_outputs(job_id: JobId, experiment: ExperimentId, reason: Reason) -> str:
        """Keep an experiment's full outputs: no prune deletes a cache folder it uses."""
        pin_experiment(services.job(job_id), experiment, actor="agent", reason=reason)
        return f"pinned experiment {experiment}"

    @server.tool(name="unpin_experiment", structured_output=False)
    @tool_errors
    def unpin_experiment_outputs(job_id: JobId, experiment: ExperimentId, reason: Reason) -> str:
        """Release a pin: the experiment's outputs may be pruned again."""
        unpin_experiment(services.job(job_id), experiment, actor="agent", reason=reason)
        return f"unpinned experiment {experiment}"
