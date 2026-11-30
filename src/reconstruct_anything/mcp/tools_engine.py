"""Engine tools: search the catalogues, list and describe recipes, propose experiments (spec 6)."""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ..capture.masking import MASK_SETS, MaskSet
from ..engine.catalogue import Catalogue, CatalogueError, load_catalogue
from ..engine.fingerprint import plain_value
from ..engine.openmvs.catalogue import OpenMVSCatalogue, OpenMVSOption, load_openmvs_catalogue
from ..engine.pipeline_config import Override
from ..engine.recipes import Recipe, RecipeLibrary
from ..engine.stages import NODES, DenseEngine, Stage
from ..evaluation.object_frame import OBJECT_FRAMES, ObjectFrame, accepted_object_frame
from ..experiments import Hypothesis, list_experiments
from ..experiments.experiment import IN_FLIGHT, find_experiment
from ..experiments.rules import budget_overrun
from ..experiments.service import ALL_IMAGES, Proposal
from ..job import Job
from .services import Services, known, tool_errors
from .tools_job import READ_ONLY, JobId, Reason

MIB = 2**20


def _parameter(catalogue: Catalogue, path: str) -> dict[str, Any]:
    info = catalogue.parameter(path)
    return {
        "path": info.path,
        "kind": info.kind,
        "label": info.label,
        "description": info.description,
        "default": plain_value(info.default),
        "min": info.min,
        "max": info.max,
        "choices": plain_value(info.choices),
        "advanced": info.advanced,
        "invalidates": info.invalidates,
        "settable": not (info.is_output or info.kind in ("GroupAttribute", "ListAttribute")),
    }


def _search_meshroom(
    catalogue: Catalogue, query: str, node: str | None, include_advanced: bool, limit: int
) -> dict[str, Any]:
    found: dict[str, Any] = {"engine": "meshroom", "version": catalogue.version}
    words = query
    if "." in query.strip():
        try:
            found["exact"] = _parameter(catalogue, query.strip())
        except CatalogueError as err:
            found["not_found"] = str(err)
            words = query.strip().rsplit(".", 1)[-1]
    results = catalogue.search(words, node=node, include_advanced=include_advanced, limit=limit)
    found["results"] = [
        {k: plain_value(v) for k, v in asdict(r).items() if v is not None} for r in results
    ]
    if not found["results"] and "exact" not in found:
        types = sorted(
            {spec.type for spec in NODES.values() if spec.type in catalogue.node_types()}
        )
        raise ToolError(
            f"nothing in the Meshroom {catalogue.version} catalogue matches {query!r}"
            + (f" ({found['not_found']})" if "not_found" in found else "")
            + f"; search by keyword (e.g. 'depth map downscale') or within a node type the "
            f"pipeline uses: {', '.join(types)}"
        )
    return found


def _option(option: OpenMVSOption) -> dict[str, Any]:
    return {
        "path": option.path,
        "kind": option.kind,
        "default": option.default,
        "description": option.description,
        "settable": option.settable,
        "resource": option.resource,
    }


def _search_openmvs(
    catalogue: OpenMVSCatalogue, query: str, tool: str | None, limit: int
) -> dict[str, Any]:
    found: dict[str, Any] = {"engine": "openmvs", "version": catalogue.version}
    if tool is not None and tool not in catalogue.tools:
        raise ToolError(f"{tool!r} is not an OpenMVS tool; tools: {', '.join(catalogue.tools)}")
    words = query.strip()
    if "." in words:
        try:
            found["exact"] = _option(catalogue.option(words))
        except CatalogueError as err:
            found["not_found"] = str(err)
            words = words.rsplit(".", 1)[-1]
    tokens = words.lower().replace("-", " ").split()
    matches = [
        o
        for o in catalogue.options
        if o.settable
        and (tool is None or o.tool == tool)
        and all(t in f"{o.path} {o.description}".lower().replace("-", " ") for t in tokens)
    ]
    found["results"] = [_option(o) for o in matches[:limit]]
    if not found["results"] and "exact" not in found:
        raise ToolError(
            f"no settable option of OpenMVS {catalogue.version} matches {query!r}"
            + (f" ({found['not_found']})" if "not_found" in found else "")
            + f"; tools: {', '.join(catalogue.tools)}"
        )
    return found


def recipe_summary(recipe: Recipe) -> dict[str, Any]:
    return {
        "id": recipe.id,
        "version": recipe.version,
        "title": recipe.title,
        "summary": recipe.summary,
        "targets": list(recipe.targets),
        "conditions": list(recipe.conditions),
        "requires": list(recipe.requires),
        "effects": recipe.effects.model_dump(mode="json"),
        "conflicts": [c.recipe for c in recipe.conflicts],
    }


def recipe_detail(recipe: Recipe) -> dict[str, Any]:
    return recipe.model_dump(mode="json")


def recipes_listing(library: RecipeLibrary, traits: list[str] | None = None) -> dict[str, Any]:
    recipes = library.all() if traits is None else library.for_traits(traits)
    return {
        "engine_version": library.engine_version,
        "recipes": [recipe_summary(r) for r in recipes],
        "unsupported": dict(library.unsupported),
    }


def _mask_set(job: Job, version: int | None) -> MaskSet | None:
    if version is None:
        return None
    recorded = MASK_SETS.recorded(job)
    if version not in recorded:
        raise ToolError(f"no mask set {version}; {known('mask sets', recorded)}")
    return MASK_SETS.load(job, version)


def _object_frame(job: Job, version: int | None) -> ObjectFrame | None:
    if version is None:
        return None
    recorded = OBJECT_FRAMES.recorded(job)
    if version not in recorded:
        raise ToolError(f"no object frame {version}; {known('object frames', recorded)}")
    return OBJECT_FRAMES.load(job, version)


def proposal_summary(job: Job, proposal: Proposal, frame: ObjectFrame | None) -> dict[str, Any]:
    record = proposal.record
    configuration = record.configuration
    estimate = proposal.estimate.estimate
    hours = estimate.time_seconds.upper / 3600
    notes = []
    experiments = list_experiments(job)
    exceeded = budget_overrun(
        job, experiments, find_experiment(experiments, record.id), estimate.spend()
    )
    if exceeded:
        notes.append(
            f"at its upper estimate, with the runs already queued or running, this run exceeds "
            f"the remaining {', '.join(exceeded)}: starting it needs a recorded approval from "
            "the user"
        )
    if frame is not None:
        accepted = accepted_object_frame(job)
        if accepted is None or accepted.version != frame.version:
            notes.append(
                f"object frame {frame.version} is not the accepted frame (accepted: "
                f"{accepted.version if accepted else 'none'}); check it is the box you mean"
            )
    threshold = job.record.ask_threshold_hours
    if threshold is not None and hours > threshold:
        notes.append(
            f"suggestion: the upper estimate ({hours:.2f} h) is above the job's ask threshold "
            f"({threshold} h); ask the user before starting"
        )
    same = [
        e.id
        for e in experiments
        if e.id != record.id
        and e.record.fingerprint == record.fingerprint
        and (e.ran or e.state in IN_FLIGHT)
    ]
    if same:
        notes.append(
            f"same configuration as experiment(s) {', '.join(map(str, same))}: starting it is a "
            "repeat and needs a rerun reason"
        )
    return {
        "experiment": record.id,
        "state": "proposed",
        "stage": record.stage,
        "parent": record.parent,
        "fingerprint": record.fingerprint,
        "dense_engine": configuration.dense_engine,
        "selection": configuration.selection,
        "images": len(configuration.images),
        "mask_set": configuration.mask_set.name if configuration.mask_set else None,
        "object_frame": configuration.object_frame.frame if configuration.object_frame else None,
        "recipes": [f"{r.id} v{r.version}" for r in configuration.recipes],
        "changes": {s.path: s.describe() for s in configuration.settings if s.source != "pipeline"},
        "deferred": [d.model_dump(mode="json") for d in configuration.deferred],
        "deferred_requirements": [
            d.model_dump(mode="json") for d in configuration.deferred_requirements
        ],
        "invalidated_stages": list(proposal.invalidated_stages),
        "estimate": {
            "seconds": {
                "expected": estimate.time_seconds.expected,
                "upper": estimate.time_seconds.upper,
            },
            "peak_vram_mib": {
                "expected": round(estimate.peak_vram_bytes.expected / MIB),
                "upper": round(estimate.peak_vram_bytes.upper / MIB),
            },
            "disk_mb": {
                "expected": round(estimate.disk_bytes.expected / 1e6, 1),
                "upper": round(estimate.disk_bytes.upper / 1e6, 1),
            },
            "basis": estimate.basis,
            "nodes": [
                {
                    "node": n.node,
                    "seconds": {"expected": n.seconds.expected, "upper": n.seconds.upper},
                    "gpu": n.gpu,
                    "observations": n.observations,
                }
                for n in proposal.estimate.nodes
            ],
            "cached": "every node is cached" if not proposal.estimate.nodes else None,
        },
        "notes": notes,
        "ran": False,
    }


def register(server: MCPServer, services: Services) -> None:
    library = services.experiments.library

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def search_catalogue(
        query: Annotated[
            str,
            Field(
                min_length=1,
                description="Keywords ('depth map downscale') or an exact parameter path "
                "('DepthMap.downscale', 'DensifyPointCloud.resolution-level').",
            ),
        ],
        engine: Annotated[
            DenseEngine, Field(description="Meshroom's catalogue, or OpenMVS's dense tools.")
        ] = "meshroom",
        node: Annotated[
            str | None, Field(description="Only this node type (Meshroom) or tool (OpenMVS).")
        ] = None,
        include_advanced: bool = True,
        limit: Annotated[int, Field(ge=1, le=100)] = 20,
    ) -> dict[str, Any]:
        """Search the pinned engine's catalogue of node types and parameters, read from the
        installed engine. An unknown path returns its nearest valid matches; overrides must
        use paths and values the catalogue accepts."""
        if engine == "openmvs":
            return _search_openmvs(load_openmvs_catalogue(), query, node, limit)
        return _search_meshroom(
            load_catalogue(library.engine_version), query, node, include_advanced, limit
        )

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def list_recipes(
        traits: Annotated[
            list[str] | None, Field(description="Only recipes targeting any of these traits.")
        ] = None,
    ) -> dict[str, Any]:
        """The recipe library: named, versioned parameter deltas with the traits they
        target, what they require, and their expected effect on time, VRAM and noise.
        Candidates for the agent's choice; the server never picks one."""
        return recipes_listing(library, traits)

    @server.tool(structured_output=False, annotations=READ_ONLY)
    @tool_errors
    def describe_recipe(recipe_id: str) -> dict[str, Any]:
        """One recipe in full: every parameter change with its reason and confidence, its
        effects, conflicts and supported engine versions."""
        return recipe_detail(library.get(recipe_id))

    @server.tool(structured_output=False)
    @tool_errors
    def propose_experiment(
        job_id: JobId,
        stage: Annotated[
            Stage,
            Field(description="S1 sparse, S2 preview, S3 full dense and mesh, S4 texture."),
        ],
        change: Annotated[str, Field(min_length=1, description="What this experiment changes.")],
        expectation: Annotated[
            str, Field(min_length=1, description="What the agent expects it to show.")
        ],
        reason: Reason,
        recipes: Annotated[tuple[str, ...], Field(description="Recipe ids, in order.")] = (),
        overrides: Annotated[
            tuple[Override, ...],
            Field(description="One-off catalogue-validated changes, each with its reason."),
        ] = (),
        parent: Annotated[int | None, Field(ge=1, description="The experiment it builds on.")] = (
            None
        ),
        selection: str = ALL_IMAGES,
        dense_engine: DenseEngine = "meshroom",
        mask_set: Annotated[int | None, Field(ge=1, description="Mask set version.")] = None,
        object_frame: Annotated[
            int | None, Field(ge=1, description="Object frame version to bound meshing with.")
        ] = None,
        tuning_commit: Annotated[
            int | None,
            Field(
                ge=1,
                description="The tuning.committed ledger sequence number this experiment "
                "follows; recorded with it.",
            ),
        ] = None,
    ) -> dict[str, Any]:
        """Validate a configuration against the catalogue, record it as a proposed
        experiment with its hypothesis, list the stages it re-runs and estimate its cost.
        Never runs anything."""
        job = services.job(job_id)
        frame = _object_frame(job, object_frame)
        proposal = services.experiments.propose(
            job,
            stage,
            hypothesis=Hypothesis(change=change, expectation=expectation),
            reason=reason,
            recipes=recipes,
            overrides=overrides,
            parent=parent,
            selection=selection,
            dense_engine=dense_engine,
            mask_set=_mask_set(job, mask_set),
            object_frame=frame,
            tuning_commit=tuning_commit,
        )
        return proposal_summary(services.job(job_id, read_only=True), proposal, frame)
