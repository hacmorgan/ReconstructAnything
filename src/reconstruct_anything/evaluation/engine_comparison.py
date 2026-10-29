"""Comparing dense engines on one solve, recorded as evidence (Task 32).

On the xylophone captures OpenMVS gave far cleaner meshes than Meshroom's Meshing, while the
fused Meshroom depth maps kept more thin, weakly seen parts. Which is better depends on the
object, so the agent compares the two on the same S1 parent and picks per object: a comparison
holds, for each experiment, its dense engine, the time its dense stages took (the nodes it
computed, from the run's own per-node times), and its quality numbers (the recorded metrics,
and the mean reprojection scores when its evidence has them), with the metric differences.

Both experiments must have run on the same solve (equal StructureFromMotion and SfM-convert
fingerprints), or the numbers compare reconstructions of different cameras. Comparisons are
versioned documents (`ENGINE_COMPARISONS`), ledgered like evidence bundles.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, NonNegativeFloat, PositiveInt

from ..engine.stages import DenseEngine, Stage, stage_of
from ..experiments.experiment import Experiment, ExperimentState, get_experiment
from ..job import Actor, DocumentStore, Job
from .evidence import EvidenceError, latest_evidence

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

SOLVE_NODES = ("StructureFromMotion_1", "ConvertSfMFormat_1")
# Metric families that describe dense quality, by name prefix.
QUALITY_PREFIXES = ("dense_", "mesh_", "untextured_face_share", "texture_coverage")


class EngineRun(BaseModel):
    model_config = _MODEL_CONFIG

    experiment: PositiveInt
    dense_engine: DenseEngine
    stage: Stage
    stage_reached: Stage | None
    state: ExperimentState
    wall_clock_seconds: NonNegativeFloat | None
    # Seconds of the dense and texture nodes this run computed (reused ones cost nothing).
    dense_seconds: NonNegativeFloat
    dense_nodes: tuple[str, ...]
    metrics: tuple[tuple[str, float], ...]
    # Mean silhouette scores of the latest scored reprojection in its evidence, if any.
    reprojection_missing: float | None = None
    reprojection_agreement: float | None = None
    reprojection_mask_set: str | None = None
    artefacts: tuple[str, ...] = ()
    # The fused dense cloud in its evidence (a Meshroom run's), from the cloud's own meta.
    fused_points: int | None = None
    fused_voxel: float | None = None


class MetricDifference(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    a: float
    b: float


class EngineComparison(BaseModel):
    model_config = _MODEL_CONFIG

    version: PositiveInt
    experiments: tuple[PositiveInt, PositiveInt]
    # The solve both ran on: its SfM node fingerprint.
    sfm_fingerprint: str
    runs: tuple[EngineRun, EngineRun]
    differences: tuple[MetricDifference, ...]
    notes: tuple[str, ...] = ()


ENGINE_COMPARISONS = DocumentStore.versioned(
    kind="engine comparison",
    model=EngineComparison,
    folder=lambda paths: paths.evidence_dir / "engine_comparisons",
    action="evidence.engines-compared",
)


def _metrics(job: Job, experiment: Experiment) -> tuple[tuple[str, float], ...]:
    if experiment.evaluation is not None and experiment.evaluation.metrics:
        found = experiment.evaluation.metrics
    else:
        evidence = latest_evidence(job, experiment.id)
        found = evidence.metrics.metrics.headline() if evidence and evidence.metrics else ()
    return tuple((n, v) for n, v in found if n.startswith(QUALITY_PREFIXES))


def _engine_run(job: Job, experiment: Experiment) -> EngineRun:
    configuration = experiment.record.configuration
    result = experiment.result
    dense = tuple(
        n
        for n in configuration.nodes
        if result is not None
        and n in result.computed_nodes
        and stage_of(n, configuration.stage) in (Stage.S3, Stage.S4)
    )
    seconds = dict(result.node_seconds) if result else {}
    evidence = latest_evidence(job, experiment.id)
    missing = agreement = mask_set = None
    if evidence is not None:
        scored = [r for r in evidence.reprojections if r.report.scored and r.report.scores]
        if scored:
            report = scored[-1].report
            scores = list(report.scores.values())
            missing = sum(s.missing for s in scores) / len(scores)
            agreement = sum(s.agreement for s in scores) / len(scores)
            mask_set = report.mask_set.name if report.mask_set else None
    fused_points = fused_voxel = None
    for artefact in evidence.artefacts if evidence else ():
        if artefact.role != "fused_dense_cloud":
            continue
        path = Path(artefact.path)
        meta = (path if path.is_absolute() else job.paths.root / path).with_suffix(".json")
        try:
            known = json.loads(meta.read_text())
            fused_points, fused_voxel = int(known["points"]), float(known["voxel"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return EngineRun(
        fused_points=fused_points,
        fused_voxel=fused_voxel,
        experiment=experiment.id,
        dense_engine=configuration.dense_engine,
        stage=configuration.stage,
        stage_reached=result.stage_reached if result else None,
        state=experiment.state,
        wall_clock_seconds=result.wall_clock.total_seconds() if result else None,
        dense_seconds=sum(seconds.get(n, 0.0) for n in dense),
        dense_nodes=dense,
        metrics=_metrics(job, experiment),
        reprojection_missing=missing,
        reprojection_agreement=agreement,
        reprojection_mask_set=mask_set,
        artefacts=tuple(a.key for a in evidence.artefacts) if evidence else (),
    )


def compare_engines(job: Job, a: int, b: int) -> EngineComparison:
    """The comparison of experiments `a` and `b`, unrecorded (version 1 placeholder)."""
    if a == b:
        raise EvidenceError("compare two different experiments")
    first, second = get_experiment(job, a), get_experiment(job, b)
    for experiment in (first, second):
        if experiment.result is None:
            raise EvidenceError(f"experiment {experiment.id} has not run; nothing to compare")
    fps = [e.record.configuration.fingerprints_by_node for e in (first, second)]
    differing = [n for n in SOLVE_NODES if fps[0].get(n) != fps[1].get(n)]
    if differing:
        raise EvidenceError(
            f"experiments {a} and {b} did not run on the same solve ({', '.join(differing)} "
            "differ); compare engines on children of one S1 experiment"
        )
    runs = (_engine_run(job, first), _engine_run(job, second))
    notes = _notes(runs)
    there = dict(runs[1].metrics)
    differences = tuple(
        MetricDifference(name=n, a=v, b=there[n]) for n, v in runs[0].metrics if n in there
    )
    return EngineComparison(
        version=1,
        experiments=(a, b),
        sfm_fingerprint=fps[0][SOLVE_NODES[0]],
        runs=runs,
        differences=differences,
        notes=notes,
    )


def _notes(runs: Sequence[EngineRun]) -> tuple[str, ...]:
    notes = []
    if runs[0].dense_engine == runs[1].dense_engine:
        notes.append(f"both ran the {runs[0].dense_engine} dense engine")
    for run in runs:
        if run.state not in (ExperimentState.SUCCEEDED, ExperimentState.EVALUATED):
            notes.append(f"experiment {run.experiment} is {run.state}")
        if not run.metrics:
            notes.append(f"experiment {run.experiment} has no dense metrics recorded yet")
        if not run.dense_nodes:
            notes.append(
                f"experiment {run.experiment} computed no dense nodes (all reused): its time "
                "is an earlier run's"
            )
    masks = {r.reprojection_mask_set for r in runs}
    if None not in masks and len(masks) > 1:
        notes.append("their reprojections used different mask sets: scores are not comparable")
    return tuple(notes)


def record_engine_comparison(
    job: Job, a: int, b: int, *, actor: Actor = "agent", reason: str
) -> EngineComparison:
    """Compare and record; the comparison is the evidence the agent cites for its choice."""
    comparison = compare_engines(job, a, b)
    return ENGINE_COMPARISONS.create_next(
        job,
        lambda version: comparison.model_copy(update={"version": version}),
        actor=actor,
        reason=reason,
        details={"experiments": [a, b]},
    )


__all__ = [
    "ENGINE_COMPARISONS",
    "EngineComparison",
    "EngineRun",
    "MetricDifference",
    "compare_engines",
    "record_engine_comparison",
]
