import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from lineage import library, make_job

from reconstruct_anything.capture.curation import load_working_copies, working_copy_path
from reconstruct_anything.engine.pipeline_config import Override, configure_pipeline
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.evaluation.dense_cloud import FusedOutput, fused_artefact
from reconstruct_anything.evaluation.engine_comparison import (
    ENGINE_COMPARISONS,
    compare_engines,
    record_engine_comparison,
)
from reconstruct_anything.evaluation.evidence import EvidenceError, collect_evidence
from reconstruct_anything.experiments import (
    Bound,
    CostEstimate,
    Evaluation,
    Hypothesis,
    RunIdentity,
    RunResult,
    finish_run,
    mark_running,
    propose_experiment,
    record_evaluation,
    start_experiment,
)
from reconstruct_anything.job import Job
from reconstruct_anything.storage import StoragePolicy

GB = 10**9


def run(
    job: Job,
    tmp_path: Path,
    stage: Stage,
    *,
    engine: str = "meshroom",
    parent: int | None = None,
    features: int | None = None,
    seconds: dict[str, float] | None = None,
    metrics: dict[str, float] | None = None,
) -> int:
    copies = load_working_copies(job).copies
    images = [working_copy_path(job, i) for i in sorted(copies)]
    overrides = (
        [Override(path="FeatureExtraction.maxNbFeatures", value=features, reason="Testing.")]
        if features
        else []
    )
    configuration = configure_pipeline(
        stage, library().compose([]), images, overrides=overrides, dense_engine=engine
    )
    record = propose_experiment(
        job,
        lambda: configuration,
        hypothesis=Hypothesis(change=f"{engine} dense", expectation="a mesh"),
        parent=parent,
        reason="testing",
    )
    policy = StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "archive" / "ra",
        archive_mount=tmp_path / "archive",
        free_space_floor=GB,
    )
    estimate = CostEstimate(
        time_seconds=Bound(expected=60, upper=90),
        peak_vram_bytes=Bound(expected=0, upper=0),
        disk_bytes=Bound(expected=GB, upper=GB),
    )
    start_experiment(
        job,
        record.id,
        estimate,
        policy=policy,
        reason="testing",
        free_space=lambda _: 500 * GB,
        job_bytes=0,
        override_reason="testing",
        rerun_reason="testing",
    )
    identity = RunIdentity(
        host="enzo",
        pid=4242,
        process_group=4242,
        run_dir=str(job.paths.experiments_dir / str(record.id)),
        started_at=datetime.now(UTC),
    )
    mark_running(job, record.id, identity)
    seconds = seconds or {}
    finish_run(
        job,
        record.id,
        "succeeded",
        RunResult(
            stage_reached=stage,
            wall_clock=timedelta(seconds=sum(seconds.values()) + 5),
            gpu_hours=0.01,
            node_seconds=seconds,
            computed_nodes=tuple(seconds),
            reused_nodes=tuple(n for n in configuration.nodes if n not in seconds),
        ),
    )
    if metrics is not None:
        record_evaluation(job, record.id, Evaluation(metrics=metrics), reason="evaluated")
    return record.id


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return make_job(tmp_path)


def test_engines_on_one_solve_compare_time_and_quality(job: Job, tmp_path: Path) -> None:
    sparse = run(job, tmp_path, Stage.S1, seconds={"StructureFromMotion_1": 30.0})
    meshroom = run(
        job,
        tmp_path,
        Stage.S3,
        parent=sparse,
        seconds={"PrepareDenseScene_1": 3.0, "DepthMap_1": 40.0, "Meshing_1": 20.0},
        metrics={"mesh_components": 40.0, "dense_points": 9000.0, "sparse_points": 100.0},
    )
    openmvs = run(
        job,
        tmp_path,
        Stage.S3,
        engine="openmvs",
        parent=sparse,
        seconds={"DensifyPointCloud_1": 100.0, "RefineMesh_1": 50.0},
        metrics={"mesh_components": 3.0, "dense_points": 6000.0},
    )

    cloud = job.paths.experiments_dir / str(meshroom) / "evaluation" / "fused_dense_cloud-x.ply"
    cloud.parent.mkdir(parents=True)
    cloud.write_bytes(b"ply")
    cloud.with_suffix(".json").write_text(json.dumps({"points": 12345, "voxel": 0.003}))
    fused = fused_artefact(job, FusedOutput(cloud, 12345, 0.003, 3, reused=False))
    collect_evidence(job, meshroom, metrics=None, artefacts=[fused], reason="fused cloud")

    comparison = record_engine_comparison(job, meshroom, openmvs, reason="pick per object")

    a, b = comparison.runs
    assert (a.dense_engine, b.dense_engine) == ("meshroom", "openmvs")
    # Dense time is the S3/S4 nodes each run computed (PrepareDenseScene too), not S1's.
    assert a.dense_seconds == 63.0 and b.dense_seconds == 150.0
    assert dict(a.metrics) == {"mesh_components": 40.0, "dense_points": 9000.0}
    assert {(d.name, d.a, d.b) for d in comparison.differences} == {
        ("mesh_components", 40.0, 3.0),
        ("dense_points", 9000.0, 6000.0),
    }
    assert comparison.notes == ()
    assert (a.fused_points, a.fused_voxel) == (12345, 0.003)
    assert a.artefacts == ("fused_dense_cloud:meshroom",)
    assert b.fused_points is None
    assert ENGINE_COMPARISONS.load(job, comparison.version) == comparison
    assert job.ledger.entries()[-1].action == "evidence.engines-compared"


def test_engines_on_different_solves_do_not_compare(job: Job, tmp_path: Path) -> None:
    first = run(job, tmp_path, Stage.S1)
    second = run(job, tmp_path, Stage.S1, features=5000)
    a = run(job, tmp_path, Stage.S3, parent=first)
    b = run(job, tmp_path, Stage.S3, engine="openmvs", parent=second, features=5000)
    with pytest.raises(EvidenceError, match="not run on the same solve"):
        compare_engines(job, a, b)


def test_a_comparison_says_what_it_lacks(job: Job, tmp_path: Path) -> None:
    sparse = run(job, tmp_path, Stage.S1)
    a = run(job, tmp_path, Stage.S3, parent=sparse, seconds={"DepthMap_1": 1.0})
    b = run(job, tmp_path, Stage.S3, parent=sparse, seconds={"Meshing_1": 1.0})
    notes = compare_engines(job, a, b).notes
    assert "both ran the meshroom dense engine" in notes
    assert any("no dense metrics" in n for n in notes)
