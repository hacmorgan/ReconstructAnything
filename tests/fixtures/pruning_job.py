"""A synthetic Job whose experiments have run, with run plans and engine cache folders, for
pruning and archiving tests. No engine: each node's folder is `cache/<type>/<fingerprint>`, so
experiments share folders exactly where their node fingerprints (a superset of the engine's
uid inputs) agree, as a child reuses its parent's nodes.

`build_scenario` makes the lineage below. Run as a script, it regenerates the committed copy at
`tests/fixtures/job_with_experiments` (not ended; experiment 4 pinned):

    1 S1 baseline, evaluated
    ├── 2 S2, evaluated                      (the best, when a test ends the job)
    ├── 3 S2 at downscale 8, failed at Meshing (its depth maps are its own)
    └── 4 S2 with fewer Meshing points, evaluated, pinned (shares 2's depth maps)
    5 S1 with fewer features, evaluated      (superseded: shares only CameraInit)
    6 S1 proposed, never run
"""

import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image

from reconstruct_anything._files import write_atomic
from reconstruct_anything.capture import load_image_set, prepare_working_copies
from reconstruct_anything.capture.curation import load_working_copies, working_copy_path
from reconstruct_anything.engine.pipeline_config import (
    Override,
    PipelineConfiguration,
    configure_pipeline,
)
from reconstruct_anything.engine.recipes import load_recipe_library
from reconstruct_anything.engine.stages import NODES, Stage
from reconstruct_anything.experiments import (
    Bound,
    CostEstimate,
    Evaluation,
    Failure,
    Hypothesis,
    RunIdentity,
    RunResult,
    finish_run,
    get_experiment,
    mark_running,
    propose_experiment,
    record_evaluation,
    start_experiment,
)
from reconstruct_anything.experiments.supervisor import PLAN_FILE, PlannedNode, RunPlan
from reconstruct_anything.job import Job
from reconstruct_anything.storage import StoragePolicy
from reconstruct_anything.storage.retention import pin_experiment

COMMITTED = Path(__file__).parent / "job_with_experiments"
NODE_BYTES = 4096


class StepClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 10, 1, 9, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


def make_job(root: Path) -> Job:
    capture = root / "capture"
    capture.mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (32, 24), (i * 60, 80, 120)).save(capture / f"IMG_{i}.jpg", quality=80)
    job = Job.create(
        root / "jobs",
        prompt="Reconstruct the object",
        data_path=capture,
        name="pruning",
        clock=StepClock(),
    )
    prepare_working_copies(job, load_image_set(capture))
    return job


def configuration(
    job: Job, stage: Stage = Stage.S1, overrides: dict[str, Any] | None = None
) -> PipelineConfiguration:
    copies = load_working_copies(job).copies
    images = [working_copy_path(job, i) for i in sorted(copies)]
    return configure_pipeline(
        stage,
        load_recipe_library().compose([]),
        images,
        overrides=[
            Override(path=p, value=v, reason="Testing.") for p, v in (overrides or {}).items()
        ],
    )


def propose(
    job: Job,
    stage: Stage = Stage.S1,
    overrides: dict[str, Any] | None = None,
    *,
    parent: int | None = None,
) -> int:
    chosen = configuration(job, stage, overrides)
    record = propose_experiment(
        job,
        lambda: chosen,
        hypothesis=Hypothesis(change=f"{stage} {overrides or 'defaults'}", expectation="works"),
        parent=parent,
        reason="testing",
    )
    return record.id


def node_folder(job: Job, node: str, fingerprint: str) -> Path:
    return job.paths.cache_dir / NODES[node].type / fingerprint[:24]


def queue(job: Job, experiment_id: int, *, rerun_reason: str | None = None) -> None:
    start_experiment(
        job,
        experiment_id,
        CostEstimate(
            time_seconds=Bound(expected=60, upper=90),
            peak_vram_bytes=Bound(expected=0, upper=0),
            disk_bytes=Bound(expected=0, upper=0),
        ),
        policy=StoragePolicy(hot_root=job.paths.root.parent, free_space_floor=0),
        reason="testing",
        free_space=lambda _: 10**15,
        job_bytes=0,
        rerun_reason=rerun_reason,
    )


def launch(job: Job, experiment_id: int, *, fail_at: str | None = None) -> None:
    """Mark a queued experiment running, writing its run plan and the folders it computes."""
    config = get_experiment(job, experiment_id).record.configuration
    run_dir = job.paths.experiments_dir / str(experiment_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    nodes = tuple(
        PlannedNode(name=n, node_type=NODES[n].type, folder=str(node_folder(job, n, f)))
        for n, f in config.node_fingerprints
    )
    plan = RunPlan(
        experiment=experiment_id,
        stage=config.stage,
        command=("meshroom_compute", "engine.mg"),
        cache_dir=str(job.paths.cache_dir),
        nodes=nodes,
        to_execute=(),
        cached_starts=(),
        hot_root=str(job.paths.root.parent),
        floor_bytes=0,
        poll_seconds=1.0,
    )
    write_atomic(run_dir / PLAN_FILE, plan.model_dump_json(indent=2).encode())
    for node in nodes:
        if node.name == fail_at:
            break
        folder = Path(node.folder)
        if (folder / "status").exists():
            continue  # reused from the cache
        folder.mkdir(parents=True)
        (folder / "status").write_text(json.dumps({"status": "SUCCESS"}))
        (folder / "output.bin").write_bytes(bytes(NODE_BYTES))
    mark_running(
        job,
        experiment_id,
        RunIdentity(
            host="test",
            pid=4242,
            process_group=4242,
            run_dir=str(run_dir),
            started_at=datetime(2026, 10, 1, 10, 0, 0, tzinfo=UTC),
        ),
    )


def run(
    job: Job,
    experiment_id: int,
    *,
    fail_at: str | None = None,
    evaluate: bool = True,
    rerun_reason: str | None = None,
) -> None:
    queue(job, experiment_id, rerun_reason=rerun_reason)
    launch(job, experiment_id, fail_at=fail_at)
    result = RunResult(wall_clock=timedelta(minutes=1), gpu_hours=0.01)
    if fail_at is None:
        finish_run(job, experiment_id, "succeeded", result)
    else:
        failure = Failure(failure_class="out-of-gpu-memory", message="oom", node=fail_at)
        finish_run(job, experiment_id, "failed", result, failure=failure)
    if evaluate:
        record_evaluation(job, experiment_id, Evaluation(metrics={"points": 1.0}), reason="t")


def build_scenario(root: Path) -> Job:
    job = make_job(root)
    run(job, propose(job))
    run(job, propose(job, Stage.S2, parent=1))
    run(job, propose(job, Stage.S2, {"DepthMap.downscale": 8}, parent=1), fail_at="Meshing_1")
    run(job, propose(job, Stage.S2, {"Meshing.maxPoints": 500_000}, parent=1))
    run(job, propose(job, Stage.S1, {"FeatureExtraction.maxNbFeatures": 5000}))
    propose(job)
    pin_experiment(job, 4, reason="the user likes its mesh")
    return job


def regenerate(destination: Path = COMMITTED) -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        job = build_scenario(Path(scratch))
        shutil.rmtree(destination, ignore_errors=True)
        shutil.copytree(job.paths.root, destination, ignore=shutil.ignore_patterns(".*lock"))


if __name__ == "__main__":
    regenerate(Path(sys.argv[1]) if len(sys.argv) > 1 else COMMITTED)
