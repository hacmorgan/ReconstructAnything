"""Runs on a fake engine for the experimentation and evaluation tools.

`FakeRunner` launches nothing: a start writes the run plan at the node folders the services
resolve and records the run; a wait finishes it as told (`outcomes`), writing the outputs
evaluation reads into the planned folders: every node SUCCESS, a synthetic solve's `sfm.json`
and, for a dense stage, a box mesh around the scene's body in Meshroom's OBJ frame.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from synthetic_scene import SyntheticScene
from synthetic_solve import write_sfm

from reconstruct_anything._files import write_atomic
from reconstruct_anything.alicevision import OBJ_TO_SFM
from reconstruct_anything.engine.stages import NODES
from reconstruct_anything.evaluation.outputs import MESH_NODE, SFM_JSON_NODE
from reconstruct_anything.experiments import (
    ExperimentState,
    Failure,
    RunIdentity,
    RunResult,
    finish_run,
    get_experiment,
    mark_running,
)
from reconstruct_anything.experiments.cost_model import GpuMemory
from reconstruct_anything.experiments.runner import Reattachment, RunProgress
from reconstruct_anything.experiments.supervisor import PLAN_FILE, PlannedNode, RunPlan
from reconstruct_anything.job import Job

GIB = 2**30
# `pruning_job` lays the cache out with 24-character uids; AliceVision's are 40, which is what
# `SfmIdentity.of_file` recognises as a node key.
PRUNING_UID = 24
ENGINE_UID = 40


def roomy_gpu() -> GpuMemory:
    return GpuMemory(index=0, name="fake", total_bytes=4 * GIB, used_bytes=0, free_bytes=4 * GIB)


def write_box_obj(path: Path, centre: np.ndarray, half: float) -> None:
    """A closed box, written as Meshroom writes meshes: in the flipped OBJ frame."""
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    vertices = (corners + centre) * OBJ_TO_SFM
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1]]
    faces += [[2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")


class FakeRunner:
    def __init__(self, scene: SyntheticScene, photos: Path, prepare, install) -> None:
        self.scene = scene
        self.photos = photos
        self.prepare = prepare
        self.install = install
        # Experiment id -> "succeeded" (default), "failed", or "running" (never ends).
        self.outcomes: dict[int, str] = {}
        self.waits: list[float] = []
        # Experiments whose next wait sees another tool write to the job first.
        self.interrupted: set[int] = set()

    def folders(self, job: Job, experiment_id: int) -> dict[str, Path]:
        import tempfile

        configuration = get_experiment(job, experiment_id).record.configuration
        with tempfile.TemporaryDirectory() as scratch:
            prepared = self.prepare(
                configuration, Path(scratch), job.paths.cache_dir, install=self.install
            )
        return dict(prepared.resolved.folders)

    def start(self, job: Job, experiment_id: int, *, reason: str = "") -> RunProgress:
        configuration = get_experiment(job, experiment_id).record.configuration
        folders = self.folders(job, experiment_id)
        run_dir = job.paths.experiments_dir / str(experiment_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        plan = RunPlan(
            experiment=experiment_id,
            stage=configuration.stage,
            command=("meshroom_compute", "engine.mg"),
            cache_dir=str(job.paths.cache_dir),
            nodes=tuple(
                PlannedNode(name=n, node_type=NODES[n].type, folder=str(folders[n]))
                for n in configuration.nodes
            ),
            to_execute=(),
            cached_starts=(),
            hot_root=str(job.paths.root.parent),
            floor_bytes=0,
            poll_seconds=1.0,
        )
        write_atomic(run_dir / PLAN_FILE, plan.model_dump_json(indent=2).encode())
        mark_running(
            job,
            experiment_id,
            RunIdentity(
                host="test",
                pid=4242,
                process_group=4242,
                run_dir=str(run_dir),
                started_at=datetime(2026, 10, 1, 10, 0, tzinfo=UTC),
            ),
        )
        return self.status(job, experiment_id)

    def _write_outputs(self, folders: dict[str, Path]) -> None:
        for name, folder in folders.items():
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "status").write_text(json.dumps({"status": "SUCCESS"}))
            if name == SFM_JSON_NODE and not (folder / "sfm.json").exists():
                write_sfm(folder / "sfm.json", self.scene.cameras, self.scene.points, self.photos)
            if name == MESH_NODE:
                half = 0.3 * self.scene.scale
                write_box_obj(folder / "mesh.obj", self.scene.body_centre, half)

    def status(self, job: Job, experiment_id: int) -> RunProgress:
        experiment = get_experiment(job, experiment_id)
        return RunProgress(
            experiment=experiment_id,
            state=experiment.state,
            failure=experiment.failure,
            current_node="FeatureExtraction_1"
            if experiment.state == ExperimentState.RUNNING
            else None,
        )

    def wait(self, job: Job, experiment_id: int, timeout: float) -> RunProgress:
        self.waits.append(timeout)
        if experiment_id in self.interrupted:
            self.interrupted.discard(experiment_id)
            Job.open(job.paths.root.parent, job.id).log_event("agent", "note", "meanwhile")
        experiment = get_experiment(job, experiment_id)
        outcome = self.outcomes.get(experiment_id, "succeeded")
        if experiment.state != ExperimentState.RUNNING or outcome == "running":
            return self.status(job, experiment_id)
        folders = self.folders(job, experiment_id)
        result = RunResult(
            stage_reached=experiment.record.stage,
            wall_clock=timedelta(minutes=2),
            gpu_hours=0.03,
        )
        if outcome == "failed":
            failure = Failure(
                failure_class="out-of-gpu-memory",
                message="DepthMap ran out of GPU memory",
                node="DepthMap_1",
                remedies=("suggestion: raise DepthMap.downscale",),
            )
            finish_run(job, experiment_id, "failed", result, failure=failure)
        else:
            self._write_outputs(folders)
            finish_run(job, experiment_id, "succeeded", result)
        return self.status(job, experiment_id)

    def cancel(self, job: Job, experiment_id: int, *, reason: str) -> RunProgress:
        result = RunResult(wall_clock=timedelta(seconds=30), gpu_hours=0.0)
        finish_run(job, experiment_id, "cancelled", result, reason=reason)
        return self.status(job, experiment_id)

    def reattach(self, job: Job) -> Reattachment:
        return Reattachment()

    def stop_orphan(self, job: Job) -> bool:
        return False
