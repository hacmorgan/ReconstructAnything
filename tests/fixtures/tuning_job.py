"""A synthetic Meshroom dense-cloud job for tuning tests: two views' depth, similarity and
consistent-camera maps in the run folders of a finished S2 experiment (no engine)."""

import json
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image
from pruning_job import make_job, run

from reconstruct_anything.capture.curation import load_working_copies, working_copy_path
from reconstruct_anything.engine.pipeline_config import Override, configure_pipeline
from reconstruct_anything.engine.recipes import load_recipe_library
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.evaluation.outputs import run_folders
from reconstruct_anything.experiments import Hypothesis, propose_experiment
from reconstruct_anything.job import Job
from reconstruct_anything.tuning.depth_filter import emulate_filter

VIEWS = ("101", "102")
WIDTH, HEIGHT = 24, 20  # the photos
DEPTH_W, DEPTH_H = 12, 10  # the depth maps, downscale 2
INVALID_COLUMNS = 2  # each depth map's first two columns hold no depth
VALID = len(VIEWS) * DEPTH_H * (DEPTH_W - INVALID_COLUMNS)  # 200
LOW_SIM_STOCK = 5


def write_exr(path: Path, channels: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {k: v.astype(np.float32) for k, v in channels.items()}) as f:
        f.write(str(path))


def sfm_json(views: tuple[str, ...] = VIEWS) -> dict:
    """Pinhole cameras looking down +z, 1 apart along x (two by default)."""
    return {
        "views": [
            {
                "viewId": v,
                "poseId": v,
                "intrinsicId": "1",
                "path": f"/photos/{v}.png",
                "width": str(WIDTH),
                "height": str(HEIGHT),
            }
            for v in views
        ],
        "intrinsics": [
            {
                "intrinsicId": "1",
                "type": "pinhole",
                "width": str(WIDTH),
                "height": str(HEIGHT),
                "sensorWidth": "36.0",
                "sensorHeight": "27.0",
                "focalLength": str(20.0 * 36.0 / WIDTH),
                "principalPoint": ["0.0", "0.0"],
                "distortionType": "none",
            }
        ],
        "poses": [
            {
                "poseId": v,
                "pose": {
                    "transform": {
                        "rotation": ["1", "0", "0", "0", "1", "0", "0", "0", "1"],
                        "center": [str(float(k)), "0.0", "0.0"],
                    }
                },
            }
            for k, v in enumerate(views)
        ],
        "structure": [],
    }


class Maps:
    """The synthetic unfiltered depth, similarity and consistent-camera maps of each view."""

    def __init__(self, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.depth, self.sim, self.nmod = {}, {}, {}
        for view in VIEWS:
            depth = rng.uniform(1.5, 2.5, (DEPTH_H, DEPTH_W))
            depth[:, :INVALID_COLUMNS] = 0.0
            self.depth[view] = depth.astype(np.float32)
            self.sim[view] = rng.uniform(-1.0, 3.0, (DEPTH_H, DEPTH_W)).astype(np.float32)
            self.nmod[view] = rng.integers(0, 7, (DEPTH_H, DEPTH_W)).astype(np.uint8)

    def valid(self, name: str) -> np.ndarray:
        maps = getattr(self, name)
        return np.concatenate([maps[v][self.depth[v] > 0] for v in VIEWS])

    def kept_by_filter(self, min_cc: int, min_cc_low: int) -> int:
        kept = 0
        for v in VIEWS:
            filtered, _ = emulate_filter(
                self.depth[v], self.sim[v], self.nmod[v], min_cc, min_cc_low
            )
            kept += int(((filtered > 0) & (self.depth[v] > 0)).sum())
        return kept

    def write(self, folders: dict[str, Path]) -> None:
        sfm = folders["ConvertSfMFormat_1"] / "sfm.json"
        sfm.write_text(json.dumps(sfm_json()))
        for view in VIEWS:
            write_exr(folders["DepthMap_1"] / f"{view}_depthMap.exr", {"Y": self.depth[view]})
            write_exr(folders["DepthMap_1"] / f"{view}_simMap.exr", {"Y": self.sim[view]})
            Image.fromarray(self.nmod[view]).save(
                folders["DepthMapFilter_1"] / f"{view}_nmodMap.png"
            )
            full = (HEIGHT, WIDTH)
            write_exr(
                folders["PrepareDenseScene_1"] / f"{view}.exr",
                {"R": np.full(full, 0.5), "G": np.full(full, 0.2), "B": np.zeros(full)},
            )


def propose_stage(
    job: Job,
    stage: Stage,
    engine: str,
    overrides: dict[str, float],
    parent: int | None = None,
    tuning_commit: int | None = None,
) -> int:
    copies = load_working_copies(job).copies
    chosen = configure_pipeline(
        stage,
        load_recipe_library().compose([]),
        [working_copy_path(job, i) for i in sorted(copies)],
        overrides=[Override(path=p, value=v, reason="Testing.") for p, v in overrides.items()],
        dense_engine=engine,
    )
    return propose_experiment(
        job,
        lambda: chosen,
        hypothesis=Hypothesis(change=f"{stage} on {engine}", expectation="works"),
        parent=parent,
        tuning_commit=tuning_commit,
        reason="testing",
    ).id


def folders_of(job: Job, experiment: int) -> dict[str, Path]:
    return run_folders(job.paths.experiments_dir / str(experiment))


def meshroom_cloud_job(root: Path, maps: Maps | None = None) -> Job:
    """A Job under `root / "jobs"` whose experiment 1 is a finished Meshroom S2 run with the
    synthetic maps."""
    job = make_job(root)
    experiment = propose_stage(
        job,
        Stage.S2,
        "meshroom",
        {"DepthMapFilter.minNumOfConsistentCamsWithLowSimilarity": LOW_SIM_STOCK},
    )
    run(job, experiment)
    (maps or Maps()).write(folders_of(job, experiment))
    return job
