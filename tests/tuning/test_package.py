import fcntl
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import OpenEXR
import pytest
from PIL import Image
from pruning_job import make_job, run

from reconstruct_anything.capture.curation import load_working_copies, working_copy_path
from reconstruct_anything.engine.pipeline_config import Override, configure_pipeline
from reconstruct_anything.engine.recipes import load_recipe_library
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.evaluation.outputs import run_folders
from reconstruct_anything.experiments import Hypothesis, propose_experiment
from reconstruct_anything.job import Job
from reconstruct_anything.tuning.depth_filter import emulate_filter, filter_keeps
from reconstruct_anything.tuning.package import (
    Manifest,
    PackageError,
    build_package,
    manifest_path,
    package_paths,
    read_manifest,
)

VIEWS = ("101", "102")
WIDTH, HEIGHT = 24, 20  # the photos
DEPTH_W, DEPTH_H = 12, 10  # the depth maps, downscale 2
INVALID_COLUMNS = 2  # each depth map's first two columns hold no depth
VALID = len(VIEWS) * DEPTH_H * (DEPTH_W - INVALID_COLUMNS)  # 200
LOW_SIM_STOCK = 5


def _write_exr(path: Path, channels: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {k: v.astype(np.float32) for k, v in channels.items()}) as f:
        f.write(str(path))


def _sfm_json() -> dict:
    """Two pinhole cameras looking down +z, 1 apart along x."""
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
            for v in VIEWS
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
            for k, v in enumerate(VIEWS)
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
        sfm.write_text(json.dumps(_sfm_json()))
        for view in VIEWS:
            _write_exr(folders["DepthMap_1"] / f"{view}_depthMap.exr", {"Y": self.depth[view]})
            _write_exr(folders["DepthMap_1"] / f"{view}_simMap.exr", {"Y": self.sim[view]})
            Image.fromarray(self.nmod[view]).save(
                folders["DepthMapFilter_1"] / f"{view}_nmodMap.png"
            )
            full = (HEIGHT, WIDTH)
            _write_exr(
                folders["PrepareDenseScene_1"] / f"{view}.exr",
                {"R": np.full(full, 0.5), "G": np.full(full, 0.2), "B": np.zeros(full)},
            )


def _propose(
    job: Job, stage: Stage, engine: str, overrides: dict[str, int], parent: int | None = None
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
        reason="testing",
    ).id


def _folders(job: Job, experiment: int) -> dict[str, Path]:
    return run_folders(job.paths.experiments_dir / str(experiment))


@pytest.fixture
def maps() -> Maps:
    return Maps()


@pytest.fixture
def meshroom(tmp_path: Path, maps: Maps) -> Job:
    """A Job whose experiment 1 is a finished Meshroom S2 run with the synthetic maps."""
    job = make_job(tmp_path)
    experiment = _propose(
        job,
        Stage.S2,
        "meshroom",
        {"DepthMapFilter.minNumOfConsistentCamsWithLowSimilarity": LOW_SIM_STOCK},
    )
    run(job, experiment)
    maps.write(_folders(job, experiment))
    return job


VIEW_COUNTS = (1, 4, 2, 255, 3)
PLY_HEADER = (
    "ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
    "property float x\nproperty float y\nproperty float z\n"
    "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    "property list uchar uint view_indices\nproperty list uchar float view_weights\n"
    "end_header\n"
)


def _vertex(k: int, views: int) -> bytes:
    body = struct.pack("<fffBBB", float(k), 2.0, 3.0, 10, 20, 30)
    body += struct.pack(f"<B{views}I", views, *range(views))
    return body + struct.pack("<Bf", 1, 0.5)


@pytest.fixture
def openmvs(tmp_path: Path) -> Job:
    """A Job whose experiment 2 is a finished OpenMVS S3 run with a synthetic dense cloud."""
    job = make_job(tmp_path)
    preview = _propose(job, Stage.S2, "meshroom", {})
    run(job, preview)
    experiment = _propose(job, Stage.S3, "openmvs", {}, parent=preview)
    run(job, experiment)
    ply = _folders(job, experiment)["DensifyPointCloud_1"] / "scene_dense.ply"
    body = b"".join(_vertex(k, v) for k, v in enumerate(VIEW_COUNTS))
    ply.write_bytes(PLY_HEADER.format(n=len(VIEW_COUNTS)).encode() + body)
    return job


def load_arrays(job: Job, manifest: Manifest) -> dict[str, np.ndarray]:
    _, data_path = package_paths(manifest_path(job, manifest))
    data = data_path.read_bytes()
    arrays = {}
    for a in manifest.arrays:
        assert a.offset % 8 == 0
        dtype = np.dtype(a.dtype).newbyteorder("<")
        flat = np.frombuffer(data, dtype=dtype, count=a.count * a.width, offset=a.offset)
        arrays[a.name] = flat.reshape(a.count, a.width) if a.width > 1 else flat
    return arrays


def _knob(manifest: Manifest, knob: str):
    return next(k for k in manifest.knobs if k.knob == knob)


def _job_files(job: Job) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in job.paths.root.rglob("*") if p.is_file()}


# --- Meshroom dense cloud -------------------------------------------------------------------


def test_meshroom_cloud_package_keeps_exactly_what_the_filter_keeps(
    meshroom: Job, maps: Maps
) -> None:
    manifest = build_package(meshroom, 1, "dense-cloud")
    arrays = load_arrays(meshroom, manifest)

    keep = filter_keeps(arrays["sim"], arrays["nmod"], 3, 4)

    assert manifest.items_full == manifest.items_shown == VALID
    assert not manifest.thinned
    assert int(keep.sum()) == maps.kept_by_filter(3, 4)
    assert arrays["position"].shape == (VALID, 3)
    assert arrays["color"].tolist() == [[188, 124, 0]] * VALID
    # Back-projected along each pixel's ray: the camera-frame distance is the depth.
    centres = np.repeat(np.array([[0.0, 0, 0], [1.0, 0, 0]]), VALID // 2, axis=0)
    distance = np.linalg.norm(arrays["position"] - centres, axis=1)
    assert distance == pytest.approx(maps.valid("depth"), rel=1e-5)


def test_meshroom_cloud_manifest_describes_the_knobs(meshroom: Job, maps: Maps) -> None:
    manifest = build_package(meshroom, 1, "dense-cloud")

    assert (manifest.engine, manifest.stopping_point, manifest.kind) == (
        "meshroom",
        "dense-cloud",
        "points",
    )
    assert [k.knob for k in manifest.knobs] == [
        "min-consistent-cams",
        "min-consistent-cams-low-sim",
        "max-sim",
    ]
    cams, low, sim = manifest.knobs
    assert (cams.stock, low.stock, sim.stock) == (3.0, float(LOW_SIM_STOCK), None)
    assert (cams.minimum, cams.maximum) == (0, 10)
    valid_sim = maps.valid("sim")
    assert (sim.minimum, sim.maximum) == pytest.approx((valid_sim.min(), valid_sim.max()))
    assert [a.name for a in manifest.arrays] == ["position", "color", "nmod", "sim"]
    assert manifest.notes


def test_histogram_counts_are_full_resolution(meshroom: Job, maps: Maps) -> None:
    manifest = build_package(meshroom, 1, "dense-cloud", max_points=10)
    sim, nmod = maps.valid("sim"), maps.valid("nmod")

    assert manifest.items_full == VALID and manifest.items_shown == 10
    cams = _knob(manifest, "min-consistent-cams")
    assert [t for t, _ in cams.histogram] == list(range(11))
    for threshold, removed in cams.histogram:
        expected = VALID - int(filter_keeps(sim, nmod, int(threshold), LOW_SIM_STOCK).sum())
        assert removed == expected
    for threshold, removed in _knob(manifest, "min-consistent-cams-low-sim").histogram:
        assert removed == VALID - int(filter_keeps(sim, nmod, 3, int(threshold)).sum())
    max_sim = _knob(manifest, "max-sim")
    assert 150 <= len(max_sim.histogram) <= 250
    assert max_sim.histogram[0] == (pytest.approx(sim.min()), VALID - 1)
    assert max_sim.histogram[-1] == (pytest.approx(sim.max()), 0)
    # Compared as doubles, as the browser compares a float32 score with a slider value.
    for threshold, removed in max_sim.histogram:
        assert removed == int((sim.astype(np.float64) > threshold).sum())


def test_thinning_is_uniform_and_reproducible(meshroom: Job) -> None:
    full = load_arrays(meshroom, build_package(meshroom, 1, "dense-cloud"))
    first = build_package(meshroom, 1, "dense-cloud", max_points=10)
    first_arrays = load_arrays(meshroom, first)
    for path in package_paths(manifest_path(meshroom, first)):
        path.unlink()

    second = build_package(meshroom, 1, "dense-cloud", max_points=10)
    second_arrays = load_arrays(meshroom, second)

    assert first.thinned and first.digest == second.digest
    assert first.items_shown == len(first_arrays["position"]) == 10
    for name in first_arrays:
        assert np.array_equal(first_arrays[name], second_arrays[name])
    # Every shown point is one of the full set's, with its own scores.
    rows = {
        tuple(p): (s, n)
        for p, s, n in zip(full["position"], full["sim"], full["nmod"], strict=True)
    }
    shown = first_arrays
    for p, s, n in zip(shown["position"], shown["sim"], shown["nmod"], strict=True):
        assert rows[tuple(p)] == (s, n)


def test_package_is_reused(meshroom: Job) -> None:
    first = build_package(meshroom, 1, "dense-cloud")
    paths = package_paths(manifest_path(meshroom, first))
    stamps = [p.stat().st_mtime_ns for p in paths]

    second = build_package(meshroom, 1, "dense-cloud")

    assert second == first
    assert [p.stat().st_mtime_ns for p in paths] == stamps
    assert paths[0].parent == meshroom.paths.experiments_dir / "1" / "evaluation" / "tuning"
    assert paths[0].name == f"dense-cloud-{first.digest}.json"


def test_build_refuses_pruned_sources(meshroom: Job) -> None:
    shutil.rmtree(_folders(meshroom, 1)["DepthMap_1"])
    with pytest.raises(PackageError, match="rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_unfinished_depth_maps(meshroom: Job) -> None:
    folder = _folders(meshroom, 1)["DepthMapFilter_1"]
    (folder / "status").write_text(json.dumps({"status": "RUNNING"}))
    with pytest.raises(PackageError, match="DepthMapFilter_1 is RUNNING.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_a_missing_map(meshroom: Job) -> None:
    (_folders(meshroom, 1)["DepthMapFilter_1"] / "102_nmodMap.png").unlink()
    with pytest.raises(PackageError, match="102_nmodMap.png.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_a_missing_image(meshroom: Job) -> None:
    (_folders(meshroom, 1)["PrepareDenseScene_1"] / "102.exr").unlink()
    with pytest.raises(PackageError, match="102.exr.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_a_registered_view_without_a_depth_map(meshroom: Job) -> None:
    (_folders(meshroom, 1)["DepthMap_1"] / "102_depthMap.exr").unlink()
    with pytest.raises(PackageError, match="view 102.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_a_non_finite_similarity(meshroom: Job, maps: Maps) -> None:
    sim = maps.sim["101"].copy()
    sim[5, 5] = np.nan
    _write_exr(_folders(meshroom, 1)["DepthMap_1"] / "101_simMap.exr", {"Y": sim})
    with pytest.raises(PackageError, match="view 101.*similarity"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_while_a_prune_holds_the_tuning_lock(meshroom: Job) -> None:
    fd = os.open(meshroom.paths.tuning_lock_file, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(PackageError, match="prune"):
            build_package(meshroom, 1, "dense-cloud")
    finally:
        os.close(fd)


def test_build_refuses_unfinished_experiment(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    experiment = _propose(job, Stage.S2, "meshroom", {})
    with pytest.raises(PackageError, match="proposed"):
        build_package(job, experiment, "dense-cloud")


def test_build_refuses_an_experiment_short_of_the_stopping_point(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    experiment = _propose(job, Stage.S1, "meshroom", {})
    run(job, experiment)
    with pytest.raises(PackageError, match="dense-cloud"):
        build_package(job, experiment, "dense-cloud")


def test_build_leaves_job_unchanged_except_package_and_lock(meshroom: Job) -> None:
    before = _job_files(meshroom)

    manifest = build_package(meshroom, 1, "dense-cloud")

    after = _job_files(meshroom)
    package = set(package_paths(manifest_path(meshroom, manifest)))
    assert set(after) - set(before) == package | {meshroom.paths.tuning_lock_file}
    assert {p: after[p] for p in before} == before


# --- OpenMVS dense cloud --------------------------------------------------------------------


def test_openmvs_cloud_package_has_view_counts(openmvs: Job) -> None:
    manifest = build_package(openmvs, 2, "dense-cloud")
    arrays = load_arrays(openmvs, manifest)

    assert manifest.engine == "openmvs" and manifest.items_full == len(VIEW_COUNTS)
    assert arrays["views"].tolist() == list(VIEW_COUNTS)
    assert arrays["views"].dtype == np.uint8
    assert arrays["position"][:, 0].tolist() == list(range(len(VIEW_COUNTS)))
    assert arrays["color"].tolist() == [[10, 20, 30]] * len(VIEW_COUNTS)
    (views,) = manifest.knobs
    assert (views.knob, views.stock, views.minimum, views.maximum) == ("min-views", 2.0, 1, 10)
    for threshold, removed in views.histogram:
        assert removed == sum(v < threshold for v in VIEW_COUNTS)


def test_openmvs_build_refuses_pruned_sources(openmvs: Job) -> None:
    shutil.rmtree(_folders(openmvs, 2)["DensifyPointCloud_1"])
    with pytest.raises(PackageError, match="rerun"):
        build_package(openmvs, 2, "dense-cloud")


def test_read_manifest_round_trips(meshroom: Job) -> None:
    manifest = build_package(meshroom, 1, "dense-cloud")
    assert read_manifest(manifest_path(meshroom, manifest)) == manifest
