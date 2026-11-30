import fcntl
import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from pruning_job import make_job, run
from tuning_job import (
    LOW_SIM_STOCK,
    VALID,
    Maps,
    folders_of,
    meshroom_cloud_job,
    propose_stage,
    write_exr,
)
from tuning_manifest import make_manifest

from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.job import Job
from reconstruct_anything.storage.prune import prune
from reconstruct_anything.tuning import package_clouds
from reconstruct_anything.tuning.commit import record_commit
from reconstruct_anything.tuning.depth_filter import filter_keeps
from reconstruct_anything.tuning.package import (
    PACKAGE_DIR,
    Manifest,
    PackageError,
    build_package,
    manifest_path,
    package_paths,
    read_manifest,
)


@pytest.fixture
def maps() -> Maps:
    return Maps()


@pytest.fixture
def meshroom(tmp_path: Path, maps: Maps) -> Job:
    """A Job whose experiment 1 is a finished Meshroom S2 run with the synthetic maps."""
    return meshroom_cloud_job(tmp_path, maps)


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
    preview = propose_stage(job, Stage.S2, "meshroom", {})
    run(job, preview)
    experiment = propose_stage(job, Stage.S3, "openmvs", {}, parent=preview)
    run(job, experiment)
    ply = folders_of(job, experiment)["DensifyPointCloud_1"] / "scene_dense.ply"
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
    (note,) = manifest.notes
    assert "max-sim is exact about which depth samples enter" in note and "min_views" in note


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


def test_package_is_reused_after_its_experiment_is_pruned(meshroom: Job) -> None:
    first = build_package(meshroom, 1, "dense-cloud")

    result = prune(meshroom, experiments=[1], reason="free the cache")

    assert result.plan.items
    assert not folders_of(meshroom, 1)["DepthMap_1"].exists()
    assert build_package(meshroom, 1, "dense-cloud") == first


def test_max_sim_stock_is_the_committed_value(meshroom: Job) -> None:
    plain = build_package(meshroom, 1, "dense-cloud")
    assert _knob(plain, "max-sim").stock is None

    record_commit(meshroom, make_manifest(("max-sim",)), {"max-sim": 1.25}, None)
    committed = build_package(meshroom, 1, "dense-cloud")

    assert _knob(committed, "max-sim").stock == 1.25
    assert committed.digest != plain.digest


def test_build_refuses_pruned_sources(meshroom: Job) -> None:
    shutil.rmtree(folders_of(meshroom, 1)["DepthMap_1"])
    with pytest.raises(PackageError, match="rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_unfinished_depth_maps(meshroom: Job) -> None:
    folder = folders_of(meshroom, 1)["DepthMapFilter_1"]
    (folder / "status").write_text(json.dumps({"status": "RUNNING"}))
    with pytest.raises(PackageError, match="DepthMapFilter_1 is RUNNING.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_a_missing_map(meshroom: Job) -> None:
    (folders_of(meshroom, 1)["DepthMapFilter_1"] / "102_nmodMap.png").unlink()
    with pytest.raises(PackageError, match="102_nmodMap.png.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_a_missing_image(meshroom: Job) -> None:
    (folders_of(meshroom, 1)["PrepareDenseScene_1"] / "102.exr").unlink()
    with pytest.raises(PackageError, match="102.exr.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_a_registered_view_without_a_depth_map(meshroom: Job) -> None:
    (folders_of(meshroom, 1)["DepthMap_1"] / "102_depthMap.exr").unlink()
    with pytest.raises(PackageError, match="view 102.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_a_non_finite_similarity(meshroom: Job, maps: Maps) -> None:
    sim = maps.sim["101"].copy()
    sim[5, 5] = np.nan
    write_exr(folders_of(meshroom, 1)["DepthMap_1"] / "101_simMap.exr", {"Y": sim})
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


def test_build_refuses_an_unreadable_consistent_cameras_image(meshroom: Job) -> None:
    (folders_of(meshroom, 1)["DepthMapFilter_1"] / "102_nmodMap.png").write_bytes(b"not a png")
    with pytest.raises(PackageError, match="102_nmodMap.png.*not a readable image.*rerun"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_maps_that_differ_in_size(meshroom: Job, maps: Maps) -> None:
    short = maps.sim["101"][:-1]
    write_exr(folders_of(meshroom, 1)["DepthMap_1"] / "101_simMap.exr", {"Y": short})
    with pytest.raises(PackageError, match="view 101.*differ in size"):
        build_package(meshroom, 1, "dense-cloud")


def test_build_refuses_an_experiment_that_does_not_exist(meshroom: Job) -> None:
    with pytest.raises(PackageError, match="no experiment 99"):
        build_package(meshroom, 99, "dense-cloud")


def test_build_refuses_unfinished_experiment(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    experiment = propose_stage(job, Stage.S2, "meshroom", {})
    with pytest.raises(PackageError, match="proposed"):
        build_package(job, experiment, "dense-cloud")


def test_build_refuses_an_experiment_short_of_the_stopping_point(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    experiment = propose_stage(job, Stage.S1, "meshroom", {})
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
    shutil.rmtree(folders_of(openmvs, 2)["DensifyPointCloud_1"])
    with pytest.raises(PackageError, match="rerun"):
        build_package(openmvs, 2, "dense-cloud")


def test_openmvs_build_refuses_a_missing_cloud_file(openmvs: Job) -> None:
    (folders_of(openmvs, 2)["DensifyPointCloud_1"] / "scene_dense.ply").unlink()
    with pytest.raises(PackageError, match="scene_dense.ply is missing.*rerun"):
        build_package(openmvs, 2, "dense-cloud")


def test_openmvs_build_refuses_an_empty_cloud(openmvs: Job) -> None:
    ply = folders_of(openmvs, 2)["DensifyPointCloud_1"] / "scene_dense.ply"
    ply.write_bytes(PLY_HEADER.format(n=0).encode())
    with pytest.raises(PackageError, match="holds no points.*rerun"):
        build_package(openmvs, 2, "dense-cloud")


def test_read_manifest_round_trips(meshroom: Job) -> None:
    manifest = build_package(meshroom, 1, "dense-cloud")
    assert read_manifest(manifest_path(meshroom, manifest)) == manifest


def test_openmvs_cloud_without_colours_says_it_is_shown_grey(openmvs: Job) -> None:
    ply = folders_of(openmvs, 2)["DensifyPointCloud_1"] / "scene_dense.ply"
    header = PLY_HEADER.replace(
        "property uchar red\nproperty uchar green\nproperty uchar blue\n", ""
    )
    body = b"".join(
        struct.pack("<fff", float(k), 2.0, 3.0)
        + struct.pack(f"<B{v}I", v, *range(v))
        + struct.pack("<Bf", 1, 0.5)
        for k, v in enumerate(VIEW_COUNTS)
    )
    ply.write_bytes(header.format(n=len(VIEW_COUNTS)).encode() + body)

    manifest = build_package(openmvs, 2, "dense-cloud")

    assert load_arrays(openmvs, manifest)["color"].tolist() == [[128] * 3] * len(VIEW_COUNTS)
    assert any("shown grey" in n for n in manifest.notes)


def test_build_refuses_arrays_of_different_lengths(meshroom: Job, monkeypatch) -> None:
    real = package_clouds.back_project

    def short(depth, camera):
        points, pixels = real(depth, camera)
        return points[1:], pixels[1:]

    monkeypatch.setattr(package_clouds, "back_project", short)

    with pytest.raises(PackageError, match="positions.*similarit"):
        build_package(meshroom, 1, "dense-cloud")


def test_an_unopenable_tuning_lock_file_is_a_package_error(meshroom: Job) -> None:
    meshroom.paths.tuning_lock_file.mkdir()
    with pytest.raises(PackageError, match="tuning lock file") as raised:
        build_package(meshroom, 1, "dense-cloud")
    assert isinstance(raised.value.__cause__, OSError)


def test_a_package_that_cannot_be_written_is_a_package_error(meshroom: Job) -> None:
    (meshroom.paths.experiments_dir / "1" / PACKAGE_DIR).parent.mkdir(exist_ok=True)
    (meshroom.paths.experiments_dir / "1" / PACKAGE_DIR).write_text("not a folder")
    with pytest.raises(PackageError, match="cannot write the package") as raised:
        build_package(meshroom, 1, "dense-cloud")
    assert isinstance(raised.value.__cause__, OSError)
