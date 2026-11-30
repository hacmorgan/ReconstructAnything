import json
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest
from pruning_job import make_job, run
from scipy.spatial import cKDTree
from test_package import _job_files, _knob, load_arrays
from tuning_job import folders_of, propose_stage, sfm_json, write_exr

from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.evaluation.dense_cloud import (
    DEFAULT_MIN_VIEWS,
    fused_cloud_path,
    write_ply,
)
from reconstruct_anything.job import Job
from reconstruct_anything.tuning.package import PackageError, build_package, package_paths
from reconstruct_anything.tuning.package import manifest_path as package_manifest_path
from reconstruct_anything.tuning.scores import cloud_distance, edge_ratio

LARGE_TRIANGLES_STOCK = 4.0
SIMPLIFIED_NOTE = "the mesh shown is simplified; face counts come from the full mesh"


def _grid(n: int, stretch: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """An n by n grid of unit squares in the z = 2 plane, two triangles each.

    With `stretch`, a corner vertex that only one face uses is pulled far out, so that face
    has a much longer edge.
    """
    xs, ys = np.meshgrid(np.arange(n + 1, dtype=np.float64), np.arange(n + 1, dtype=np.float64))
    vertices = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, 2.0)])
    faces = []
    for row in range(n):
        for col in range(n):
            a = row * (n + 1) + col
            b, c, d = a + 1, a + n + 1, a + n + 2
            faces.extend(([a, b, d], [a, d, c]))
    if stretch:
        vertices[n] += (0.0, 0.0, 40.0)
    return vertices, np.array(faces, dtype=np.int64)


def _write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray) -> None:
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")


def _plant_fused_cloud(job: Job, experiment: int, points: np.ndarray) -> None:
    """The tool's fused cloud of the run, as `fuse_run` would have left it, so it is reused."""
    run_dir = job.paths.experiments_dir / str(experiment)
    folders = folders_of(job, experiment)
    path = fused_cloud_path(run_dir, folders, None, DEFAULT_MIN_VIEWS)
    write_ply(path, points, np.full((len(points), 3), 90, dtype=np.uint8))
    meta = {
        "points": len(points),
        "voxel": 0.01,
        "view_ids": ["101", "102"],
        "min_views": DEFAULT_MIN_VIEWS,
    }
    path.with_suffix(".json").write_text(json.dumps(meta))


FUSED = np.array([[0.0, 0.0, 2.5], [3.0, 3.0, 2.0], [5.0, 0.0, 1.0]], dtype=np.float32)
DENSE = np.array([[1.0, 1.0, 2.0], [0.0, 4.0, 3.0]], dtype=np.float32)


def _meshroom(tmp_path: Path, vertices: np.ndarray, faces: np.ndarray) -> Job:
    """A Job whose experiment 1 is a finished Meshroom S2 run whose Meshing mesh is given in
    the SfM frame and written, as Meshroom writes it, in (x, -y, -z)."""
    job = make_job(tmp_path)
    experiment = propose_stage(
        job,
        Stage.S2,
        "meshroom",
        {"MeshFiltering.filterLargeTrianglesFactor": LARGE_TRIANGLES_STOCK},
    )
    run(job, experiment)
    folders = folders_of(job, experiment)
    (folders["ConvertSfMFormat_1"] / "sfm.json").write_text(json.dumps(sfm_json()))
    for view in ("101", "102"):
        depth = np.full((10, 12), 2.0)
        write_exr(folders["DepthMapFilter_1"] / f"{view}_depthMap.exr", {"Y": depth})
    _write_obj(folders["Meshing_1"] / "mesh.obj", vertices * (1.0, -1.0, -1.0), faces)
    _plant_fused_cloud(job, experiment, FUSED)
    return job


def _openmvs(tmp_path: Path, vertices: np.ndarray, faces: np.ndarray) -> Job:
    """A Job whose experiment 2 is a finished OpenMVS S3 run with the refined mesh given
    (in the SfM frame, as OpenMVS writes it) and a two-point dense cloud."""
    job = make_job(tmp_path)
    preview = propose_stage(job, Stage.S2, "meshroom", {})
    run(job, preview)
    experiment = propose_stage(job, Stage.S3, "openmvs", {}, parent=preview)
    run(job, experiment)
    folders = folders_of(job, experiment)
    _write_obj(folders["RefineMesh_1"] / "refined.obj", vertices, faces)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(DENSE)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    body = b"".join(struct.pack("<fff", *p) for p in DENSE)
    (folders["DensifyPointCloud_1"] / "scene_dense.ply").write_bytes(header.encode() + body)
    return job


# --- Meshroom -------------------------------------------------------------------------------


def test_meshroom_mesh_package_is_in_sfm_frame(tmp_path: Path) -> None:
    vertices, faces = _grid(3)
    job = _meshroom(tmp_path, vertices, faces)

    manifest = build_package(job, 1, "mesh")
    arrays = load_arrays(job, manifest)

    assert (manifest.engine, manifest.stopping_point, manifest.kind) == (
        "meshroom",
        "mesh",
        "mesh",
    )
    assert manifest.items_full == manifest.items_shown == len(faces)
    assert not manifest.thinned and manifest.notes == ()
    assert arrays["position"].dtype == np.float32
    assert arrays["position"] == pytest.approx(vertices)
    assert arrays["index"].dtype == np.uint32
    assert arrays["index"].tolist() == faces.tolist()
    assert arrays["color"].tolist() == [[128, 128, 128]] * len(vertices)
    assert [a.name for a in manifest.arrays] == [
        "position",
        "color",
        "index",
        "edge_ratio",
        "cloud_distance",
    ]


def test_meshroom_mesh_package_scores_large_triangles(tmp_path: Path) -> None:
    vertices, faces = _grid(3, stretch=True)
    job = _meshroom(tmp_path, vertices, faces)

    manifest = build_package(job, 1, "mesh")
    arrays = load_arrays(job, manifest)

    ratios = edge_ratio(vertices, faces)
    assert arrays["edge_ratio"].dtype == np.float32
    assert arrays["edge_ratio"] == pytest.approx(ratios, rel=1e-6)
    stretched = int(np.argmax(ratios))
    assert np.argmax(arrays["edge_ratio"]) == stretched
    assert set(np.flatnonzero(ratios >= LARGE_TRIANGLES_STOCK)) == {stretched}
    large = _knob(manifest, "large-triangles")
    assert (large.stock, large.minimum, large.maximum) == (LARGE_TRIANGLES_STOCK, 0, 100)
    histogram = dict(large.histogram)
    assert histogram[LARGE_TRIANGLES_STOCK] == 1
    assert histogram[0.0] == 0  # factor 0 is off
    assert 150 <= len(large.histogram) <= 250
    assert large.histogram[-1][0] == pytest.approx(np.percentile(ratios, 99.9))
    for threshold, removed in large.histogram:
        if threshold > 0:
            assert removed == int((ratios.astype(np.float64) >= threshold).sum())


def test_build_refuses_pruned_meshing(tmp_path: Path) -> None:
    vertices, faces = _grid(2)
    job = _meshroom(tmp_path, vertices, faces)
    shutil.rmtree(folders_of(job, 1)["Meshing_1"])
    with pytest.raises(PackageError, match="Meshing_1.*rerun"):
        build_package(job, 1, "mesh")


def test_build_refuses_a_meshing_folder_without_its_mesh(tmp_path: Path) -> None:
    vertices, faces = _grid(2)
    job = _meshroom(tmp_path, vertices, faces)
    (folders_of(job, 1)["Meshing_1"] / "mesh.obj").unlink()
    with pytest.raises(PackageError, match="mesh.obj.*rerun"):
        build_package(job, 1, "mesh")


def test_build_refuses_an_empty_reference_cloud(tmp_path: Path) -> None:
    vertices, faces = _grid(2)
    job = _meshroom(tmp_path, vertices, faces)
    _plant_fused_cloud(job, 1, np.zeros((0, 3), dtype=np.float32))
    with pytest.raises(PackageError, match="fused cloud.*no points"):
        build_package(job, 1, "mesh")


def test_mesh_build_leaves_job_unchanged_except_package_and_lock(tmp_path: Path) -> None:
    vertices, faces = _grid(3)
    job = _meshroom(tmp_path, vertices, faces)
    before = _job_files(job)

    manifest = build_package(job, 1, "mesh")

    after = _job_files(job)
    package = set(package_paths(package_manifest_path(job, manifest)))
    assert set(after) - set(before) == package | {job.paths.tuning_lock_file}
    assert {p: after[p] for p in before} == before


# --- OpenMVS --------------------------------------------------------------------------------


def test_openmvs_mesh_package_has_no_edge_ratio(tmp_path: Path) -> None:
    vertices, faces = _grid(3)
    job = _openmvs(tmp_path, vertices, faces)

    manifest = build_package(job, 2, "mesh")
    arrays = load_arrays(job, manifest)

    assert manifest.engine == "openmvs" and manifest.kind == "mesh"
    assert "edge_ratio" not in arrays
    assert [k.knob for k in manifest.knobs] == ["cloud-distance"]
    assert arrays["position"] == pytest.approx(vertices)
    assert arrays["index"].tolist() == faces.tolist()


def test_openmvs_build_refuses_a_missing_refined_mesh(tmp_path: Path) -> None:
    vertices, faces = _grid(2)
    job = _openmvs(tmp_path, vertices, faces)
    (folders_of(job, 2)["RefineMesh_1"] / "refined.obj").unlink()
    with pytest.raises(PackageError, match="refined.obj.*rerun"):
        build_package(job, 2, "mesh")


# --- both -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "experiment", "reference"),
    [(_meshroom, 1, FUSED), (_openmvs, 2, DENSE)],
    ids=["meshroom-fused-cloud", "openmvs-scene-dense"],
)
def test_cloud_distance_uses_the_engine_reference_cloud(
    tmp_path: Path, make, experiment: int, reference: np.ndarray
) -> None:
    vertices, faces = _grid(4)
    job = make(tmp_path, vertices, faces)

    manifest = build_package(job, experiment, "mesh")
    arrays = load_arrays(job, manifest)

    expected = cloud_distance(vertices, faces, reference.astype(np.float64))
    assert arrays["cloud_distance"].dtype == np.float32
    assert arrays["cloud_distance"] == pytest.approx(expected, rel=1e-5)
    distance = _knob(manifest, "cloud-distance")
    assert distance.stock is None
    assert distance.minimum == 0
    assert distance.maximum == pytest.approx(np.percentile(expected, 99.9))
    assert 150 <= len(distance.histogram) <= 250
    for threshold, removed in distance.histogram:
        assert removed == int((expected > threshold).sum())


def test_mesh_above_budget_is_simplified_and_marked(tmp_path: Path) -> None:
    vertices, faces = _grid(50)  # 5,000 faces
    job = _openmvs(tmp_path, vertices, faces)

    manifest = build_package(job, 2, "mesh", max_faces=1_000)
    arrays = load_arrays(job, manifest)

    assert manifest.items_full == 5_000
    assert manifest.items_shown == len(arrays["index"]) <= 1_000
    assert manifest.thinned and SIMPLIFIED_NOTE in manifest.notes
    assert len(arrays["cloud_distance"]) == len(arrays["index"])
    assert int(arrays["index"].max()) < len(arrays["position"]) == len(arrays["color"])
    full = cloud_distance(vertices, faces, DENSE.astype(np.float64))
    distance = _knob(manifest, "cloud-distance")
    assert distance.histogram[0] == (0.0, int((full > 0).sum()))
    # Each kept face carries the mean score of the 4 full faces whose centroids are nearest.
    kept = arrays["position"].astype(np.float64)[arrays["index"]].mean(axis=1)
    _, nearest = cKDTree(vertices[faces].mean(axis=1)).query(kept, k=4)
    expected = full.astype(np.float32)[nearest].mean(axis=1)
    assert arrays["cloud_distance"] == pytest.approx(expected, rel=1e-5, abs=1e-6)
