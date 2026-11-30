import hashlib
import json
from pathlib import Path

import numpy as np
import OpenEXR
import pytest
from synthetic_scene import synthetic_scene
from synthetic_solve import Solve

from reconstruct_anything.alicevision import read_ply_points, read_sfm_json
from reconstruct_anything.evaluation.dense_cloud import (
    DEPTH_SUFFIX,
    DepthCamera,
    FusedOutput,
    FusionError,
    _within_sim,
    back_project,
    fuse_depth_maps,
    fuse_run,
    fused_artefact,
    fused_cloud_path,
    view_colours,
    voxel_merge,
)
from reconstruct_anything.experiments.supervisor import (
    PLAN_FILE,
    PlannedNode,
    RunPlan,
    write_model,
)

DOWNSCALE = 2


def write_exr(path: Path, channels: dict[str, np.ndarray]) -> None:
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {k: v.astype(np.float32) for k, v in channels.items()}) as f:
        f.write(str(path))


class Plane:
    """A plane `n . x = d` in front of the synthetic cameras."""

    def __init__(self, scene) -> None:
        self.n = scene.up
        self.d = float(scene.up @ scene.body_centre)

    def ray_depths(self, camera: DepthCamera, width: int, height: int) -> np.ndarray:
        """Distance along each pixel's ray to the plane, as DepthMapFilter stores depth."""
        cols, rows = np.meshgrid(np.arange(width), np.arange(height))
        rays = np.stack(
            [
                (cols + 0.5 - camera.cx) / camera.f,
                (rows + 0.5 - camera.cy) / camera.f,
                np.ones(cols.shape),
            ],
            axis=2,
        )
        rays /= np.linalg.norm(rays, axis=2, keepdims=True)
        world = rays @ camera.rotation_c2w.T
        t = (self.d - self.n @ camera.centre) / (world @ self.n)
        return np.where(t > 0, t, 0.0)


@pytest.fixture(params=["landscape", "portrait"])
def solve(request, tmp_path: Path) -> Solve:
    return Solve(synthetic_scene(cameras=6), tmp_path, request.param)


def depth_maps(solve: Solve, folder: Path, images: Path | None = None) -> Plane:
    sfm = read_sfm_json(solve.sfm_json)
    plane = Plane(solve.scene)
    folder.mkdir(parents=True, exist_ok=True)
    for view in sfm.registered:
        intrinsic = sfm.intrinsic(view.intrinsic_id)
        w, h = intrinsic.width // DOWNSCALE, intrinsic.height // DOWNSCALE
        camera = DepthCamera.scaled(intrinsic, sfm.poses[view.pose_id], w)
        write_exr(folder / f"{view.view_id}{DEPTH_SUFFIX}", {"Y": plane.ray_depths(camera, w, h)})
        if images is not None:
            images.mkdir(parents=True, exist_ok=True)
            full = (intrinsic.height, intrinsic.width)
            write_exr(
                images / f"{view.view_id}.exr",
                {"R": np.full(full, 0.5), "G": np.full(full, 0.2), "B": np.zeros(full)},
            )
    return plane


def test_depth_is_the_distance_along_the_pixel_ray(solve: Solve, tmp_path: Path) -> None:
    """Self-consistency only: the synthetic maps are written with the convention being read.
    That AliceVision's DepthMapFilter stores ray distance was checked on the redux run, where it
    put a view's points a median 5 mm from the sparse points against 58 mm read as camera z."""
    plane = depth_maps(solve, tmp_path / "depth")
    sfm = read_sfm_json(solve.sfm_json)
    view = sfm.registered[0]
    intrinsic = sfm.intrinsic(view.intrinsic_id)
    width = intrinsic.width // DOWNSCALE
    camera = DepthCamera.scaled(intrinsic, sfm.poses[view.pose_id], width)
    depth = plane.ray_depths(camera, width, intrinsic.height // DOWNSCALE)

    points, _pixels = back_project(depth, camera)
    as_z = DepthCamera(camera.rotation_c2w, camera.centre, camera.f, camera.cx, camera.cy)

    assert len(points) > 1000
    assert np.abs(points @ plane.n - plane.d).max() < 1e-9
    # Read as camera-z depth instead, the same map misses the plane away from the centre.
    rows, cols = np.nonzero(depth > 0)
    rays = np.stack(
        [(cols + 0.5 - as_z.cx) / as_z.f, (rows + 0.5 - as_z.cy) / as_z.f, np.ones(len(rows))],
        axis=1,
    )
    z_points = camera.centre + (rays * depth[rows, cols, None]) @ camera.rotation_c2w.T
    assert np.abs(z_points @ plane.n - plane.d).max() > 100 * 1e-6


def test_fused_points_lie_on_the_plane_with_their_colour(solve: Solve, tmp_path: Path) -> None:
    plane = depth_maps(solve, tmp_path / "depth", tmp_path / "pds")
    sfm = read_sfm_json(solve.sfm_json)

    fused = fuse_depth_maps(sfm, tmp_path / "depth", tmp_path / "pds")

    assert fused.views == len(sfm.registered)
    assert 0 < len(fused.points) < fused.samples
    # float32 samples, averaged within a voxel of a plane: off it by rounding only.
    assert np.abs(fused.points @ plane.n - plane.d).max() < 1e-5 * solve.scene.scale
    assert np.unique(fused.colors, axis=0).tolist() == [[188, 124, 0]]


def test_view_colours_sample_the_image_or_fall_back_to_grey(tmp_path: Path) -> None:
    full = (8, 12)
    red = np.zeros(full)
    red[4:, 6:] = 1.0
    write_exr(tmp_path / "7.exr", {"R": red, "G": np.zeros(full), "B": np.zeros(full)})
    pixels = np.array([[0, 0], [3, 5]])

    colours = view_colours(tmp_path, "7", pixels, (4, 6))
    missing = view_colours(tmp_path, "8", pixels, (4, 6))

    assert colours.tolist() == [[0, 0, 0], [255, 0, 0]]
    assert missing.tolist() == [[128, 128, 128]] * 2


def test_a_voxel_needs_samples_from_enough_views() -> None:
    points = np.array([[0.1, 0.1, 0.1], [0.12, 0.1, 0.1], [0.11, 0.1, 0.1], [5.1, 5.1, 5.1]])
    colors = np.array([[0, 0, 0], [10, 10, 10], [20, 20, 20], [99, 99, 99]], dtype=np.uint8)

    one_view = voxel_merge(points, colors, np.array([0, 0, 0, 1]), voxel=1.0, min_views=2)
    two_views = voxel_merge(points, colors, np.array([0, 1, 0, 1]), voxel=1.0, min_views=2)

    assert len(one_view[0]) == 0
    assert two_views[0] == pytest.approx(np.array([[0.11, 0.1, 0.1]]))
    assert two_views[1].tolist() == [[10, 10, 10]]


def test_no_depth_maps_is_an_error(solve: Solve, tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FusionError, match="no depth maps"):
        fuse_depth_maps(read_sfm_json(solve.sfm_json), tmp_path / "empty", tmp_path / "empty")


def sim_maps(solve: Solve, folder: Path, high: float = 0.5) -> int:
    """DepthMap_1 similarity maps on the depth maps' grid: 0 in each map's left half and `high`
    in its right half. Returns how many valid depth pixels lie in the left halves."""
    sfm = read_sfm_json(solve.sfm_json)
    plane = Plane(solve.scene)
    folder.mkdir(parents=True, exist_ok=True)
    left = 0
    for view in sfm.registered:
        intrinsic = sfm.intrinsic(view.intrinsic_id)
        w, h = intrinsic.width // DOWNSCALE, intrinsic.height // DOWNSCALE
        sim = np.zeros((h, w))
        sim[:, w // 2 :] = high
        write_exr(folder / f"{view.view_id}_simMap.exr", {"Y": sim})
        depth = plane.ray_depths(DepthCamera.scaled(intrinsic, sfm.poses[view.pose_id], w), w, h)
        left += int((depth[:, : w // 2] > 0).sum())
    return left


def fused_run(
    solve: Solve, tmp_path: Path, depth_state: str = "SUCCESS", *, sims: bool = False
) -> tuple[Path, dict]:
    """A run dir whose plan names finished DepthMapFilter, PrepareDenseScene and convert folders
    (and DepthMap's similarity maps with `sims`)."""
    cache = tmp_path / "cache"
    folders = {
        "DepthMapFilter_1": cache / "DepthMapFilter" / "a",
        "PrepareDenseScene_1": cache / "PrepareDenseScene" / "b",
        "ConvertSfMFormat_1": cache / "ConvertSfMFormat" / "c",
    }
    if sims:
        folders["DepthMap_1"] = cache / "DepthMap" / "d"
        sim_maps(solve, folders["DepthMap_1"])
    depth_maps(solve, folders["DepthMapFilter_1"], folders["PrepareDenseScene_1"])
    folders["ConvertSfMFormat_1"].mkdir(parents=True)
    (folders["ConvertSfMFormat_1"] / "sfm.json").write_bytes(solve.sfm_json.read_bytes())
    for name, folder in folders.items():
        state = depth_state if name == "DepthMapFilter_1" else "SUCCESS"
        (folder / "status").write_text(json.dumps({"status": state}))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    write_model(
        run_dir / PLAN_FILE,
        RunPlan(
            experiment=1,
            stage="S3",
            command=("x",),
            cache_dir=str(cache),
            nodes=tuple(
                PlannedNode(name=n, node_type=n.split("_")[0], folder=str(f))
                for n, f in folders.items()
            ),
            to_execute=(),
            cached_starts=(),
            hot_root=str(tmp_path),
            floor_bytes=0,
            poll_seconds=1.0,
        ),
    )
    return run_dir, folders


def test_a_run_is_fused_once(solve: Solve, tmp_path: Path) -> None:
    run_dir, _ = fused_run(solve, tmp_path)

    first = fuse_run(run_dir)
    second = fuse_run(run_dir)

    assert not first.reused and second.reused
    assert second.path == first.path and second.voxel == first.voxel
    assert len(read_ply_points(first.path).points) == first.points
    meta = json.loads(first.path.with_suffix(".json").read_text())
    assert meta["min_views"] == 3
    assert meta["view_ids"] == [v.view_id for v in read_sfm_json(solve.sfm_json).registered]
    assert fuse_run(run_dir, min_views=4).path != first.path


@pytest.mark.parametrize("state", ["RUNNING", "ERROR", "STOPPED"])
def test_unfinished_depth_maps_are_never_fused(solve: Solve, tmp_path: Path, state: str) -> None:
    run_dir, _ = fused_run(solve, tmp_path, depth_state=state)
    with pytest.raises(FusionError, match=f"DepthMapFilter_1 is {state}"):
        fuse_run(run_dir)
    assert not (run_dir / "evaluation").exists()


def test_a_cloud_of_other_views_is_not_reused(solve: Solve, tmp_path: Path) -> None:
    run_dir, folders = fused_run(solve, tmp_path)
    first = fuse_run(run_dir)
    view = read_sfm_json(solve.sfm_json).registered[0].view_id
    (folders["DepthMapFilter_1"] / f"{view}{DEPTH_SUFFIX}").unlink()

    again = fuse_run(run_dir)

    assert not again.reused and again.path == first.path
    meta = json.loads(again.path.with_suffix(".json").read_text())
    assert view not in meta["view_ids"]


def test_max_sim_drops_samples_and_changes_identity(solve: Solve, tmp_path: Path) -> None:
    run_dir, folders = fused_run(solve, tmp_path, sims=True)
    left = sim_maps(solve, tmp_path / "unused")

    plain = fuse_run(run_dir)
    strict = fuse_run(run_dir, max_sim=0.2)
    loose = fuse_run(run_dir, max_sim=0.6)

    assert len({plain.path, strict.path, loose.path}) == 3
    plain_meta = json.loads(plain.path.with_suffix(".json").read_text())
    strict_meta = json.loads(strict.path.with_suffix(".json").read_text())
    loose_meta = json.loads(loose.path.with_suffix(".json").read_text())
    assert strict_meta["samples"] == left < plain_meta["samples"]
    assert loose_meta["samples"] == plain_meta["samples"]
    assert strict_meta["max_sim"] == 0.2 and "max_sim" not in plain_meta
    assert strict.points < plain.points
    assert fuse_run(run_dir, max_sim=0.2).reused


def test_no_max_sim_keeps_the_old_identity(solve: Solve, tmp_path: Path) -> None:
    run_dir, folders = fused_run(solve, tmp_path, sims=True)
    identity = {
        "scheme": 1,
        "folders": {
            n: str(folders[n])
            for n in ("DepthMapFilter_1", "PrepareDenseScene_1", "ConvertSfMFormat_1")
        },
        "voxel": None,
        "min_views": 3,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    old = run_dir / "evaluation" / f"fused_dense_cloud-{digest}.ply"

    assert fused_cloud_path(run_dir, folders, None, 3) == old
    assert fused_cloud_path(run_dir, folders, None, 3, max_sim=None) == old
    assert fuse_run(run_dir).path == old


def test_max_sim_without_the_similarity_maps_is_an_error(solve: Solve, tmp_path: Path) -> None:
    run_dir, _ = fused_run(solve, tmp_path)
    with pytest.raises(FusionError, match="DepthMap_1"):
        fuse_run(run_dir, max_sim=0.2)

    sfm = read_sfm_json(solve.sfm_json)
    depth_maps(solve, tmp_path / "depth")
    (tmp_path / "sims").mkdir()
    with pytest.raises(FusionError, match="_simMap.exr"):
        fuse_depth_maps(
            sfm, tmp_path / "depth", tmp_path / "depth", max_sim=0.2, sim_folder=tmp_path / "sims"
        )


def test_max_sim_compares_in_double_precision(tmp_path: Path) -> None:
    # float32(0.1) is just above 0.1: compared in float32 the two would tie and the pixel stay.
    depth = np.full((2, 3), 2.0, dtype=np.float32)
    sim = np.full((2, 3), 0.1, dtype=np.float32)
    sim[0, 0] = 0.05
    path = tmp_path / "1_simMap.exr"
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {"Y": sim}) as f:
        f.write(str(path))

    kept = _within_sim(depth, path, 0.1)

    assert np.count_nonzero(kept) == 1 and kept[0, 0] == 2.0
    assert np.count_nonzero(_within_sim(depth, path, float(np.float32(0.1)))) == 6


def test_the_fused_cloud_is_an_evidence_artefact(tmp_path: Path) -> None:
    from lineage import make_job

    job = make_job(tmp_path)
    path = job.paths.experiments_dir / "2" / "evaluation" / "fused_dense_cloud-x.ply"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"ply")
    artefact = fused_artefact(job, FusedOutput(path, 1, 0.01, 2, reused=False))
    assert artefact.key == "fused_dense_cloud:meshroom"
    assert artefact.path == "experiments/2/evaluation/fused_dense_cloud-x.ply"
