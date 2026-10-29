import json
from pathlib import Path

import numpy as np
import pytest
from openmvs_fixtures import undistorted_images, with_observations
from PIL import Image
from synthetic_scene import synthetic_scene
from synthetic_solve import Solve

from reconstruct_anything.engine.openmvs.export import (
    ExportError,
    export_workspace,
    linear_to_srgb8,
    quaternion_to_rotation,
    rotation_to_quaternion,
)
from reconstruct_anything.render.cameras import load_cameras, project


def read_model(sparse: Path):
    cameras = {}
    for line in (sparse / "cameras.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        cid, model, w, h, *params = line.split()
        assert model == "PINHOLE"
        cameras[int(cid)] = (int(w), int(h), *map(float, params))
    images = {}
    lines = [
        ln for ln in (sparse / "images.txt").read_text().splitlines() if not ln.startswith("#")
    ]
    for head, points in zip(lines[0::2], lines[1::2], strict=True):
        iid, qw, qx, qy, qz, tx, ty, tz, cid, name = head.split()
        values = points.split()
        images[int(iid)] = {
            "q": tuple(map(float, (qw, qx, qy, qz))),
            "t": np.array([float(tx), float(ty), float(tz)]),
            "camera": int(cid),
            "name": name,
            "points2d": [
                (float(values[k]), float(values[k + 1]), int(values[k + 2]))
                for k in range(0, len(values), 3)
            ],
        }
    points = {}
    for line in (sparse / "points3D.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        pid, x, y, z, r, g, b, _err, *track = line.split()
        pairs = [(int(track[k]), int(track[k + 1])) for k in range(0, len(track), 2)]
        points[int(pid)] = (
            np.array([float(x), float(y), float(z)]),
            (int(r), int(g), int(b)),
            pairs,
        )
    return cameras, images, points


def colmap_project(camera, image, x: np.ndarray) -> tuple[float, float]:
    _w, _h, fx, fy, cx, cy = camera
    cam = quaternion_to_rotation(image["q"]) @ x + image["t"]
    return fx * cam[0] / cam[2] + cx, fy * cam[1] / cam[2] + cy


@pytest.fixture(params=["landscape", "portrait"])
def solve(request, tmp_path: Path) -> Solve:
    solve = Solve(synthetic_scene(cameras=6), tmp_path, request.param)
    with_observations(solve, load_cameras(solve.sfm_json))
    undistorted_images(tmp_path / "pds", load_cameras(solve.sfm_json))
    return solve


def test_points_reproject_to_the_same_pixels(solve: Solve, tmp_path: Path) -> None:
    summary = export_workspace(solve.sfm_json, tmp_path / "pds", tmp_path / "ws")
    cameras, images, points = read_model(tmp_path / "ws" / "sparse")
    solved = {c.name: c for c in load_cameras(solve.sfm_json)}
    assert summary.images == len(solved) == len(images)
    if solve.cameras[0].width < solve.cameras[0].height:
        # Portrait, with the principal point off the image centre.
        _w, _h, _fx, _fy, cx, cy = next(iter(cameras.values()))
        assert (cx, cy) != pytest.approx((_w / 2, _h / 2))
    checked = 0
    for x, _colour, track in points.values():
        for image_id, _k in track:
            image = images[image_id]
            camera = solved[image["name"].removesuffix(".jpg")]
            expected = project(camera, x[None])[0][0]
            got = colmap_project(cameras[image["camera"]], image, x)
            assert got == pytest.approx(tuple(expected), abs=1e-6)
            checked += 1
    assert checked > 1000


def test_poses_survive(solve: Solve, tmp_path: Path) -> None:
    export_workspace(solve.sfm_json, tmp_path / "pds", tmp_path / "ws")
    _cameras, images, _points = read_model(tmp_path / "ws" / "sparse")
    solved = {c.name: c for c in load_cameras(solve.sfm_json)}
    for image in images.values():
        camera = solved[image["name"].removesuffix(".jpg")]
        r = quaternion_to_rotation(image["q"])
        assert r == pytest.approx(camera.rotation_matrix, abs=1e-9)
        assert -r.T @ image["t"] == pytest.approx(camera.centre_vector, abs=1e-9)


def test_tracks_survive(solve: Solve, tmp_path: Path) -> None:
    export_workspace(solve.sfm_json, tmp_path / "pds", tmp_path / "ws")
    _cameras, images, points = read_model(tmp_path / "ws" / "sparse")
    data = json.loads(solve.sfm_json.read_text())
    expected = {
        tuple(round(float(v), 9) for v in s["X"]): {o["observationId"] for o in s["observations"]}
        for s in data["structure"]
        if len(s["observations"]) >= 2
    }
    names = {i: image["name"].removesuffix(".jpg") for i, image in images.items()}
    assert len(points) == len(expected)
    for pid, (x, colour, track) in points.items():
        assert colour == (10, 20, 30)
        assert {names[i] for i, _ in track} == expected[tuple(round(v, 9) for v in x)]
        for image_id, k in track:
            # Each track entry names the 2D point that refers back to it.
            assert images[image_id]["points2d"][k][2] == pid


def test_images_are_the_undistorted_ones_in_srgb(solve: Solve, tmp_path: Path) -> None:
    export_workspace(solve.sfm_json, tmp_path / "pds", tmp_path / "ws")
    camera = load_cameras(solve.sfm_json)[0]
    with Image.open(tmp_path / "ws" / "images" / f"{camera.name}.jpg") as image:
        assert image.size == (camera.width, camera.height)
        pixel = np.asarray(image)[10, 10].astype(int)
    expected = linear_to_srgb8(np.array([0.5, 0.2, 0.0])).astype(int)
    assert np.abs(pixel - expected).max() <= 2
    assert tuple(expected) == (188, 124, 0)


def test_views_without_an_undistorted_image_are_left_out(solve: Solve, tmp_path: Path) -> None:
    first = load_cameras(solve.sfm_json)[0].name
    (tmp_path / "pds" / f"{first}.exr").unlink()
    summary = export_workspace(solve.sfm_json, tmp_path / "pds", tmp_path / "ws")
    assert [v for v, _ in summary.skipped] == [first]
    _cameras, images, _points = read_model(tmp_path / "ws" / "sparse")
    assert f"{first}.jpg" not in {i["name"] for i in images.values()}


def test_too_few_views_is_an_error(solve: Solve, tmp_path: Path) -> None:
    for exr in sorted((tmp_path / "pds").iterdir())[1:]:
        exr.unlink()
    with pytest.raises(ExportError, match="at least two"):
        export_workspace(solve.sfm_json, tmp_path / "pds", tmp_path / "ws")


@pytest.mark.parametrize("seed", range(20))
def test_quaternions_round_trip(seed: int) -> None:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    r = q * np.sign(np.linalg.det(q))
    w, *_ = quaternion = rotation_to_quaternion(r)
    assert w >= 0
    assert quaternion_to_rotation(quaternion) == pytest.approx(r, abs=1e-12)
