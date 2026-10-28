import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reconstruct_anything.alicevision import OutputFormatError, read_sfm_json, sfm_from_json
from reconstruct_anything.render.cameras import (
    Camera,
    UnsupportedCameraModelError,
    cameras_from_sfm,
    load_cameras,
    look_at,
    project,
)
from reconstruct_anything.render.geometry import load_mesh, load_point_cloud, sparse_cloud

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_sfm"
SAMPLE_MESH = Path(__file__).parents[1] / "fixtures" / "sample_mesh"


def _cams(data: dict[str, Any]) -> tuple[Camera, ...]:
    return cameras_from_sfm(sfm_from_json(data))


@pytest.fixture(scope="module")
def sfm() -> dict[str, Any]:
    return json.loads((FIXTURE / "sfm.json").read_text())


def _observations(sfm: dict[str, Any]) -> tuple[list[np.ndarray], list[str], list[np.ndarray]]:
    points, views, pixels = [], [], []
    for landmark in sfm["structure"]:
        x = np.array([float(v) for v in landmark["X"]])
        for obs in landmark["observations"]:
            points.append(x)
            views.append(obs["observationId"])
            pixels.append(np.array([float(v) for v in obs["x"]]))
    return points, views, pixels


def _reprojection_errors(cameras: tuple[Camera, ...], sfm: dict[str, Any]) -> np.ndarray:
    by_name = {c.name: c for c in cameras}
    points, views, pixels = _observations(sfm)
    errors = []
    for name, camera in by_name.items():
        rows = [i for i, v in enumerate(views) if v == name]
        uv, z = project(camera, np.array([points[i] for i in rows]))
        assert (z > 0).all()
        errors.append(np.linalg.norm(uv - np.array([pixels[i] for i in rows]), axis=1))
    return np.concatenate(errors)


def test_loads_every_posed_view_with_the_spike3_convention(sfm: dict[str, Any]) -> None:
    cameras = _cams(sfm)

    assert len(cameras) == 6
    first = cameras[0]
    assert first.name == "278063275"
    assert (first.width, first.height) == (4032, 3024)
    assert first.fx == pytest.approx(3.9766970945329598 / 4.8899998664855957 * 4032)
    assert first.fy == first.fx
    assert first.cx == pytest.approx(2016 + 18.622444437929001)
    assert first.cy == pytest.approx(1512 - 31.208689120492174)
    assert first.radial_k3 == pytest.approx((0.0791, -0.2844, 0.3567), abs=1e-4)
    assert first.image_path == "<DATASET>/IMG_1024.JPG"
    # Row-major is camera-to-world, so the stored first row is the world x axis in camera terms.
    stored = [float(v) for v in sfm["poses"][0]["pose"]["transform"]["rotation"]]
    assert first.rotation_matrix[:, 0] == pytest.approx(stored[:3])


def test_camera_mapping_reprojects_fixture_landmarks_under_one_pixel(sfm: dict[str, Any]) -> None:
    errors = _reprojection_errors(_cams(sfm), sfm)

    assert len(errors) > 10_000
    assert np.median(errors) < 1.0


def test_distortion_and_rotation_direction_both_matter(sfm: dict[str, Any]) -> None:
    cameras = _cams(sfm)
    undistorted = tuple(c.model_copy(update={"radial_k3": (0.0, 0.0, 0.0)}) for c in cameras)
    assert np.median(_reprojection_errors(undistorted, sfm)) > 3.0

    flipped = copy.deepcopy(sfm)
    for pose in flipped["poses"]:
        m = np.array([float(v) for v in pose["pose"]["transform"]["rotation"]]).reshape(3, 3)
        pose["pose"]["transform"]["rotation"] = [str(v) for v in m.T.ravel()]
    wrong = _cams(flipped)
    by_name = {c.name: c for c in wrong}
    points, views, pixels = _observations(sfm)
    uv, _ = project(by_name[views[0]], points[0])
    assert not np.linalg.norm(uv[0] - pixels[0]) < 50


def test_cameras_sfm_without_structure_loads_the_same_cameras(sfm: dict[str, Any]) -> None:
    # Two files serialised separately differ in the last digits.
    from_cameras = load_cameras(FIXTURE / "cameras.sfm")
    from_sfm = _cams(sfm)
    assert [c.name for c in from_cameras] == [c.name for c in from_sfm]
    for a, b in zip(from_cameras, from_sfm, strict=True):
        assert np.array(a.rotation) == pytest.approx(np.array(b.rotation), abs=1e-9)
        assert (a.fx, a.cx, a.cy) == pytest.approx((b.fx, b.cx, b.cy), abs=1e-6)


def test_views_without_a_pose_are_skipped(sfm: dict[str, Any]) -> None:
    data = copy.deepcopy(sfm)
    data["poses"] = data["poses"][1:]

    assert [c.name for c in _cams(data)] == [v["viewId"] for v in sfm["views"][1:]]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("type", "equidistant", "camera model 'equidistant'"),
        ("distortionType", "fisheye4", "distortion 'fisheye4'"),
        ("distortionType", "brown", "distortion 'brown'"),
        ("pixelRatio", "1.1", "pixelRatio 1.1"),
    ],
)
def test_unsupported_camera_models_are_rejected_clearly(
    sfm: dict[str, Any], field: str, value: str, message: str
) -> None:
    data = copy.deepcopy(sfm)
    data["intrinsics"][0][field] = value

    with pytest.raises(UnsupportedCameraModelError, match=message) as error:
        _cams(data)
    assert "view 278063275 (intrinsic 3702516449)" in str(error.value)


def test_portrait_images_turn_the_landscape_stored_sensor(sfm: dict[str, Any]) -> None:
    # A Pixel photo stored portrait (3000x4000) with AliceVision's landscape sensor dimensions.
    data = copy.deepcopy(sfm)
    data["intrinsics"][0].update(
        width="3000",
        height="4000",
        sensorWidth="4.8999443054199219",
        sensorHeight="3.6749582290649414",
        focalLength="3.5778232075239549",
        principalPoint=["48.236", "-61.863"],
        distortionParams=["0.0921", "-0.3119", "0.2426"],
    )

    camera = _cams(data)[0]

    assert camera.fx == pytest.approx(2920.7, abs=0.1)
    assert camera.fy == camera.fx
    assert (camera.cx, camera.cy) == pytest.approx((1500 + 48.236, 2000 - 61.863))


def test_radialk1_uses_only_its_first_coefficient(sfm: dict[str, Any]) -> None:
    data = copy.deepcopy(sfm)
    data["intrinsics"][0]["distortionType"] = "radialk1"
    data["intrinsics"][0]["distortionParams"] = ["0.05"]

    assert _cams(data)[0].radial_k3 == (0.05, 0.0, 0.0)


def test_project_marks_points_behind_the_camera() -> None:
    camera = look_at(
        "c", (0, 0, 0), (0, 0, 1), (0, -1, 0), width=64, height=48, vertical_fov_deg=60
    )

    uv, z = project(camera, np.array([[0, 0, 2], [0, 0, -2]]))

    assert z == pytest.approx([2, -2])
    assert uv[0] == pytest.approx([31.5, 23.5])
    assert np.isnan(uv[1]).all()


def test_look_at_aims_at_the_target_with_up_at_the_image_top() -> None:
    camera = look_at(
        "v", (4, 0, 1), (0, 0, 1), (0, 0, 1), width=400, height=300, vertical_fov_deg=40
    )

    uv, z = project(camera, np.array([[0, 0, 1], [0, 0, 2], [0, 1, 1]]))

    assert uv[0] == pytest.approx([199.5, 149.5])
    assert z[0] == pytest.approx(4)
    assert uv[1][1] < uv[0][1]  # above the target is higher in the image
    # Looking along -x with z up, +y is to the viewer's right.
    assert uv[2][0] > uv[0][0]
    # The vertical field of view spans the image height.
    edge, _ = project(camera, np.array([[0, 0, 1 + 4 * np.tan(np.radians(20))]]))
    assert edge[0][1] == pytest.approx(-0.5)


def test_look_at_rejects_degenerate_aims() -> None:
    with pytest.raises(ValueError, match="parallel"):
        look_at("v", (0, 0, 5), (0, 0, 0), (0, 0, 1), width=8, height=8, vertical_fov_deg=40)
    with pytest.raises(ValueError, match="coincide"):
        look_at("v", (1, 1, 1), (1, 1, 1), (0, 0, 1), width=8, height=8, vertical_fov_deg=40)


def test_camera_rejects_a_reflection() -> None:
    with pytest.raises(ValueError, match="reflection"):
        Camera(
            name="m",
            width=8,
            height=8,
            rotation=((1, 0, 0), (0, 1, 0), (0, 0, -1)),
            centre=(0, 0, 0),
            fx=1,
            fy=1,
            cx=4,
            cy=4,
        )


def test_meshroom_obj_is_flipped_into_the_sfm_frame(tmp_path: Path) -> None:
    obj = tmp_path / "mesh.obj"
    obj.write_text("v 1 2 3\nv 4 5 6\nv 7 8 10\nf 1 2 3\n")

    mesh = load_mesh(obj)

    assert mesh.vertices.tolist() == [[1, -2, -3], [4, -5, -6], [7, -8, -10]]
    assert mesh.faces.tolist() == [[0, 1, 2]]
    assert load_mesh(obj, frame="sfm").vertices.tolist()[0] == [1, 2, 3]


def test_portrait_16_9_images_span_the_sensors_long_side(sfm: dict[str, Any]) -> None:
    # A 16:9 crop of a 4:3 sensor, stored portrait: swapping the sensor sides would put the
    # 2268 px width across 3.675 mm and give 2209 px, 25% low.
    data = copy.deepcopy(sfm)
    data["intrinsics"][0].update(
        width="2268", height="4032", sensorWidth="4.9", sensorHeight="3.675", focalLength="3.58"
    )

    camera = _cams(data)[0]

    assert camera.fx == pytest.approx(3.58 / 4.9 * 4032)
    # Metrics' focal estimate and the render camera share one helper.
    assert sfm_from_json(data).intrinsics[0].focal_px == camera.fx


def test_a_missing_sensor_height_is_a_format_error(sfm: dict[str, Any]) -> None:
    data = copy.deepcopy(sfm)
    del data["intrinsics"][0]["sensorHeight"]

    with pytest.raises(OutputFormatError, match="sensorHeight"):
        _cams(data)


def test_converted_clouds_lose_the_converters_camera_centres() -> None:
    sfm = read_sfm_json(FIXTURE / "sfm.json")

    cloud = load_point_cloud(FIXTURE / "sfm.ply", sfm.camera_centres())

    assert cloud.points.shape == (4125, 3)
    assert cloud.colors is not None and not (cloud.colors == (0, 255, 0)).all(axis=1).any()
    sparse = sparse_cloud(sfm)
    assert sparse.points.shape == (4125, 3) and sparse.colors is not None


def test_mesh_loading_reads_geometry_only() -> None:
    mesh = load_mesh(SAMPLE_MESH / "texturedMesh.obj")

    assert mesh.uvs is None and mesh.face_uvs is None and mesh.materials == ()
    assert len(mesh.faces) == 8000
