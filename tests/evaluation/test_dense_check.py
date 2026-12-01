import numpy as np
import pytest
from synthetic_scene import synthetic_scene

from reconstruct_anything.evaluation.object_frame import (
    CameraRays,
    FrameCheck,
    FrameGeometry,
    FrameParams,
    adjust_geometry,
    check_frame,
    dense_check,
    derive_object_frame,
)

CLOUD = "fused_dense_cloud:meshroom"


@pytest.fixture(scope="module")
def frame() -> FrameGeometry:
    scene = synthetic_scene()
    return derive_object_frame(scene.points, CameraRays.from_cameras(scene.cameras), FrameParams())


def _to_world(frame: FrameGeometry, local: np.ndarray) -> np.ndarray:
    axes = np.array(frame.axes)
    return (local + axes @ np.array(frame.centre)) @ axes


def _shell(frame: FrameGeometry, n: int = 20_000, top_extra: float = 0.0, seed: int = 0):
    """Points on the box's surfaces, with the side walls (and no top) extended up by top_extra."""
    rng = np.random.default_rng(seed)
    h = np.array(frame.half_extents)
    pts = rng.uniform(-h, h, size=(n, 3))
    face = rng.integers(0, 5, size=n)  # not the bottom
    axis = np.array([0, 0, 1, 1, 2])[face]
    sign = np.array([1, -1, 1, -1, 1])[face]
    pts[np.arange(n), axis] = sign * h[axis] * 0.999
    # Keep the points off the floor band.
    pts[:, 2] = np.maximum(pts[:, 2], -h[2] + 3 * frame.floor.band)
    if top_extra:
        wall = axis < 2
        pts[wall, 2] = rng.uniform(
            -h[2] + 3 * frame.floor.band, h[2] * (1 + top_extra * 2), wall.sum()
        )
    return pts


def _floor_sheet(frame: FrameGeometry, n: int = 5000) -> np.ndarray:
    rng = np.random.default_rng(1)
    h = np.array(frame.half_extents)
    local = rng.uniform(-3 * h, 3 * h, size=(n, 3))
    local[:, 2] = -h[2] - frame.box_floor_gap
    pts = _to_world(frame, local)
    normal = np.array(frame.floor.normal)
    pts += np.outer(frame.floor.level - pts @ normal, normal)
    return pts


def test_a_cloud_running_out_through_the_top_proposes_moving_only_the_top(frame) -> None:
    cloud = _to_world(frame, _shell(frame, top_extra=0.20))
    check = check_frame(frame, cloud, cloud=CLOUD, frame_version=1)
    assert check.grown
    assert [f.face for f in check.faces if f.fraction is not None] == ["top"]
    top = next(f for f in check.faces if f.face == "top")
    assert top.fraction == pytest.approx(0.20 + frame.params.padding, abs=0.02)
    grown = adjust_geometry(frame, check.adjustments())
    assert grown.dimensions[2] > frame.dimensions[2]
    assert np.allclose(grown.dimensions[:2], frame.dimensions[:2])


def test_a_cloud_inside_the_box_proposes_nothing(frame) -> None:
    check = check_frame(frame, _to_world(frame, _shell(frame)), cloud=CLOUD)
    assert not check.grown
    assert check.adjustments() == ()


def test_the_floor_beyond_the_bottom_face_proposes_nothing(frame) -> None:
    check = check_frame(frame, _floor_sheet(frame), cloud=CLOUD)
    assert not check.grown


def test_a_noisy_floor_around_the_object_proposes_nothing(frame) -> None:
    # Floor points far outnumber the object's, and their noise along the normal reaches past the
    # floor band: the near-floor ones must not link the object to the floor outside the box.
    h = np.array(frame.half_extents)
    rng = np.random.default_rng(5)
    n = 200_000
    floor = _to_world(frame, rng.uniform(-2 * h, 2 * h, size=(n, 3)))
    normal = np.array(frame.floor.normal)
    floor += np.outer(frame.floor.level - floor @ normal, normal)
    floor += np.outer(rng.normal(0, 0.6 * frame.floor.band, n), normal)
    cloud = np.vstack([_to_world(frame, _shell(frame, n=60_000)), floor])

    check = check_frame(frame, cloud, cloud=CLOUD)

    assert [f.face for f in check.faces if f.fraction is not None] == []


def test_clutter_that_does_not_link_to_the_object_proposes_nothing(frame) -> None:
    h = np.array(frame.half_extents)
    rng = np.random.default_rng(2)
    link = frame.params.link * frame.convergence.ring_radius
    blob = rng.uniform(-0.1, 0.1, size=(500, 3)) * h
    blob[:, 0] = 0
    blob[:, 1] += h[1] + 2 * link + 0.1 * h[1]
    blob[:, 2] = np.clip(blob[:, 2], -h[2] * 0.2, h[2] * 0.2)
    assert blob[:, 1].min() - h[1] > 2 * link
    cloud = np.vstack([_to_world(frame, _shell(frame)), _to_world(frame, blob)])
    assert not check_frame(frame, cloud, cloud=CLOUD).grown


def test_a_few_stray_points_beyond_a_face_propose_nothing(frame) -> None:
    h = np.array(frame.half_extents)
    link = frame.params.link * frame.convergence.ring_radius
    rng = np.random.default_rng(3)
    stray = np.zeros((40, 3))
    stray[:, :2] = rng.uniform(-0.2, 0.2, size=(40, 2)) * h[:2]
    stray[:, 2] = h[2] + np.linspace(0.01, 1, 40) * min(link, 0.5 * h[2])
    cloud = np.vstack([_to_world(frame, _shell(frame)), _to_world(frame, stray)])
    check = check_frame(frame, cloud, cloud=CLOUD)
    assert next(f for f in check.faces if f.face == "top").beyond >= 1
    assert not check.grown


def test_a_large_cloud_is_sampled_down(frame, monkeypatch) -> None:
    monkeypatch.setattr(dense_check, "MAX_CHECK_POINTS", 5000)
    cloud = _to_world(frame, _shell(frame, n=40_000, top_extra=0.20))
    check = check_frame(frame, cloud, cloud=CLOUD)
    assert check.points_checked <= 5000
    assert check.sampled_stride == 8
    assert [f.face for f in check.faces if f.fraction is not None] == ["top"]


def test_the_check_records_its_thresholds(frame) -> None:
    check = check_frame(frame, _to_world(frame, _shell(frame)), cloud=CLOUD, frame_version=2)
    assert (check.share_threshold, check.min_points, check.inner_band) == (0.02, 50, 0.1)
    assert (check.cloud, check.frame_version) == (CLOUD, 2)


def test_the_check_counts_the_points_near_the_box(frame) -> None:
    check = check_frame(frame, _to_world(frame, _shell(frame)), cloud=CLOUD)
    assert check.region_points == check.points_checked == 20_000
    assert check.sampled_stride == 1
    assert not check.degenerate


def test_a_cloud_far_from_the_box_is_degenerate(frame) -> None:
    far = _shell(frame) + 10 * np.array(frame.half_extents)
    check = check_frame(frame, _to_world(frame, far), cloud=CLOUD)
    assert check.region_points == 0
    assert check.degenerate
    assert not check.grown


def test_a_cloud_running_past_the_region_edge_is_capped(frame) -> None:
    check = check_frame(frame, _to_world(frame, _shell(frame, top_extra=2.0)), cloud=CLOUD)
    (top,) = [f for f in check.faces if f.flagged]
    assert top.face == "top" and top.capped
    reach = check_frame(frame, _to_world(frame, _shell(frame, top_extra=0.20)), cloud=CLOUD)
    assert not any(f.capped for f in reach.faces)


def test_a_check_recorded_before_the_counts_and_caps_loads(frame) -> None:
    data = check_frame(frame, _to_world(frame, _shell(frame)), cloud=CLOUD).model_dump()
    del data["region_points"], data["sampled_stride"]
    for face in data["faces"]:
        del face["capped"]
    old = FrameCheck.model_validate(data)
    assert (old.region_points, old.sampled_stride) == (None, 1)
    assert not old.degenerate and not any(f.capped for f in old.faces)
