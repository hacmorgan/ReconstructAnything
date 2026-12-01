import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError
from splat import SplatRenderer
from synthetic_scene import SyntheticScene, synthetic_scene

from reconstruct_anything.alicevision import PointCloud, read_sfm_json
from reconstruct_anything.engine.pipeline_config import ObjectFrameBounds
from reconstruct_anything.evaluation.metrics import default_region_version, in_region
from reconstruct_anything.evaluation.object_frame import (
    OBJECT_FRAMES,
    CameraRays,
    FaceAdjustment,
    FaceCheck,
    FrameCheck,
    FrameGeometry,
    FrameParams,
    IncludeNeighbour,
    ObjectFrameError,
    ReachFloor,
    SfmIdentity,
    accept_object_frame,
    accepted_frame_for,
    accepted_object_frame,
    adjust_geometry,
    adjust_object_frame,
    and_list,
    converge,
    derive,
    derive_object_frame,
    euler_yxz_degrees,
    frame_version_from_name,
    meshing_bounds,
    object_frame_sheet,
    point_roles,
    propose_grown_frame,
    propose_object_frame,
    record_object_frame,
    rotation_from_euler_yxz,
    voxel_components,
)
from reconstruct_anything.evaluation.object_frame.sheet import FIRST_NEIGHBOUR, FLOOR, OBJECT
from reconstruct_anything.evaluation.views import ViewFrame
from reconstruct_anything.job import BudgetLimits, Job
from reconstruct_anything.render.cameras import load_cameras, look_at

SAMPLE_SFM = Path(__file__).parents[1] / "fixtures" / "sample_sfm"
SFM = SfmIdentity(node="StructureFromMotion/" + "a" * 40, sha256="1" * 64)
OTHER_SFM = SfmIdentity(node="StructureFromMotion/" + "b" * 40, sha256="2" * 64)


def _derive(scene: SyntheticScene, **params: object) -> FrameGeometry:
    return derive_object_frame(
        scene.points, CameraRays.from_cameras(scene.cameras), FrameParams(**params)
    )


def _kinds(frame: FrameGeometry) -> list[str]:
    return [n.kind for n in frame.notes()]


@pytest.fixture(scope="module")
def with_legs() -> tuple[SyntheticScene, FrameGeometry]:
    scene = synthetic_scene()
    return scene, _derive(scene)


@pytest.fixture(scope="module")
def without_legs() -> tuple[SyntheticScene, FrameGeometry]:
    scene = synthetic_scene(legs=False)
    return scene, _derive(scene)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    data = tmp_path / "capture"
    data.mkdir()
    return Job.create(
        tmp_path / "jobs", prompt="p", data_path=data, limits=BudgetLimits(image_budget=5)
    )


# --- centre ---------------------------------------------------------------------------------


def test_the_centre_is_where_the_optical_axes_converge() -> None:
    scene = synthetic_scene()
    target = scene.at(np.zeros(1), np.zeros(1), np.array([scene.body_top]))[0]

    convergence = converge(CameraRays.from_cameras(scene.cameras))

    assert np.linalg.norm(np.array(convergence.centre) - target) < 0.02 * scene.scale
    assert convergence.ring_radius == pytest.approx(
        math.hypot(1.6, 1.5 - scene.body_top) * scene.scale, rel=0.02
    )
    assert convergence.rays_used == convergence.rays_total == len(scene.cameras)


def test_a_camera_aimed_elsewhere_is_left_out_of_the_centre() -> None:
    scene = synthetic_scene()
    stray = look_at(
        "stray",
        scene.cameras[0].centre,
        scene.at(np.array([3.0]), np.array([-3.0]), np.array([0.0]))[0],
        scene.up,
        width=640,
        height=480,
        vertical_fov_deg=50,
    )

    convergence = converge(CameraRays.from_cameras([*scene.cameras, stray]))

    assert convergence.rays_used == len(scene.cameras)
    assert convergence.rays_total == len(scene.cameras) + 1


def test_parallel_cameras_converge_on_nothing() -> None:
    rays = CameraRays(
        names=("a", "b", "c"),
        centres=((0, 0, 0), (1, 0, 0), (2, 0, 0)),
        forwards=((0, 0, 1), (0, 0, 1), (0, 0, 1)),
    )
    with pytest.raises(ObjectFrameError, match="parallel"):
        converge(rays)


# --- floor ----------------------------------------------------------------------------------


def test_the_floor_is_fitted_with_its_normal_towards_the_cameras(with_legs) -> None:
    scene, frame = with_legs

    assert float(np.dot(frame.floor.normal, scene.up)) > 0.9995
    assert abs(frame.floor.heights(scene.floor_point[None])[0]) < 0.003 * scene.scale
    assert frame.floor.band < 0.03 * scene.scale


def test_a_key_bed_with_more_points_than_the_floor_is_not_taken_for_it() -> None:
    scene = synthetic_scene(floor_points=3000, key_bed_points=5000)

    frame = _derive(scene)

    heights = frame.floor.heights(scene.points[scene.parts["floor"]])
    assert np.median(np.abs(heights)) < 0.01 * scene.scale
    assert float(np.dot(frame.floor.normal, scene.up)) > 0.999


# --- box ------------------------------------------------------------------------------------


def test_the_box_is_oriented_to_the_floor_and_the_object(with_legs) -> None:
    scene, frame = with_legs
    axes = np.array(frame.axes)

    assert axes[2] @ scene.up == pytest.approx(1, abs=1e-3)
    # The long side runs along y; x, out of the front, is the narrow axis.
    assert abs(axes[1] @ scene.b) == pytest.approx(1, abs=0.01)
    assert abs(axes[0] @ scene.a) == pytest.approx(1, abs=0.01)
    assert np.linalg.det(axes) == pytest.approx(1)
    # The front faces the first camera (a full ring has no mean direction).
    towards = scene.cameras[0].centre_vector - np.array(frame.centre)
    assert towards @ axes[0] > 0


def test_with_leg_points_the_box_reaches_the_floor(with_legs) -> None:
    scene, frame = with_legs
    depth, width, height = (d / scene.scale for d in frame.dimensions)

    assert frame.points_reach_floor
    assert -0.05 * scene.scale < frame.box_floor_gap <= 0
    assert depth == pytest.approx(0.5 * 1.1, rel=0.05)
    assert width == pytest.approx(1.2 * 1.1, rel=0.05)
    assert height == pytest.approx(scene.body_top * 1.05, rel=0.05)
    assert "stops_short" not in _kinds(frame)


def test_without_leg_points_the_box_stops_short_and_says_so(without_legs) -> None:
    scene, frame = without_legs

    assert not frame.points_reach_floor
    assert frame.points_floor_gap == pytest.approx(scene.leg_length * scene.scale, rel=0.03)
    assert frame.box_floor_gap > 0.6 * scene.leg_length * scene.scale
    [note] = [n for n in frame.notes() if n.kind == "stops_short"]
    assert note.warn and "above the floor" in note.text
    assert frame.dimensions[2] < 0.3 * scene.scale


def test_the_derivation_is_deterministic(with_legs) -> None:
    scene, frame = with_legs
    assert _derive(scene) == frame


def test_the_object_box_holds_the_body_and_legs_but_not_the_floor(with_legs) -> None:
    scene, frame = with_legs
    inside = in_region(frame, scene.points)

    assert inside[scene.parts["body"]].all()
    assert inside[scene.parts["legs"]].mean() > 0.97
    floor_far = scene.points[scene.parts["floor"]]
    assert inside[scene.parts["floor"]].mean() < 0.1
    assert len(floor_far)


# --- neighbours -----------------------------------------------------------------------------


def test_a_neighbour_is_reported_and_left_out_of_the_box() -> None:
    scene = synthetic_scene(neighbour=True)

    frame = _derive(scene)

    neighbour = frame.neighbours[0]
    assert neighbour.id == 1
    assert neighbour.points > 1000
    assert neighbour.inside_share == 0
    assert 0 < neighbour.gap < 0.25 * scene.scale
    side = "right" if np.array(frame.axes[1]) @ scene.b > 0 else "left"
    assert neighbour.side == side
    assert not in_region(frame, scene.points[scene.parts["neighbour"]]).any()
    assert any(n.kind == "neighbour" and "#1" in n.text for n in frame.notes())
    assert "overhang" not in _kinds(frame)


def test_the_object_is_what_the_cameras_aim_at_even_beside_a_bigger_neighbour() -> None:
    scene = synthetic_scene(neighbour=True, neighbour_points=8000)

    frame = _derive(scene)

    assert frame.object.points < frame.neighbours[0].points
    assert in_region(frame, scene.points[scene.parts["body"]]).all()


def test_voxel_components_link_touching_voxels_only() -> None:
    a = np.array([[0.05, 0.05, 0.05], [0.15, 0.15, 0.15], [0.25, 0.05, 0.05]])
    b = np.array([[0.65, 0.05, 0.05]])

    labels = voxel_components(np.vstack([b, a]), 0.1)

    assert labels.tolist() == [1, 0, 0, 0]


# --- adjustments ----------------------------------------------------------------------------


def test_extending_a_face_moves_only_that_face(with_legs) -> None:
    _, frame = with_legs

    adjusted = adjust_geometry(frame, [FaceAdjustment(face="top", fraction=0.1)])

    assert adjusted.dimensions[2] == pytest.approx(frame.dimensions[2] * 1.1)
    assert adjusted.dimensions[:2] == pytest.approx(frame.dimensions[:2])
    assert adjusted.box_floor_gap == pytest.approx(frame.box_floor_gap)
    assert adjusted.axes == frame.axes


def test_shrinking_a_named_face(with_legs) -> None:
    _, frame = with_legs
    axes = np.array(frame.axes)

    adjusted = adjust_geometry(frame, [FaceAdjustment(face="left", fraction=-0.2)])

    assert adjusted.dimensions[1] == pytest.approx(frame.dimensions[1] * 0.8)
    shift = (np.array(adjusted.centre) - np.array(frame.centre)) @ axes[1]
    assert shift == pytest.approx(0.1 * frame.dimensions[1])


@pytest.mark.parametrize("fraction", [0, -1, -1.5, float("nan")])
def test_a_face_adjustment_must_move_the_face_and_keep_the_box(fraction: float) -> None:
    with pytest.raises(ValidationError):
        FaceAdjustment(face="top", fraction=fraction)


def test_reaching_the_floor_keeps_the_sparse_evidence(without_legs) -> None:
    _, frame = without_legs

    adjusted = adjust_geometry(frame, [ReachFloor()])

    assert adjusted.box_floor_gap == pytest.approx(-frame.floor.band)
    assert not adjusted.points_reach_floor
    assert "stops_short" in _kinds(adjusted)


def test_including_a_neighbour_grows_the_box_over_it() -> None:
    scene = synthetic_scene(neighbour=True)
    frame = _derive(scene)

    adjusted = adjust_geometry(frame, [IncludeNeighbour(neighbour=1)])

    assert in_region(adjusted, scene.points[scene.parts["neighbour"]]).mean() > 0.99
    assert 1 not in [n.id for n in adjusted.neighbours]
    with pytest.raises(ValueError, match="no neighbour #1"):
        adjust_geometry(adjusted, [IncludeNeighbour(neighbour=1)])


# --- the Job's frames -----------------------------------------------------------------------


def _propose(job: Job, scene: SyntheticScene, renderer: SplatRenderer | None = None):
    return propose_object_frame(
        job,
        renderer or SplatRenderer(),
        PointCloud(scene.points),
        CameraRays.from_cameras(scene.cameras),
        sfm=SFM,
        derived_from="experiment 1's sparse reconstruction",
        reason="first frame",
    )


def test_a_proposal_records_version_1_and_shows_one_sheet(job: Job) -> None:
    scene = synthetic_scene(legs=False)
    renderer = SplatRenderer()

    proposal = _propose(job, scene, renderer)

    assert proposal.frame.version == 1
    assert OBJECT_FRAMES.latest(job) == proposal.frame
    assert proposal.sheet.images_used == 1
    assert proposal.sheet.images == ("top", "front", "right")
    assert [kind for kind, _, _ in renderer.calls] == ["points"] * 3
    image = Image.open(proposal.sheet.path)
    assert image.format == "JPEG" and max(image.size) <= 1568
    assert "stops_short" in [n.kind for n in proposal.notes]
    [entry] = [e for e in job.ledger.entries() if e.action == "usage.recorded"]
    assert entry.details["object_frame"] == 1


def test_adjusting_records_a_new_version_with_its_history(job: Job) -> None:
    scene = synthetic_scene()
    first = _propose(job, scene).frame
    steps = [FaceAdjustment(face="front", fraction=0.1), FaceAdjustment(face="top", fraction=-0.05)]

    second = adjust_object_frame(job, 1, steps, reason="room for the mallets")

    assert (second.version, second.parent, second.adjustments) == (2, 1, tuple(steps))
    assert second.derived_from == first.derived_from
    assert second.dimensions[0] == pytest.approx(first.dimensions[0] * 1.1)
    assert OBJECT_FRAMES.load(job, 1) == first
    assert OBJECT_FRAMES.latest(job) == second


def _check(base: int, *, flagged: bool) -> FrameCheck:
    faces = tuple(
        FaceCheck(
            face=face,
            beyond=500 if flagged and face == "front" else 0,
            inner=100,
            share=0.8 if flagged and face == "front" else 0.0,
            fraction=0.2 if flagged and face == "front" else None,
            move=0.5 if flagged and face == "front" else None,
        )
        for face in ("front", "back")
    )
    return FrameCheck(
        frame_version=base,
        cloud="dense",
        points_checked=1000,
        share_threshold=0.5,
        min_points=50,
        inner_band=0.05,
        faces=faces,
    )


def test_a_grown_check_records_one_proposed_version(job: Job) -> None:
    base = _propose(job, synthetic_scene()).frame
    check = _check(base.version, flagged=True)
    recorded = len(OBJECT_FRAMES.recorded(job))

    first = propose_grown_frame(job, base, check, reason="loose parts")
    again = propose_grown_frame(job, base, check, reason="loose parts")

    assert first is not None and again == first
    assert len(OBJECT_FRAMES.recorded(job)) == recorded + 1
    assert first.parent == base.version
    assert first.adjustments == check.adjustments()
    assert accepted_object_frame(job) is None


def test_a_check_with_nothing_flagged_records_nothing(job: Job) -> None:
    base = _propose(job, synthetic_scene()).frame
    recorded = OBJECT_FRAMES.recorded(job)

    assert propose_grown_frame(job, base, _check(1, flagged=False), reason="r") is None
    assert OBJECT_FRAMES.recorded(job) == recorded


def test_accepting_a_version(job: Job) -> None:
    _propose(job, synthetic_scene())
    adjust_object_frame(job, 1, [ReachFloor()], reason="down to the floor")
    assert accepted_object_frame(job) is None

    accept_object_frame(job, 1, reason="the first was right")

    accepted = accepted_object_frame(job)
    assert accepted is not None and accepted.version == 1
    with pytest.raises(KeyError):
        accept_object_frame(job, 7, reason="no such frame")


def test_the_sheet_draws_the_box_and_names_the_neighbours(job: Job) -> None:
    scene = synthetic_scene(neighbour=True)
    frame = _propose(job, scene).frame

    sample = object_frame_sheet(job, SplatRenderer(), frame, PointCloud(scene.points))

    pixels = np.array(Image.open(sample.path).convert("RGB")).reshape(-1, 3).astype(int)
    yellow = (pixels[:, 0] > 200) & (pixels[:, 1] > 170) & (pixels[:, 2] < 90)
    assert yellow.sum() > 200
    assert sample.images_used == 2


def test_point_roles_split_floor_object_and_neighbours() -> None:
    scene = synthetic_scene(neighbour=True)
    frame = _derive(scene)

    roles = point_roles(frame, scene.points)

    assert (roles[scene.parts["body"]] == OBJECT).all()
    assert np.mean(roles[scene.parts["floor"]] == FLOOR) > 0.95
    assert np.mean(roles[scene.parts["neighbour"]] == FIRST_NEIGHBOUR) > 0.7


def test_an_object_frame_frames_views_and_scopes_metrics(job: Job) -> None:
    frame = _propose(job, synthetic_scene()).frame

    assert ViewFrame.from_box(frame).half_extents == frame.half_extents
    assert default_region_version(frame) == "object-frame-1" == frame.name


def test_on_the_sample_reconstruction_a_frame_is_derived_or_refused_clearly() -> None:
    # The sample is a tree trunk shot from a partial arc: no floor-standing object, so any
    # result is acceptable as long as it is a frame or an explicit refusal.
    sfm = read_sfm_json(SAMPLE_SFM / "cameras.sfm")
    cloud = np.loadtxt(SAMPLE_SFM / "sfm.ply", skiprows=12, usecols=(0, 1, 2))[:-6]
    try:
        frame = derive_object_frame(cloud, CameraRays.from_sfm(sfm))
    except ObjectFrameError as err:
        assert str(err)
    else:
        assert min(frame.half_extents) > 0


# --- Meshing's bounding box -----------------------------------------------------------------


def _alicevision_model_matrix(t, r, s) -> np.ndarray:
    """`fuseCut::BoundingBox::modelMatrix()` (AliceVision 3.3.0, BoundingBox.hpp), transcribed."""
    pitch, yaw, roll = (math.radians(v) * 0.5 for v in r)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cycr, sysr = cy * cr, sy * sr
    w = cycr * cp + sysr * sp
    x = cycr * sp + sysr * cp
    y = sy * cr * cp - cy * sr * sp
    z = cy * sr * cp - sy * cr * sp
    # Eigen::Quaterniond(w, x, y, z).matrix()
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    model = np.eye(4)
    model[:3, :3] = rotation @ np.diag(s)
    model[:3, 3] = t
    return model


def _hexahedron(bounds: ObjectFrameBounds) -> np.ndarray:
    model = _alicevision_model_matrix(bounds.translation, bounds.rotation, bounds.scale)
    cube = np.array([[x, y, z, 1] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])
    return (cube @ model.T)[:, :3]


def test_meshing_reconstructs_inside_the_object_frame(with_legs) -> None:
    _, frame = with_legs

    bounds = meshing_bounds(frame, "object-frame-1")

    # The box already reaches the floor band, so Meshing's box is the frame's own.
    assert _hexahedron(bounds) == pytest.approx(frame.corners(), abs=1e-9)
    assert bounds.scale == pytest.approx(frame.half_extents)
    settings = bounds.settings()
    assert settings["Meshing.useBoundingBox"] is True
    assert settings["Meshing.boundingBox.bboxTranslation.x"] == pytest.approx(frame.centre[0])


def test_meshing_bounds_of_a_recorded_frame_are_named_by_version(job: Job) -> None:
    frame = _propose(job, synthetic_scene()).frame
    assert meshing_bounds(frame).frame == "object-frame-1"


@pytest.mark.parametrize("seed", range(20))
def test_euler_angles_round_trip_in_meshings_order(seed: int) -> None:
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )

    angles = euler_yxz_degrees(rotation)

    assert rotation_from_euler_yxz(angles) == pytest.approx(rotation, abs=1e-9)
    assert _alicevision_model_matrix((0, 0, 0), angles, (1, 1, 1))[:3, :3] == pytest.approx(
        rotation, abs=1e-9
    )


@pytest.mark.parametrize("pitch", [90.0, -90.0])
def test_euler_angles_at_gimbal_lock(pitch: float) -> None:
    rotation = rotation_from_euler_yxz((pitch, 30.0, 20.0))

    assert rotation_from_euler_yxz(euler_yxz_degrees(rotation)) == pytest.approx(rotation, abs=1e-9)


def test_a_recorded_frame_survives_a_reload(job: Job) -> None:
    frame = _propose(job, synthetic_scene(neighbour=True)).frame
    data = json.loads(OBJECT_FRAMES.file(job, 1).read_text())

    assert data["version"] == 1 and data["neighbours"][0]["id"] == 1
    assert OBJECT_FRAMES.load(job, 1) == frame


def test_meshing_always_reaches_the_floor_but_the_frame_keeps_its_own_box(without_legs) -> None:
    _, frame = without_legs

    bounds = meshing_bounds(frame, "object-frame-1")

    corners = _hexahedron(bounds)
    heights = frame.floor.heights(corners)
    assert heights.min() == pytest.approx(-frame.floor.band)
    assert heights.max() == pytest.approx(frame.box_top_above_floor)
    assert frame.box_floor_gap > 0.6 * 0.75 * 0.37
    assert not frame.points_reach_floor
    axes = np.array(frame.axes)
    local = (corners - np.array(frame.centre)) @ axes.T
    assert np.abs(local[:, :2]).max(axis=0) == pytest.approx(frame.half_extents[:2])


# --- review fixes ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("camera_height", "aim_height"), [(0.9, 0.9), (0.35, 0.9)], ids=["level", "upward"]
)
def test_level_and_upward_looking_rigs_find_the_floor(camera_height, aim_height) -> None:
    scene = synthetic_scene(camera_height=camera_height, aim_height=aim_height)

    frame = _derive(scene)

    assert float(np.dot(frame.floor.normal, scene.up)) > 0.999
    assert frame.points_reach_floor


def test_an_object_taller_than_the_cameras_keeps_its_top() -> None:
    scene = synthetic_scene(body_height=1.5, camera_height=1.2, aim_height=1.4)

    frame = _derive(scene)

    assert frame.points_top_above_floor == pytest.approx(2.25 * scene.scale, rel=0.02)
    assert in_region(frame, scene.points[scene.parts["body"]]).all()


def test_legs_broken_into_pieces_are_taken_in_and_the_box_reaches_the_floor() -> None:
    scene = synthetic_scene(leg_fragments=3)

    frame = _derive(scene)

    assert len(frame.supports) >= 8
    assert frame.points_reach_floor
    assert frame.box_floor_gap <= 0
    assert in_region(frame, scene.points[scene.parts["legs"]]).mean() > 0.97
    assert not frame.neighbours
    assert "supports" in _kinds(frame)
    assert frame.box_top_above_floor == pytest.approx(scene.body_top * scene.scale, rel=0.06)


def test_a_neighbour_beside_the_object_is_not_taken_for_a_support() -> None:
    scene = synthetic_scene(neighbour=True, leg_fragments=3)

    frame = _derive(scene)

    assert frame.neighbours and frame.neighbours[0].points > 1000
    assert not in_region(frame, scene.points[scene.parts["neighbour"]]).any()


def test_legs_reflected_below_the_floor_do_not_thicken_the_band() -> None:
    plain = _derive(synthetic_scene())
    scene = synthetic_scene(mirrored_legs=True)

    frame = _derive(scene)

    threshold = frame.params.floor_threshold * frame.convergence.ring_radius
    assert frame.floor.band <= plain.floor.band + 0.5 * threshold
    assert frame.points_reach_floor


def test_the_floor_hardly_depends_on_the_points_order(with_legs) -> None:
    scene, frame = with_legs
    order = np.random.default_rng(5).permutation(len(scene.points))

    shuffled = derive_object_frame(scene.points[order], CameraRays.from_cameras(scene.cameras))

    assert float(np.dot(shuffled.floor.normal, frame.floor.normal)) > 0.99999
    assert shuffled.dimensions == pytest.approx(frame.dimensions, rel=0.02)


def test_an_object_filling_the_ring_is_flagged() -> None:
    scene = synthetic_scene()
    frame = _derive(scene, cluster_radius=0.4)

    assert frame.fills_ring
    assert "fills_ring" in _kinds(frame)
    assert not _derive(scene).fills_ring


def test_yaw_comes_from_the_footprint_rectangle_not_point_density() -> None:
    scene = synthetic_scene(key_bed_points=0)
    # Pile extra points along one end of the body: principal axes would tilt, the rectangle not.
    end = scene.at(
        np.random.default_rng(1).uniform(-0.25, 0.25, 3000),
        np.random.default_rng(2).uniform(0.4, 0.6, 3000),
        np.full(3000, scene.leg_length + 0.1),
    )
    end_b = scene.at(
        np.random.default_rng(3).uniform(0.15, 0.25, 3000),
        np.random.default_rng(4).uniform(-0.6, 0.6, 3000),
        np.full(3000, scene.leg_length + 0.1),
    )
    points = np.vstack([scene.points, end, end_b])

    frame = derive_object_frame(points, CameraRays.from_cameras(scene.cameras))

    assert abs(np.array(frame.axes[1]) @ scene.b) == pytest.approx(1, abs=1e-3)


def test_a_square_footprint_keeps_the_previous_accepted_yaw_and_front(with_legs) -> None:
    scene = synthetic_scene(yaw_deg=0)
    square = synthetic_scene(yaw_deg=0)
    # A square body: no yaw of its own.
    body = square.at(
        np.random.default_rng(0).uniform(-0.4, 0.4, 4000),
        np.random.default_rng(1).uniform(-0.4, 0.4, 4000),
        np.random.default_rng(2).uniform(0.75, 0.9, 4000),
    )
    floor = square.points[square.parts["floor"]]
    points = np.vstack([floor, body])
    rays = CameraRays.from_cameras(scene.cameras)
    turn = np.radians(30)
    x = np.cos(turn) * scene.a + np.sin(turn) * scene.b
    previous = ViewFrame(
        centre=tuple(scene.body_centre),
        axes=(tuple(-x), tuple(np.cross(scene.up, -x)), tuple(scene.up)),
        half_extents=(0.1, 0.1, 0.1),
        source="object_frame",
    )

    frame = derive_object_frame(points, rays, previous=previous)

    assert np.array(frame.axes[0]) @ -x == pytest.approx(1, abs=1e-3)


def test_neighbour_overlap_is_measured_on_all_its_points() -> None:
    scene = synthetic_scene(neighbour=True, neighbour_gap=0.25)
    frame = _derive(scene)
    n = frame.neighbours[0]

    grown = adjust_geometry(frame, [FaceAdjustment(face=n.side, fraction=0.1)])

    assert grown.neighbours[0].gap < n.gap
    assert n.gap == pytest.approx(
        np.linalg.norm(
            np.maximum(
                np.abs(
                    (scene.points[scene.parts["neighbour"]] - np.array(frame.centre))
                    @ np.array(frame.axes).T
                )
                - frame.half_extents,
                0,
            ),
            axis=1,
        ).min()
    )


def test_camera_rays_agree_from_the_sfm_and_from_cameras() -> None:
    sfm = read_sfm_json(SAMPLE_SFM / "cameras.sfm")

    from_sfm = CameraRays.from_sfm(sfm)
    from_cameras = CameraRays.from_cameras(load_cameras(SAMPLE_SFM / "cameras.sfm"))

    assert from_sfm.names == from_cameras.names
    assert np.array(from_sfm.centres) == pytest.approx(np.array(from_cameras.centres))
    assert np.array(from_sfm.forwards) == pytest.approx(np.array(from_cameras.forwards), abs=1e-9)


# --- second review --------------------------------------------------------------------------


def _faces_along_x(frame: FrameGeometry) -> tuple[float, float]:
    centre = np.array(frame.centre) @ np.array(frame.axes[0])
    return centre - frame.half_extents[0], centre + frame.half_extents[0]


def test_a_shelf_sticking_out_past_the_legs_does_not_move_the_front_face(with_legs) -> None:
    _, plain = with_legs
    scene = synthetic_scene(shelf_overhang=0.15)

    frame = _derive(scene)

    assert any(s.points > 600 for s in frame.supports)
    assert _faces_along_x(frame) == pytest.approx(_faces_along_x(plain), abs=1e-3)
    assert frame.dimensions[1] == pytest.approx(plain.dimensions[1], abs=1e-3)
    assert frame.points_reach_floor


def test_a_cluster_under_the_object_reaching_well_out_is_reported_as_overhung() -> None:
    scene = synthetic_scene(shelf_overhang=0.5)

    frame = _derive(scene)

    [shelf] = [n for n in frame.neighbours if n.inside_share > 0]
    assert shelf.points > 600
    [note] = [n for n in frame.notes() if n.kind == "overhang"]
    assert note.warn and f"#{shelf.id}" in note.text and "overhang" in note.text


def test_meshing_keeps_a_bottom_face_the_agent_placed(without_legs) -> None:
    _, frame = without_legs

    raised = adjust_geometry(frame, [FaceAdjustment(face="bottom", fraction=-0.1)])
    later = adjust_geometry(raised, [FaceAdjustment(face="top", fraction=0.1)])

    for adjusted in (raised, later):
        heights = frame.floor.heights(_hexahedron(meshing_bounds(adjusted, "f")))
        assert heights.min() == pytest.approx(adjusted.box_floor_gap)
    assert later.bottom_fixed


def test_one_stray_hull_point_does_not_turn_the_rectangle() -> None:
    rng = np.random.default_rng(0)
    rectangle = np.stack([rng.uniform(-2, 2, 2000), rng.uniform(-0.5, 0.5, 2000)], axis=1)
    stray = np.array([[2.0, 1.6]])

    short, aspect = derive._min_area_rectangle(np.vstack([rectangle, stray]))

    assert abs(short[1]) == pytest.approx(1, abs=1e-3)
    assert aspect > 3


def test_the_sfm_identity_names_the_producing_node(tmp_path: Path) -> None:
    cached = tmp_path / "cache" / "ConvertSfMFormat" / ("c" * 40) / "sfm.json"
    cached.parent.mkdir(parents=True)
    cached.write_text("{}")
    loose = tmp_path / "sfm.json"
    loose.write_text("{}")

    identity = SfmIdentity.of_file(cached)

    assert identity.node == "ConvertSfMFormat/" + "c" * 40
    assert identity.sha256 == SfmIdentity.of_file(loose).sha256
    assert SfmIdentity.of_file(loose).node is None


def _flipped(frame: FrameGeometry) -> FrameGeometry:
    x, y, z = (np.array(a) for a in frame.axes)
    return frame.model_copy(update={"axes": (tuple(-x), tuple(-y), tuple(z))})


def test_an_accepted_frame_steers_a_re_derivation_only_from_the_same_sfm(job: Job) -> None:
    scene = synthetic_scene()
    flipped = record_object_frame(
        job, _flipped(_derive(scene)), sfm=SFM, derived_from="s", actor="agent", reason="r"
    )
    accept_object_frame(job, flipped.version, reason="the back is the front")
    assert accepted_frame_for(job, OTHER_SFM) is None

    same = _propose(job, scene).frame
    other = propose_object_frame(
        job,
        SplatRenderer(),
        PointCloud(scene.points),
        CameraRays.from_cameras(scene.cameras),
        sfm=OTHER_SFM,
        derived_from="another solve",
    ).frame

    assert np.array(same.axes[0]) @ np.array(flipped.axes[0]) > 0.99
    assert np.array(other.axes[0]) @ np.array(flipped.axes[0]) < -0.99
    assert (same.sfm, other.sfm) == (SFM, OTHER_SFM)
    assert adjust_object_frame(job, other.version, [ReachFloor()], reason="r").sfm == OTHER_SFM


def _with_fragment(
    scene: SyntheticScene,
    frame: FrameGeometry,
    *,
    up_links: float,
    side_links: float,
    points: int = 20,
    z: float | None = None,
) -> np.ndarray:
    """The scene's points plus a small cube fragment, 0.5 link across.

    It sits `up_links` above the frame's own top (or at frame height `z`), `side_links` along
    frame y from the object's centre.
    """
    link = frame.params.link * frame.convergence.ring_radius
    height = frame.object.high[2] + up_links * link if z is None else z
    axes = np.array(frame.axes)
    centre = axes @ np.array(frame.object.centre)
    centre[2] = height
    centre[1] += side_links * link
    local = centre + np.random.default_rng(1).uniform(-0.25 * link, 0.25 * link, (points, 3))
    return np.vstack([scene.points, local @ axes])


def _derive_points(scene: SyntheticScene, points: np.ndarray) -> FrameGeometry:
    return derive_object_frame(points, CameraRays.from_cameras(scene.cameras))


def test_a_fragment_above_the_object_in_its_footprint_is_taken_in() -> None:
    scene = synthetic_scene()
    base = _derive(scene)
    link = base.params.link * base.convergence.ring_radius
    top = base.box_top_above_floor
    points = _with_fragment(scene, base, up_links=2.0, side_links=0.0)

    frame = _derive_points(scene, points)

    assert len(frame.loose_parts) == 1 and frame.loose_parts[0].points == 20
    assert frame.box_top_above_floor > top + link
    assert frame.loose_faces == ("top",)
    note = next(n for n in frame.notes() if n.kind == "loose_parts")
    assert "1 small fragment(s) (20 points)" in note.text and "top face" in note.text
    assert not note.warn
    assert not frame.neighbours


def test_a_fragment_outside_the_footprint_is_not_taken_in() -> None:
    scene = synthetic_scene()
    base = _derive(scene)
    link = base.params.link * base.convergence.ring_radius
    reach = (base.object.high[1] - (np.array(base.axes) @ base.object.centre)[1]) / link + 3
    points = _with_fragment(scene, base, up_links=1.0, side_links=reach)

    frame = _derive_points(scene, points)

    assert frame.loose_parts == () and frame.loose_faces == ()
    assert "loose_parts" not in _kinds(frame)
    assert np.allclose(frame.centre, base.centre) and np.allclose(
        frame.half_extents, base.half_extents
    )


def test_a_fragment_far_above_the_box_is_not_taken_in() -> None:
    scene = synthetic_scene()
    base = _derive(scene)
    points = _with_fragment(scene, base, up_links=8.0, side_links=0.0)

    frame = _derive_points(scene, points)

    assert frame.loose_parts == ()
    assert np.allclose(frame.centre, base.centre)
    assert np.allclose(frame.half_extents, base.half_extents)


def test_fragments_inside_the_box_join_without_moving_a_face() -> None:
    scene = synthetic_scene()
    base = _derive(scene)
    mid = base.floor.level + 0.5 * scene.leg_length * scene.scale
    points = _with_fragment(scene, base, up_links=0.0, side_links=0.0, z=mid)

    frame = _derive_points(scene, points)

    assert len(frame.loose_parts) == 1
    assert frame.loose_faces == ()
    note = next(n for n in frame.notes() if n.kind == "loose_parts")
    assert "moved out" not in note.text
    assert np.allclose(frame.centre, base.centre)
    assert np.allclose(frame.half_extents, base.half_extents)


def test_a_frame_document_without_loose_parts_loads() -> None:
    data = _derive(synthetic_scene()).model_dump(mode="json")
    del data["loose_parts"], data["loose_faces"]
    assert FrameGeometry.model_validate(data).loose_parts == ()


def test_the_loose_parts_note_lists_three_faces_with_commas() -> None:
    scene = synthetic_scene()
    points = _with_fragment(scene, _derive(scene), up_links=2.0, side_links=0.0)
    frame = _derive_points(scene, points).model_copy(
        update={"loose_faces": ("front", "back", "top")}
    )
    note = next(n for n in frame.notes() if n.kind == "loose_parts")
    assert "the front, back and top face(s) moved out" in note.text


@pytest.mark.parametrize(
    ("words", "text"),
    [
        ((), ""),
        (("top",), "top"),
        (("front", "top"), "front and top"),
        (("front", "back", "top"), "front, back and top"),
    ],
)
def test_words_are_listed_with_a_final_and(words, text) -> None:
    assert and_list(words) == text


@pytest.mark.parametrize(
    ("name", "version"),
    [
        ("object-frame-1", 1),
        ("object-frame-12", 12),
        ("object-frame-0", None),
        ("object-frame-", None),
        ("object-frame-x", None),
        ("frame-3", None),
        ("other-frame-3", None),
        ("3", None),
    ],
)
def test_a_frame_version_is_read_from_its_name(name, version) -> None:
    assert frame_version_from_name(name) == version
