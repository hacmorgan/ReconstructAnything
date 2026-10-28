from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from reconstruct_anything.alicevision import Mesh, PointCloud
from reconstruct_anything.capture.sampling import deliver_sample
from reconstruct_anything.evaluation.views import (
    DEFAULT_VIEW_SET,
    VIEW_FRAMES,
    ViewFrame,
    frame_for,
    job_fallback_frame,
    render_view_sheet,
    robust_core_frame,
    view_cameras,
    views_digest,
)
from reconstruct_anything.job import BudgetLimits, Job
from reconstruct_anything.render.cameras import Camera, load_cameras, look_at, project
from reconstruct_anything.render.renderer import ClipBox, Render

SAMPLE_SFM = Path(__file__).parents[1] / "fixtures" / "sample_sfm"


class SplatRenderer:
    """A CPU stand-in for the GPU renderer: projects vertices or points to single pixels."""

    def __init__(self) -> None:
        self.geometry: dict[str, np.ndarray] = {}
        self.calls: list[tuple[str, Camera, float]] = []
        self.clips: list[ClipBox | None] = []

    def set_mesh(self, mesh: Mesh) -> None:
        self.geometry["mesh"] = mesh.vertices

    def set_points(self, cloud: PointCloud) -> None:
        self.geometry["points"] = cloud.points

    def _splat(self, kind: str, camera: Camera, scale: float, clip: ClipBox | None) -> Render:
        self.calls.append((kind, camera, scale))
        self.clips.append(clip)
        w, h = camera.scaled_size(scale)
        points = self.geometry[kind]
        if clip is not None:
            local = (points - clip.centre) @ np.array(clip.axes).T
            points = points[(np.abs(local) <= clip.half_extents).all(axis=1)]
        uv, z = project(camera, points)
        px = np.floor((uv + 0.5) * scale).astype(float)
        keep = (z > 0) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        cols, rows = px[keep, 0].astype(int), px[keep, 1].astype(int)
        color = np.zeros((h, w, 3), np.uint8)
        depth = np.zeros((h, w), np.float32)
        color[rows, cols] = 200
        depth[rows, cols] = z[keep]
        return Render(color, depth)

    def render_mesh(
        self, camera: Camera, *, scale: float = 1.0, clip: ClipBox | None = None
    ) -> Render:
        return self._splat("mesh", camera, scale, clip)

    def render_points(
        self,
        camera: Camera,
        *,
        scale: float = 1.0,
        point_size: float = 2.0,
        clip: ClipBox | None = None,
    ) -> Render:
        return self._splat("points", camera, scale, clip)


@dataclass(frozen=True)
class Box:
    """Shaped like Task 22's Object Frame, as far as framing cares."""

    centre: tuple[float, float, float]
    axes: tuple[tuple[float, float, float], ...]
    half_extents: tuple[float, float, float]


BOX = Box(
    centre=(1.0, 2.0, 0.5), axes=((1, 0, 0), (0, 1, 0), (0, 0, 1)), half_extents=(1, 0.5, 0.5)
)


def _cube(half: float = 0.5, centre: tuple[float, float, float] = (1.0, 2.0, 0.5)) -> Mesh:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1]]
    faces += [[2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return Mesh(corners + centre, np.array(faces))


def _grid_points(n: int = 2000, seed: int = 0) -> PointCloud:
    rng = np.random.default_rng(seed)
    return PointCloud(rng.uniform(-0.5, 0.5, (n, 3)) * (2, 1, 1) + BOX.centre)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    data = tmp_path / "capture"
    data.mkdir()
    return Job.create(
        tmp_path / "jobs", prompt="p", data_path=data, limits=BudgetLimits(image_budget=3)
    )


def test_the_view_set_is_the_specified_eight() -> None:
    assert [v.name for v in DEFAULT_VIEW_SET.views] == [
        "top",
        "front",
        "back",
        "left",
        "right",
        "oblique_front_left",
        "oblique_back_right",
        "low_oblique",
    ]


def test_view_cameras_are_placed_in_the_frame_axes() -> None:
    frame = ViewFrame.from_box(BOX)
    cameras = {c.name: c for c in view_cameras(frame)}
    centre = np.array(BOX.centre)

    def offset(name: str) -> np.ndarray:
        return cameras[name].centre_vector - centre

    assert offset("top")[2] > 0 and np.allclose(offset("top")[:2], 0)
    assert cameras["top"].forward == pytest.approx([0, 0, -1])
    assert offset("front")[0] > 0 and offset("back")[0] < 0
    assert offset("right")[1] > 0 and offset("left")[1] < 0
    assert offset("front")[2] == pytest.approx(0)
    of, ob = offset("oblique_front_left"), offset("oblique_back_right")
    assert of[0] > 0 and of[1] < 0 and of[2] > 0
    assert ob[0] < 0 and ob[1] > 0 and ob[2] > 0
    low = cameras["low_oblique"].centre_vector
    assert low[2] == pytest.approx(0.0 + 0.15 * 1.0)  # leg height: 15% up from the bottom face
    distances = {round(float(np.linalg.norm(offset(n))), 6) for n in cameras if n != "low_oblique"}
    assert len(distances) == 1
    # Top view: the front of the box is at the bottom of the image.
    uv, _ = project(cameras["top"], np.array([[2.0, 2.0, 0.5]]))
    assert uv[0][1] > (cameras["top"].height - 1) / 2


def test_every_view_but_the_low_one_shows_the_whole_box() -> None:
    frame = ViewFrame.from_box(BOX)
    corners = np.array(
        [[x, y, z] for x in (0.0, 2.0) for y in (1.5, 2.5) for z in (0.0, 1.0)], dtype=float
    )
    for camera in view_cameras(frame):
        uv, z = project(camera, corners)
        assert (z > 0).all(), camera.name
        if camera.name != "low_oblique":
            assert (uv >= 0).all() and (uv[:, 0] < camera.width).all(), camera.name
            assert (uv[:, 1] < camera.height).all(), camera.name


def test_views_are_identical_for_the_same_frame_and_differ_for_another() -> None:
    frame = ViewFrame.from_box(BOX)
    again = ViewFrame.from_box(Box(BOX.centre, BOX.axes, BOX.half_extents))
    assert view_cameras(frame) == view_cameras(again)
    assert views_digest(frame) == views_digest(again)
    # Where the frame came from does not change the cameras.
    assert views_digest(frame) == views_digest(frame.model_copy(update={"source": "robust_core"}))
    moved = frame.model_copy(update={"centre": (1.0, 2.0, 0.6)})
    assert views_digest(moved) != views_digest(frame)


def test_frame_rejects_bad_axes() -> None:
    with pytest.raises(ValueError, match="orthonormal"):
        ViewFrame.from_box(Box(BOX.centre, ((1, 0, 0), (1, 1, 0), (0, 0, 1)), BOX.half_extents))
    with pytest.raises(ValueError, match="right-handed"):
        ViewFrame.from_box(Box(BOX.centre, ((1, 0, 0), (0, -1, 0), (0, 0, 1)), BOX.half_extents))


def _object_on_floor_scene(seed: int = 0) -> tuple[np.ndarray, list[Camera], np.ndarray]:
    """Floor, an object, a far neighbour, and a ring of cameras aimed down at the object.

    World up is a tilted axis, so nothing relies on the world z axis.
    """
    rng = np.random.default_rng(seed)
    up = np.array([0.2, -0.3, 0.93])
    up /= np.linalg.norm(up)
    a = np.cross(up, [1, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    origin = np.array([3.0, -1.0, 2.0])

    def at(u: np.ndarray, v: np.ndarray, h: np.ndarray) -> np.ndarray:
        return origin + np.outer(u, a) + np.outer(v, b) + np.outer(h, up)

    floor = at(rng.uniform(-3, 3, 3000), rng.uniform(-3, 3, 3000), rng.normal(0, 0.005, 3000))
    body = at(
        rng.uniform(-0.6, 0.6, 2000), rng.uniform(-0.3, 0.3, 2000), rng.uniform(0.4, 0.8, 2000)
    )
    neighbour = at(rng.uniform(5, 6, 800), rng.uniform(5, 6, 800), rng.uniform(0, 2, 800))
    target = origin + 0.5 * up
    cameras = []
    for k in range(12):
        theta = 2 * np.pi * k / 12 + 0.3
        eye = origin + 2.5 * (np.cos(theta) * a + np.sin(theta) * b) + 1.5 * up
        cameras.append(
            look_at(f"c{k}", eye, target, up, width=400, height=300, vertical_fov_deg=50)
        )
    return np.vstack([floor, body, neighbour]), cameras, up


def test_robust_core_frame_finds_up_and_ignores_neighbours() -> None:
    points, cameras, up = _object_on_floor_scene()

    frame = robust_core_frame(points, cameras)

    assert frame.source == "robust_core"
    assert np.array(frame.axes[2]) == pytest.approx(up, abs=0.02)
    # The neighbour is ~7.8 away from the object; the core box stays inside the camera ring.
    assert max(frame.half_extents) < 2.5
    centre = np.array(frame.centre)
    assert np.linalg.norm(centre - (np.array([3.0, -1.0, 2.0]) + 0.4 * up)) < 0.6
    # The front faces the first camera.
    towards = cameras[0].centre_vector - centre
    assert float(towards @ np.array(frame.axes[0])) > 0


def test_robust_core_frame_on_the_sample_reconstruction() -> None:
    cameras = load_cameras(SAMPLE_SFM / "cameras.sfm")
    cloud = np.loadtxt(SAMPLE_SFM / "sfm.ply", skiprows=12, usecols=(0, 1, 2))[:-6]

    frame = robust_core_frame(cloud, cameras)

    low, high = np.percentile(cloud, [1, 99], axis=0)
    assert ((np.array(frame.centre) > low) & (np.array(frame.centre) < high)).all()
    # Every camera of this partial orbit looks at the framed box centre.
    for camera in cameras:
        _, z = project(camera, np.array([frame.centre]))
        assert z[0] > 0


def test_frame_for_prefers_the_object_frame(job: Job) -> None:
    points, cameras, _ = _object_on_floor_scene()

    assert frame_for(job, BOX, points, cameras, derived_from="x").source == "object_frame"
    assert VIEW_FRAMES.latest(job) is None
    assert frame_for(job, None, points, cameras, derived_from="x").source == "robust_core"


def test_the_fallback_frame_is_recorded_once_per_job(job: Job, tmp_path: Path) -> None:
    points, cameras, _ = _object_on_floor_scene(seed=0)
    other_points, _, _ = _object_on_floor_scene(seed=7)
    assert views_digest(robust_core_frame(points, cameras)) != views_digest(
        robust_core_frame(other_points, cameras)
    )

    first = job_fallback_frame(job, points, cameras, derived_from="experiment 1's sparse points")
    # A later experiment reconstructs different points; a fresh handle sees the recorded frame.
    reopened = Job.open(tmp_path / "jobs", job.id)
    second = job_fallback_frame(reopened, other_points, cameras[3:], derived_from="experiment 2")

    assert first == second and views_digest(first) == views_digest(second)
    recorded = VIEW_FRAMES.latest(reopened)
    assert recorded is not None
    assert (recorded.version, recorded.derived_from) == (1, "experiment 1's sparse points")
    entry = reopened.ledger.entries()[-1]
    assert entry.action == "view_frame.recorded" and entry.details["version"] == 1


def test_the_fallback_front_does_not_depend_on_camera_order() -> None:
    points, cameras, _ = _object_on_floor_scene()
    partial = cameras[:5]

    for subset in (partial, cameras):
        a, b = robust_core_frame(points, subset), robust_core_frame(points, subset[::-1])
        # Equal up to summation order.
        assert np.array(a.axes) == pytest.approx(np.array(b.axes), abs=1e-9)
        assert a.centre == pytest.approx(b.centre, abs=1e-9)
        assert a.half_extents == pytest.approx(b.half_extents, abs=1e-9)


def test_view_sheet_is_one_capped_image_that_debits_the_budget(job: Job) -> None:
    renderer = SplatRenderer()
    frame = ViewFrame.from_box(BOX)
    before = {p for p in job.paths.root.rglob("*") if p.is_file()} | {job.paths.lock_file}

    sheet = render_view_sheet(
        job, renderer, frame, mesh=_cube(), points=_grid_points(), experiment=4, max_side=1000
    )

    after = {p for p in job.paths.root.rglob("*") if p.is_file()} | {job.paths.lock_file}
    assert after - before == {sheet.sample.path}  # renders stay in memory
    assert sheet.sample.path.parent == job.paths.evidence_dir / "samples"
    with Image.open(sheet.sample.path) as img:
        assert img.format == "JPEG" and max(img.size) <= 1000
    assert (sheet.sample.images_used, sheet.sample.images_remaining) == (1, 2)
    assert job.record.budget.usage.images == 1
    assert [(t.kind, t.view) for t in sheet.tiles] == [
        (kind, v.name) for kind in ("mesh", "points") for v in DEFAULT_VIEW_SET.views
    ]
    assert all(t.coverage > 0 for t in sheet.tiles)
    entry = job.ledger.entries()[-1]
    assert entry.details["images"] == 1
    assert entry.details["experiment"] == 4
    assert entry.details["views_digest"] == sheet.views_digest == views_digest(frame)
    assert entry.details["kinds"] == ["mesh", "points"]
    assert entry.details["empty_views"] == []


def test_two_experiments_get_the_same_cameras_whatever_the_sheet_size(job: Job) -> None:
    frame = ViewFrame.from_box(BOX)
    first, second = SplatRenderer(), SplatRenderer()

    a = render_view_sheet(job, first, frame, mesh=_cube(), experiment=1)
    b = render_view_sheet(job, second, frame, mesh=_cube(0.4), experiment=2, max_side=600)

    assert a.views_digest == b.views_digest
    assert [c for _, c, _ in first.calls] == [c for _, c, _ in second.calls]
    assert len(a.tiles) == 8 and first.calls[0][2] != second.calls[0][2]


def test_views_showing_nothing_are_reported(job: Job) -> None:
    # Far below the points: every view looks level or down, away from them.
    far_away = ViewFrame.from_box(Box((1.0, 2.0, -100.0), BOX.axes, (0.1, 0.1, 0.1)))

    sheet = render_view_sheet(job, SplatRenderer(), far_away, points=_grid_points())

    assert all(t.coverage == 0 for t in sheet.tiles)
    assert len(job.ledger.entries()[-1].details["empty_views"]) == 8


def test_geometry_beyond_the_padded_frame_is_clipped(job: Job) -> None:
    renderer = SplatRenderer()
    frame = ViewFrame.from_box(BOX)
    rng = np.random.default_rng(1)
    # A wall of points between the front camera and the box: a room around the object.
    wall = np.column_stack([np.full(500, 3.0), rng.uniform(1, 3, 500), rng.uniform(0, 1, 500)])

    sheet = render_view_sheet(job, renderer, frame, points=PointCloud(wall))

    assert renderer.clips[0] == ClipBox(
        centre=BOX.centre, axes=BOX.axes, half_extents=(1.25, 0.625, 0.625)
    )
    assert all(t.coverage == 0 for t in sheet.tiles)
    unclipped = DEFAULT_VIEW_SET.model_copy(update={"clip_padding": None})
    assert views_digest(frame, unclipped) != views_digest(frame)
    sheet = render_view_sheet(
        job, SplatRenderer(), frame, points=PointCloud(wall), view_set=unclipped
    )
    assert any(t.coverage > 0 for t in sheet.tiles)


def test_a_bad_quality_is_refused_before_rendering(job: Job) -> None:
    renderer = SplatRenderer()

    with pytest.raises(ValueError, match="quality"):
        render_view_sheet(job, renderer, ViewFrame.from_box(BOX), mesh=_cube(), quality=0)
    assert renderer.calls == []


def test_sample_details_cannot_overwrite_the_sample_path(job: Job) -> None:
    with pytest.raises(ValueError, match="sample"):
        deliver_sample(job, Image.new("RGB", (8, 8)), "views", ("a",), 80, "", {"sample": "x"})
    assert job.record.budget.usage.images == 0


def test_view_sheet_needs_geometry(job: Job) -> None:
    with pytest.raises(ValueError, match="mesh, a point cloud or both"):
        render_view_sheet(job, SplatRenderer(), ViewFrame.from_box(BOX))
    assert job.record.budget.usage.images == 0
