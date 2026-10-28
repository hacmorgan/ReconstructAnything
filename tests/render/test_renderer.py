"""GPU renders agree with the numpy camera model; run with RA_ENGINE_TESTS=1.

Without NVIDIA, Mesa's llvmpipe runs the same code with
`__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1`.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from reconstruct_anything.alicevision import Mesh, PointCloud, read_sfm_json
from reconstruct_anything.render.cameras import Camera, cameras_from_sfm, look_at, project
from reconstruct_anything.render.renderer import ClipBox, Renderer

pytestmark = pytest.mark.gpu

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_sfm"


@pytest.fixture(scope="module")
def renderer() -> Iterator[Renderer]:
    with Renderer() as r:
        yield r


def _cube(half: float, centre: tuple[float, float, float]) -> Mesh:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    # Counter-clockwise seen from outside.
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1]]
    faces += [[2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return Mesh(corners + centre, np.array(faces))


def _expected_pixels(camera: Camera, points: np.ndarray, scale: float) -> np.ndarray:
    uv, _ = project(camera, points)
    return np.floor(np.nan_to_num((uv + 0.5) * scale, nan=-1.0)).astype(int)


def test_points_from_a_solved_camera_land_where_numpy_projects_them(renderer: Renderer) -> None:
    sfm = read_sfm_json(FIXTURE / "sfm.json")
    camera = cameras_from_sfm(sfm)[0]
    landmarks = sfm.landmarks
    scale = 0.25
    w, h = camera.scaled_size(scale)
    expected = _expected_pixels(camera, landmarks, scale)
    inside = (expected[:, 0] >= 1) & (expected[:, 0] < w - 1)
    inside &= (expected[:, 1] >= 1) & (expected[:, 1] < h - 1)
    renderer.set_points(PointCloud(landmarks, np.ones_like(landmarks)))

    render = renderer.render_points(camera, scale=scale, point_size=1.0)

    assert render.color.shape == (h, w, 3) and render.depth.shape == (h, w)
    hits = [render.mask[y - 1 : y + 2, x - 1 : x + 2].any() for x, y in expected[inside]]
    assert inside.sum() > 1000
    assert np.mean(hits) > 0.99
    # Depth is camera z.
    _, z = project(camera, landmarks)
    x, y = expected[inside][0]
    window = render.depth[y - 1 : y + 2, x - 1 : x + 2]
    assert window[window > 0].min() <= z[inside][0] * 1.001


def test_mesh_silhouette_depth_and_face_colours(renderer: Renderer) -> None:
    camera = look_at(
        "c", (0, 0, -5), (0, 0, 0), (0, -1, 0), width=320, height=240, vertical_fov_deg=40
    )
    renderer.set_mesh(_cube(0.5, (0.0, 0.0, 0.0)))

    render = renderer.render_mesh(camera)

    corners = np.array([[x, y, -0.5] for x in (-0.5, 0.5) for y in (-0.5, 0.5)])
    uv, _ = project(camera, corners)
    (x0, y0), (x1, y1) = uv.min(axis=0), uv.max(axis=0)
    ys, xs = np.nonzero(render.mask)
    assert abs(xs.min() - x0) <= 1 and abs(xs.max() - x1) <= 1
    assert abs(ys.min() - y0) <= 1 and abs(ys.max() - y1) <= 1
    assert render.depth[120, 160] == pytest.approx(4.5, rel=1e-4)
    r, g, b = render.color[120, 160].astype(int)
    assert abs(r - b) < 40  # front faces are grey, not orange

    inside = look_at(
        "i", (0, 0, 0), (0, 0, 1), (0, -1, 0), width=64, height=48, vertical_fov_deg=40
    )
    r, g, b = renderer.render_mesh(inside).color[24, 32].astype(int)
    assert r > b + 60  # seen from inside, back faces show orange


def test_renders_at_any_scale_line_up(renderer: Renderer) -> None:
    camera = look_at(
        "c", (0, 0, -5), (0, 0, 0), (0, -1, 0), width=400, height=300, vertical_fov_deg=40
    )
    renderer.set_mesh(_cube(0.5, (0.3, 0.0, 0.0)))

    full = renderer.render_mesh(camera).mask
    half = renderer.render_mesh(camera, scale=0.5).mask

    assert half.shape == (150, 200)
    downsampled = full.reshape(150, 2, 200, 2).mean(axis=(1, 3)) > 0.5
    assert (downsampled != half).mean() < 0.01


def test_geometry_outside_the_clip_box_is_not_drawn(renderer: Renderer) -> None:
    camera = look_at(
        "c", (0, 0, -5), (0, 0, 0), (0, -1, 0), width=320, height=240, vertical_fov_deg=40
    )
    renderer.set_mesh(_cube(0.5, (0.0, 0.0, 0.0)))
    renderer.set_points(PointCloud(np.array([[0.4, 0.0, -1.0], [-0.4, 0.0, -1.0]])))
    # Rotated 90 degrees about z, keeping only x < 0 of the world.
    clip = ClipBox(
        centre=(-1.0, 0.0, 0.0), axes=((0, 1, 0), (-1, 0, 0), (0, 0, 1)), half_extents=(2, 1, 2)
    )

    whole = renderer.render_mesh(camera).mask
    half = renderer.render_mesh(camera, clip=clip).mask
    points = renderer.render_points(camera, point_size=3, clip=clip).mask

    xs = np.nonzero(half)[1]
    assert half.sum() == pytest.approx(whole.sum() / 2, rel=0.05)
    assert xs.max() <= 160  # world -x is image left for this camera
    assert points.any() and np.nonzero(points)[1].max() < 160


def test_only_the_two_latest_framebuffer_sizes_are_kept(renderer: Renderer) -> None:
    camera = look_at(
        "c", (0, 0, -5), (0, 0, 0), (0, -1, 0), width=400, height=300, vertical_fov_deg=40
    )
    renderer.set_mesh(_cube(0.5, (0.0, 0.0, 0.0)))

    for scale in (1.0, 0.5, 0.25, 0.5):
        assert renderer.render_mesh(camera, scale=scale).mask.any()

    assert list(renderer._framebuffers) == [(100, 75), (200, 150)]


def test_rendering_requires_geometry() -> None:
    with Renderer() as fresh:
        camera = look_at(
            "c", (0, 0, -5), (0, 0, 0), (0, -1, 0), width=8, height=8, vertical_fov_deg=40
        )
        with pytest.raises(RuntimeError, match="set_mesh"):
            fresh.render_mesh(camera)
        with pytest.raises(RuntimeError, match="set_points"):
            fresh.render_points(camera)


def test_fixed_view_sheet_on_the_gpu(tmp_path: Path, renderer: Renderer) -> None:
    from reconstruct_anything.evaluation.views import ViewFrame, render_view_sheet
    from reconstruct_anything.job import Job

    data = tmp_path / "capture"
    data.mkdir()
    job = Job.create(tmp_path / "jobs", prompt="p", data_path=data)
    frame = ViewFrame(
        centre=(0.0, 0.0, 0.5),
        axes=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        half_extents=(0.5, 0.5, 0.5),
        source="object_frame",
    )
    rng = np.random.default_rng(0)
    points = PointCloud(rng.uniform(-0.5, 0.5, (5000, 3)) + (0, 0, 0.5))

    sheet = render_view_sheet(job, renderer, frame, mesh=_cube(0.5, (0.0, 0.0, 0.5)), points=points)

    assert all(0 < t.coverage < 0.9 for t in sheet.tiles)
    assert sheet.sample.path.is_file()
