from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from raster import RasterRenderer, rasterise
from synthetic_scene import SyntheticScene, synthetic_scene
from synthetic_solve import Solve, portrait

from reconstruct_anything.alicevision import OBJ_TO_SFM, Mesh
from reconstruct_anything.capture.masking import create_mask_set
from reconstruct_anything.evaluation.outputs import RunOutputs, read_run_mesh
from reconstruct_anything.evaluation.reprojection import (
    Reprojection,
    ReprojectionError,
    ReprojectionParams,
    coverage,
    reproject,
    score_cameras,
    silhouette_score,
    spread_cameras,
)
from reconstruct_anything.job import BudgetLimits, Job
from reconstruct_anything.render.cameras import Camera, load_cameras, look_at, project
from reconstruct_anything.render.renderer import ClipBox, Render

# --- a mesh of the synthetic scene ----------------------------------------------------------

_BOX_FACES = np.array(
    [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1]]
    + [[2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
)


def _box(scene: SyntheticScene, u: tuple, v: tuple, h: tuple) -> Mesh:
    corners = np.array([(cu, cv, ch) for cu in u for cv in v for ch in h], dtype=float)
    return Mesh(scene.at(corners[:, 0], corners[:, 1], corners[:, 2]), _BOX_FACES)


def _join(*meshes: Mesh) -> Mesh:
    vertices, faces, offset = [], [], 0
    for m in meshes:
        vertices.append(m.vertices)
        faces.append(np.asarray(m.faces) + offset)
        offset += len(m.vertices)
    return Mesh(np.vstack(vertices), np.vstack(faces))


LEG = 0.025


def _legs(scene: SyntheticScene) -> list[Mesh]:
    hu, hv = scene.body_half
    return [
        _box(
            scene,
            (su * (hu - 0.04) - LEG, su * (hu - 0.04) + LEG),
            (sv * (hv - 0.04) - LEG, sv * (hv - 0.04) + LEG),
            (0.0, scene.leg_length),
        )
        for su in (-1, 1)
        for sv in (-1, 1)
    ]


def _body(scene: SyntheticScene) -> Mesh:
    hu, hv = scene.body_half
    return _box(scene, (-hu, hu), (-hv, hv), (scene.leg_length, scene.body_top))


def _neighbour(scene: SyntheticScene) -> Mesh:
    start = scene.body_half[1] + 0.25
    return _box(scene, (-0.3, 0.3), (start, start + 0.8), (0.0, 0.8))


def _top_camera(scene: SyntheticScene, width: int = 640, height: int = 480) -> Camera:
    centre = scene.body_centre
    eye = centre + scene.up * scene.scale * 2.0
    return look_at("99", eye, centre, scene.a, width=width, height=height, vertical_fov_deg=50)


def _sees(camera: Camera, part: Mesh, rest: Mesh, scale: float = 1.0) -> bool:
    """Whether any of `part` is drawn in front of `rest` (or where `rest` is not)."""
    p, r = rasterise(part, camera, scale), rasterise(rest, camera, scale)
    visible = p.mask & (~r.mask | (p.depth < r.depth))
    return bool(visible.any())


@pytest.fixture(scope="module")
def scene() -> SyntheticScene:
    return synthetic_scene(neighbour=True, cameras=8)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    data = tmp_path / "capture"
    data.mkdir()
    return Job.create(
        tmp_path / "jobs", prompt="p", data_path=data, limits=BudgetLimits(image_budget=5)
    )


# --- scores ---------------------------------------------------------------------------------


def test_silhouette_scores_are_iou_missing_share_and_extra_share() -> None:
    mask = np.zeros((10, 10), bool)
    model = np.zeros((10, 10), bool)
    mask[0:4, :] = True  # 40 pixels
    model[2:6, :] = True  # 40 pixels, 20 shared

    score = silhouette_score(mask, model)

    assert score is not None
    assert score.agreement == pytest.approx(20 / 60)
    assert score.missing == pytest.approx(0.5)
    assert score.extra == pytest.approx(0.5)
    assert (score.mask_share, score.model_share) == (0.4, 0.4)
    assert silhouette_score(np.zeros((3, 3), bool), np.ones((3, 3), bool)) is None
    assert silhouette_score(mask, np.zeros_like(model)).extra == 0.0  # type: ignore[union-attr]
    with pytest.raises(ValueError, match="differ in size"):
        silhouette_score(mask, model[:5])


def test_coverage_is_the_share_of_each_coarse_pixel_covered() -> None:
    mask = np.zeros((4, 8), bool)
    mask[0:2, 0:2] = True  # a full cell
    mask[0:2, 2:4] = [[True, True], [True, False]]  # three quarters
    mask[0, 4] = True  # one quarter

    small = coverage(mask, (4, 2))

    assert small.shape == (2, 4)
    assert small.tolist() == [[1.0, 0.75, 0.25, 0.0], [0.0, 0.0, 0.0, 0.0]]
    assert coverage(mask, (8, 4)).tolist() == mask.astype(float).tolist()


def test_soft_scores_keep_the_area_of_partly_covered_pixels() -> None:
    mask = np.array([[1.0, 0.25]])
    model = np.array([[1.0, 0.0]])

    score = silhouette_score(mask, model)

    assert score is not None
    assert score.missing == pytest.approx(0.25 / 1.25)
    assert score.agreement == pytest.approx(1 / 1.25)
    assert score.extra == 0.0


# --- spec test 8 ----------------------------------------------------------------------------


@pytest.mark.parametrize("orientation", ["landscape", "portrait"])
def test_removing_a_leg_raises_missing_only_for_the_cameras_that_see_it(
    scene: SyntheticScene, orientation: str
) -> None:
    legs = _legs(scene)
    full = _join(_body(scene), *legs)
    without = _join(_body(scene), *legs[:3])
    cameras = (*scene.cameras, _top_camera(scene))
    if orientation == "portrait":
        cameras = tuple(portrait(c) for c in cameras)
    photo_masks = {c.name: rasterise(full, c).mask for c in cameras}
    params = ReprojectionParams(max_side=320)

    def score(mesh: Mesh) -> dict[str, float]:
        renderer = RasterRenderer()
        renderer.set_mesh(mesh)
        scores = score_cameras(renderer, cameras, (), lambda c: photo_masks[c.name], params)
        return {s.view_id: s.score.missing for s in scores if s.score is not None}

    before, after = score(full), score(without)

    assert len(before) == len(after) == len(cameras)
    # Only edge pixels differ between full-size masks and the half-scale render.
    assert max(before.values()) < 0.03
    sees = {c.name: _sees(c, legs[3], without, scale=0.5) for c in cameras}
    assert not sees["99"] and sum(sees.values()) >= 3
    for camera in cameras:
        rise = after[camera.name] - before[camera.name]
        assert (rise > 1e-3) == sees[camera.name], camera.name
        assert rise >= 0


def test_cameras_are_scored_at_reduced_scale_against_downsampled_full_size_masks(
    scene: SyntheticScene,
) -> None:
    # A 12 MP portrait photo with an off-centre principal point.
    base = _top_camera(scene, width=4000, height=3000)
    camera = portrait(base, offset=(140.0, -90.0))
    mesh = _join(_body(scene), *_legs(scene))
    mask = rasterise(mesh, camera, scale=0.25).mask
    full_mask = np.repeat(np.repeat(mask, 4, axis=0), 4, axis=1)
    assert full_mask.shape == (4000, 3000)
    renderer = RasterRenderer()
    renderer.set_mesh(mesh)

    (result,) = score_cameras(
        renderer, (camera,), (), lambda c: full_mask, ReprojectionParams(max_side=640)
    )

    # Rendered finer than the scoring grid by the supersample factor.
    assert renderer.calls[0][1] == pytest.approx(3 * 640 / 4000)
    assert result.score is not None
    assert result.score.agreement > 0.97 and result.score.missing < 0.02


def test_a_mask_of_the_wrong_size_or_absent_or_empty_leaves_only_that_camera_unscored(
    scene: SyntheticScene,
) -> None:
    camera = scene.cameras[0]
    renderer = RasterRenderer()
    renderer.set_mesh(_body(scene))
    params = ReprojectionParams(max_side=160)

    (wrong,) = score_cameras(renderer, (camera,), (), lambda c: np.ones((10, 10), bool), params)
    (absent,) = score_cameras(renderer, (camera,), (), lambda c: None, params)
    empty_mask = np.zeros((camera.height, camera.width), bool)
    (empty,) = score_cameras(renderer, (camera,), (), lambda c: empty_mask, params)

    assert wrong.score is None and "mask is 10x10" in (wrong.unscored or "")
    assert absent.score is None and "no mask" in (absent.unscored or "")
    assert empty.score is None and "empty" in (empty.unscored or "")
    assert absent.model_share > 0


# --- the sample -----------------------------------------------------------------------------


def test_spread_cameras_cover_the_viewing_directions_whatever_their_order(
    scene: SyntheticScene,
) -> None:
    centre = scene.body_centre
    picked = spread_cameras(scene.cameras, centre, 4)
    reordered = spread_cameras(tuple(reversed(scene.cameras)), centre, 4)

    assert picked == reordered and len(set(picked)) == 4
    # Eight cameras in a ring: four spread ones are every other camera.
    assert sorted(int(v) for v in picked) == [0, 2, 4, 6]
    assert spread_cameras(scene.cameras, centre, 20) == spread_cameras(scene.cameras, centre, 8)
    assert spread_cameras(scene.cameras, centre, 0) == ()


# --- through the Job, with a mask set -------------------------------------------------------


@pytest.fixture(params=["landscape", "portrait"])
def solve(tmp_path: Path, scene: SyntheticScene, request: pytest.FixtureRequest) -> Solve:
    return Solve(scene, tmp_path, request.param)


def _run(job: Job, solve: Solve, mesh: Mesh, **kwargs) -> Reprojection:
    params = ReprojectionParams(max_side=320)
    return reproject(job, RasterRenderer(), mesh, solve.sfm_json, params=params, **kwargs)


def test_a_mask_set_scores_every_camera_against_its_target_and_names_it(
    job: Job, solve: Solve, scene: SyntheticScene
) -> None:
    frame = solve.record(job)
    mask_set = create_mask_set(
        job, "instrument", frame_version=frame.version, sfm_json=solve.sfm_json, reason="t"
    )
    legs = _legs(scene)
    full = _join(_body(scene), *legs, _neighbour(scene))

    report = _run(job, solve, full, mask_set=mask_set.version, experiment=3)

    assert report.scored and report.targets == ("object",)
    assert report.mask_set is not None
    assert (report.mask_set.name, report.mask_set.digest) == ("instrument", mask_set.digest)
    assert report.mask_set.targets == ("object",)
    assert set(report.scores) == {c.name for c in load_cameras(solve.sfm_json)}
    for score in report.scores.values():
        assert 0 < score.agreement <= 1 and 0 <= score.missing < 1
    # Spread first, then the worst two of the rest.
    reasons = [p.reason for p in report.picks]
    assert reasons == ["spread"] * 4 + ["worst"] * 2
    spread = {p.view_id for p in report.picks[:4]}
    rest = {v: s.missing for v, s in report.scores.items() if v not in spread}
    worst = sorted(rest, key=lambda v: -rest[v])[:2]
    assert [p.view_id for p in report.picks[4:]] == worst

    sample = report.sample
    assert sample is not None and sample.images_used == 1
    assert sample.images == tuple(p.view_id for p in report.picks)
    with Image.open(sample.path) as img:
        assert max(img.size) <= 1568
    entry = job.ledger.entries()[-1]
    assert entry.details["images"] == 1 and entry.details["experiment"] == 3
    assert entry.details["scored"] is True
    assert entry.details["mask_set"]["name"] == "instrument"
    assert entry.details["mask_set"]["digest"] == mask_set.digest
    assert entry.details["targets"] == ["object"]
    assert [p["reason"] for p in entry.details["picks"]] == reasons


def _write_obj(path: Path, mesh: Mesh, flip: np.ndarray) -> None:
    lines = [f"v {x} {y} {z}" for x, y, z in mesh.vertices * flip]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.faces]
    path.write_text("\n".join(lines) + "\n")


def test_openmvs_and_meshroom_meshes_reproject_alike(
    job: Job, solve: Solve, scene: SyntheticScene, tmp_path: Path
) -> None:
    # Task 32: OpenMVS writes its OBJ in the SfM frame, Meshroom flipped; read through the run's
    # outputs, both reproject to the same scores.
    frame = solve.record(job)
    mask_set = create_mask_set(
        job, "instrument", frame_version=frame.version, sfm_json=solve.sfm_json, reason="t"
    )
    mesh = _join(_body(scene), *_legs(scene))
    _write_obj(tmp_path / "refined.obj", mesh, np.ones(3))
    _write_obj(tmp_path / "mesh.obj", mesh, OBJ_TO_SFM)
    openmvs = read_run_mesh(RunOutputs(mesh=tmp_path / "refined.obj", engine="openmvs"))
    meshroom = read_run_mesh(RunOutputs(mesh=tmp_path / "mesh.obj"))

    scores = [
        _run(job, solve, m, mask_set=mask_set.version, sample=False).scores
        for m in (openmvs, meshroom)
    ]

    assert openmvs.vertices == pytest.approx(mesh.vertices)
    assert scores[0] == scores[1]
    assert all(s.agreement > 0 for s in scores[0].values())


def test_with_a_mask_set_a_removed_leg_shows_only_where_it_was_seen_and_others_do_not_count(
    job: Job, solve: Solve, scene: SyntheticScene
) -> None:
    frame = solve.record(job)
    mask_set = create_mask_set(
        job, "coarse", frame_version=frame.version, sfm_json=solve.sfm_json, reason="t"
    )
    legs = _legs(scene)
    kwargs = {"mask_set": mask_set.version, "sample": False}

    full = _run(job, solve, _join(_body(scene), *legs, _neighbour(scene)), **kwargs)
    alone = _run(job, solve, _join(_body(scene), *legs), **kwargs)
    without = _run(job, solve, _join(_body(scene), *legs[:3], _neighbour(scene)), **kwargs)

    # The neighbour is outside the target box: it changes nothing.
    assert alone.scores == full.scores
    rest = _join(_body(scene), *legs[:3])
    seen = 0
    for camera in load_cameras(solve.sfm_json):
        rise = without.scores[camera.name].missing - full.scores[camera.name].missing
        sees = _sees(camera, legs[3], rest, scale=320 / max(camera.width, camera.height))
        assert (rise > 1e-4) == sees, camera.name
        seen += sees
    assert 0 < seen


def test_a_neighbour_target_is_scored_against_the_neighbour_alone(
    job: Job, solve: Solve, scene: SyntheticScene
) -> None:
    frame = solve.record(job)
    assert 1 in [n.id for n in frame.neighbours]
    mask_set = create_mask_set(
        job,
        "neighbour",
        frame_version=frame.version,
        sfm_json=solve.sfm_json,
        targets=(1,),
        reason="t",
    )
    legs = _legs(scene)
    kwargs = {"mask_set": mask_set.version, "sample": False}

    full = _run(job, solve, _join(_body(scene), *legs, _neighbour(scene)), **kwargs)
    legless = _run(job, solve, _join(_body(scene), _neighbour(scene)), **kwargs)
    gone = _run(job, solve, _join(_body(scene), *legs), **kwargs)

    assert full.targets == ("neighbour 1",) and full.mask_set is not None
    assert full.mask_set.targets == (1,)
    assert legless.scores == full.scores
    for view_id, score in gone.scores.items():
        assert score.missing == 1.0 and score.missing > full.scores[view_id].missing


def test_without_masks_there_are_overlays_only_and_the_report_says_so(
    job: Job, solve: Solve, scene: SyntheticScene
) -> None:
    frame = solve.record(job)
    mesh = _join(_body(scene), *_legs(scene), _neighbour(scene))

    report = _run(job, solve, mesh, frame_version=frame.version)
    unclipped = _run(job, solve, mesh, sample=False)

    assert not report.scored and report.mask_set is None and report.scores == {}
    assert "overlays only" in report.note
    assert report.targets == ("object",) and unclipped.targets == ()
    assert [p.reason for p in report.picks] == ["spread"] * 6
    assert all(c.model_share > 0 for c in report.cameras)
    # The frame clip leaves the neighbour out.
    shares = {c.view_id: c.model_share for c in unclipped.cameras}
    assert any(c.model_share < shares[c.view_id] for c in report.cameras)
    entry = job.ledger.entries()[-1]
    assert entry.details["scored"] is False and entry.details["mask_set"] is None
    assert "overlays only" in entry.details["note"]
    assert report.sample is not None and report.sample.images_used == 1


def test_masks_and_frames_from_another_solve_are_refused(
    job: Job, solve: Solve, scene: SyntheticScene, tmp_path: Path
) -> None:
    frame = solve.record(job)
    mask_set = create_mask_set(
        job, "coarse", frame_version=frame.version, sfm_json=solve.sfm_json, reason="t"
    )
    other = Solve(synthetic_scene(neighbour=True, cameras=8, seed=1), tmp_path / "other")
    mesh = _body(scene)

    with pytest.raises(ReprojectionError, match="another SfM output"):
        reproject(job, RasterRenderer(), mesh, other.sfm_json, mask_set=mask_set.version)
    with pytest.raises(ReprojectionError, match="another SfM output"):
        reproject(job, RasterRenderer(), mesh, other.sfm_json, frame_version=frame.version)
    with pytest.raises(ReprojectionError, match="object frame 1, not 2"):
        _run(job, solve, mesh, mask_set=mask_set.version, frame_version=2)


@pytest.mark.gpu
def test_the_gpu_renderer_scores_like_the_reference_raster(scene: SyntheticScene) -> None:
    from reconstruct_anything.render.renderer import ClipBox, Renderer

    legs = _legs(scene)
    mesh = _join(_body(scene), *legs, _neighbour(scene))
    cameras = (*scene.cameras[:3], portrait(scene.cameras[3]))
    hu, hv = scene.body_half
    clip = ClipBox(
        centre=tuple(scene.at(np.zeros(1), np.zeros(1), np.array([scene.body_top / 2]))[0]),
        axes=(tuple(scene.a), tuple(scene.b), tuple(scene.up)),
        half_extents=(
            hu * scene.scale * 1.1,
            hv * scene.scale * 1.1,
            scene.body_top * 0.55 * scene.scale,
        ),
    )
    masks = {c.name: rasterise(_join(_body(scene), *legs), c).mask for c in cameras}
    params = ReprojectionParams(max_side=320)
    reference = RasterRenderer()
    reference.set_mesh(mesh)
    expected = score_cameras(reference, cameras, (clip,), lambda c: masks[c.name], params)

    with Renderer() as renderer:
        renderer.set_mesh(mesh)
        actual = score_cameras(renderer, cameras, (clip,), lambda c: masks[c.name], params)

    for want, got in zip(expected, actual, strict=True):
        assert want.score is not None and got.score is not None
        assert got.score.agreement == pytest.approx(want.score.agreement, abs=0.02)
        assert got.score.missing == pytest.approx(want.score.missing, abs=0.02)


# --- analytic checks, independent of the code under test -----------------------------------


def _plate_box() -> Mesh:
    """A box facing the camera: x in [-0.5, 0.5], y in [-0.25, 0.75], z in [5, 6]."""
    corners = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.25, 0.75) for z in (5.0, 6.0)])
    return Mesh(corners, _BOX_FACES)


# A portrait camera with an off-centre principal point at the origin looking along +z, and the
# same camera rolled a quarter turn (stored landscape). f = 500 and the front face is at z = 5,
# so by hand: u = cx + 100 x, v = cy + 100 y.
_UPRIGHT = Camera(
    name="1",
    width=480,
    height=640,
    rotation=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    centre=(0, 0, 0),
    fx=500,
    fy=500,
    cx=269.5,
    cy=299.5,
)
# Rolled: x_cam = y, y_cam = -x, so u = cx + 100 y and v = cy - 100 x.
_ROLLED = Camera(
    name="2",
    width=640,
    height=480,
    rotation=((0, 1, 0), (-1, 0, 0), (0, 0, 1)),
    centre=(0, 0, 0),
    fx=500,
    fy=500,
    cx=339.75,
    cy=219.5,
)
# Hand-computed silhouette bounds (the front face; the back face projects inside it):
# upright u in [219.5, 319.5], v in [274.5, 374.5]; rolled u in [314.75, 414.75], v in
# [169.5, 269.5]. Pixel centres are at integers, so the covered pixels are inclusive ranges; a
# half-scale pixel c samples u = 2c + 0.5.
_EXPECTED = {
    "1": {
        "u": (219.5, 319.5),
        "v": (274.5, 374.5),
        "cols": (220, 319),
        "rows": (275, 374),
        "half_cols": (110, 159),
    },
    "2": {
        "u": (314.75, 414.75),
        "v": (169.5, 269.5),
        "cols": (315, 414),
        "rows": (170, 269),
        "half_cols": (158, 207),
    },
}


@pytest.mark.parametrize("camera", [_UPRIGHT, _ROLLED], ids=["portrait", "rolled"])
def test_a_box_lands_on_hand_computed_pixels_in_projection_raster_and_scores(
    camera: Camera,
) -> None:
    want = _EXPECTED[camera.name]
    uv, z = project(camera, _plate_box().vertices)
    front = uv[z == 5.0]
    assert front[:, 0].min() == pytest.approx(want["u"][0])
    assert front[:, 0].max() == pytest.approx(want["u"][1])
    assert front[:, 1].min() == pytest.approx(want["v"][0])
    assert front[:, 1].max() == pytest.approx(want["v"][1])

    drawn = rasterise(_plate_box(), camera).mask
    rows, cols = np.nonzero(drawn)
    assert (cols.min(), cols.max()) == want["cols"]
    assert (rows.min(), rows.max()) == want["rows"]
    assert drawn.sum() == 100 * 100
    half = rasterise(_plate_box(), camera, scale=0.5).mask
    rows, cols = np.nonzero(half)
    assert (cols.min(), cols.max()) == want["half_cols"]

    mask = np.zeros((camera.height, camera.width), bool)
    (c0, c1), (r0, r1) = want["cols"], want["rows"]
    mask[r0 : r1 + 1, c0 : c1 + 1] = True
    renderer = RasterRenderer()
    renderer.set_mesh(_plate_box())
    (exact,) = score_cameras(renderer, (camera,), (), lambda c: mask, ReprojectionParams())
    cut = mask.copy()
    cut[r0 : r1 + 1, c1 + 1 : c1 + 21] = True  # 20 columns the model does not have
    (short,) = score_cameras(renderer, (camera,), (), lambda c: cut, ReprojectionParams())
    assert exact.score is not None and short.score is not None
    # The rolled camera's edge columns are a quarter off the pixel grid: coverage there is
    # partial on the model side only.
    assert exact.score.agreement > 0.99 and exact.score.missing < 0.01
    assert short.score.missing == pytest.approx(20 / 120, abs=0.01)
    assert short.score.agreement == pytest.approx(100 / 120, abs=0.01)


class _RectRenderer:
    """Draws a fixed full-resolution pixel rectangle at any scale, sampling pixel centres as the
    GPU renderer does."""

    def __init__(self, cols: tuple[float, float], rows: tuple[float, float]) -> None:
        self.cols, self.rows = cols, rows

    def set_mesh(self, mesh: Mesh) -> None:
        pass

    def render_mesh(
        self, camera: Camera, *, scale: float = 1.0, clip: ClipBox | None = None
    ) -> Render:
        w, h = camera.scaled_size(scale)
        u = (np.arange(w) + 0.5) * camera.width / w - 0.5
        v = (np.arange(h) + 0.5) * camera.height / h - 0.5
        inside = ((v >= self.rows[0]) & (v <= self.rows[1]))[:, None] & (
            (u >= self.cols[0]) & (u <= self.cols[1])
        )[None, :]
        return Render(np.zeros((h, w, 3), np.uint8), inside.astype(np.float32))


def test_a_thin_part_missing_from_the_model_is_scored_by_its_area() -> None:
    # 3000x4000 portrait photo scored at 480x640 (6.25 photo pixels per scoring pixel): a leg
    # two photo pixels wide covers under a third of any scoring pixel.
    camera = _UPRIGHT.model_copy(update={"width": 3000, "height": 4000, "cx": 1600, "cy": 1900})
    mask = np.zeros((4000, 3000), bool)
    mask[1000:1600, 1000:2000] = True  # the body, 600 000 pixels
    mask[1600:3600, 1500:1502] = True  # the leg, 4 000 pixels
    renderer = _RectRenderer(cols=(999.5, 1999.5), rows=(999.5, 1599.5))

    (result,) = score_cameras(renderer, (camera,), (), lambda c: mask, ReprojectionParams())

    assert result.score is not None
    assert result.score.missing == pytest.approx(4000 / 604000, rel=0.1)


# --- the floor and other objects -----------------------------------------------------------


def _floor(scene: SyntheticScene) -> Mesh:
    return _box(scene, (-2.0, 2.0), (-2.0, 2.0), (-0.004, 0.0))


def test_the_floor_under_a_missing_leg_does_not_fill_it_in(
    job: Job, solve: Solve, scene: SyntheticScene
) -> None:
    frame = solve.record(job)
    mask_set = create_mask_set(
        job, "coarse", frame_version=frame.version, sfm_json=solve.sfm_json, reason="t"
    )
    legs = _legs(scene)
    kwargs = {"mask_set": mask_set.version, "sample": False}
    floor = _floor(scene)

    bare = _run(job, solve, _join(_body(scene), *legs), **kwargs)
    full = _run(job, solve, _join(floor, _body(scene), *legs, _neighbour(scene)), **kwargs)
    without = _run(job, solve, _join(floor, _body(scene), *legs[:3], _neighbour(scene)), **kwargs)

    # The floor is cut away in every camera; legs stand on it.
    assert full.scores == bare.scores
    rest = _join(_body(scene), *legs[:3])
    seen = 0
    for camera in load_cameras(solve.sfm_json):
        rise = without.scores[camera.name].missing - full.scores[camera.name].missing
        sees = _sees(camera, legs[3], rest, scale=320 / max(camera.width, camera.height))
        assert (rise > 1e-4) == sees, camera.name
        seen += sees
    assert seen >= 2


def test_clip_boxes_stop_at_the_floor_band_and_at_a_neighbour_they_are_apart_from(
    job: Job, solve: Solve
) -> None:
    from reconstruct_anything.alicevision import read_sfm_json
    from reconstruct_anything.evaluation.reprojection import target_clips

    frame = solve.record(job)
    landmarks = read_sfm_json(solve.sfm_json).landmarks
    axes = np.array(frame.axes)
    floor_top = float(np.array(frame.floor.point) @ axes[2]) + frame.floor.band

    clips = target_clips(frame, landmarks, ("object",), padding=0.5)

    (box,) = clips.boxes
    centre = np.array(box.centre) @ axes.T
    assert centre[2] - box.half_extents[2] == pytest.approx(floor_top)
    neighbour = next(n for n in frame.neighbours if n.id == 1)
    high = centre + np.array(box.half_extents)
    low = centre - np.array(box.half_extents)
    # Grown by half its size, the box would reach into the neighbour; it stops at its near face.
    frame_centre = np.array(frame.centre) @ axes.T
    grown = 1.5 * np.array(frame.half_extents)
    assert np.all(frame_centre + grown > np.array(neighbour.low))
    assert np.all(frame_centre - grown < np.array(neighbour.high))
    assert np.any(high <= np.array(neighbour.low) + 1e-9) or np.any(
        low >= np.array(neighbour.high) - 1e-9
    )
    assert clips.labels == ("object",)


def test_a_neighbour_overlapping_the_target_is_noted_in_the_evidence(
    job: Job, tmp_path: Path
) -> None:
    overhang = Solve(synthetic_scene(neighbour=True, cameras=8, neighbour_gap=-0.3), tmp_path)
    frame = overhang.record(job)
    if not frame.neighbours:
        pytest.skip("the overlapping neighbour was merged into the object")
    mask_set = create_mask_set(
        job, "coarse", frame_version=frame.version, sfm_json=overhang.sfm_json, reason="t"
    )
    scene = overhang.scene

    report = reproject(
        job,
        RasterRenderer(),
        _join(_body(scene), *_legs(scene)),
        overhang.sfm_json,
        mask_set=mask_set.version,
        params=ReprojectionParams(max_side=160, supersample=1),
        sample=False,
    )

    assert report.clip_notes and "overlaps the object's box" in report.clip_notes[0]
    assert "counts as model" in report.note


# --- robustness and the sample -------------------------------------------------------------


def test_a_photo_of_the_wrong_size_gets_a_stand_in_tile_and_a_note(
    job: Job, solve: Solve, scene: SyntheticScene
) -> None:
    frame = solve.record(job)
    mask_set = create_mask_set(
        job, "coarse", frame_version=frame.version, sfm_json=solve.sfm_json, reason="t"
    )
    for photo in sorted((solve.sfm_json.parents[3] / "photos").iterdir()):
        Image.new("RGB", (32, 32)).save(photo)

    report = _run(job, solve, _join(_body(scene), *_legs(scene)), mask_set=mask_set.version)

    assert report.sample is not None and len(report.scores) == len(solve.cameras)
    problems = job.ledger.entries()[-1].details["photo_problems"]
    assert set(problems) == set(report.sample.images)
    assert all("photo is 32x32" in p for p in problems.values())


def test_every_pick_records_its_scores_in_the_ledger(
    job: Job, solve: Solve, scene: SyntheticScene
) -> None:
    frame = solve.record(job)
    mask_set = create_mask_set(
        job, "coarse", frame_version=frame.version, sfm_json=solve.sfm_json, reason="t"
    )

    report = _run(job, solve, _join(_body(scene), *_legs(scene)), mask_set=mask_set.version)

    picks = job.ledger.entries()[-1].details["picks"]
    for pick in picks:
        score = report.scores[pick["view_id"]]
        assert pick["missing"] == pytest.approx(score.missing)
        assert pick["agreement"] == pytest.approx(score.agreement)
        assert pick["unscored"] is None


def test_with_no_camera_scored_the_sample_is_all_spread(scene: SyntheticScene) -> None:
    from reconstruct_anything.evaluation.object_frame import SfmIdentity
    from reconstruct_anything.evaluation.reprojection import (
        CameraScore,
        MaskSetRef,
        choose_sample,
    )

    report = Reprojection(
        sfm=SfmIdentity(node=None, sha256="0" * 64),
        mask_set=MaskSetRef(
            version=1,
            name="m",
            digest="d",
            method="projection",
            frame_version=1,
            targets=("object",),
        ),
        targets=("object",),
        scored=True,
        note="",
        params=ReprojectionParams(),
        cameras=tuple(
            CameraScore(view_id=c.name, image=None, model_share=0.1, unscored="its mask is empty")
            for c in scene.cameras
        ),
    )

    picks = choose_sample(report, scene.cameras, scene.body_centre)

    assert [p.reason for p in picks] == ["spread"] * 6


def test_without_a_frame_the_spread_is_about_where_the_cameras_look(
    scene: SyntheticScene,
) -> None:
    from reconstruct_anything.evaluation.reprojection import view_centre

    # A room-sized mesh off to one side: its bounding box centre is nowhere near the object.
    room = _box(scene, (-1.0, 9.0), (-1.0, 9.0), (0.0, 3.0))

    centre = view_centre(scene.cameras, room)

    target = scene.at(np.zeros(1), np.zeros(1), np.array([scene.body_top]))[0]
    assert np.linalg.norm(centre - target) < 0.05 * scene.scale * 1.6
    assert sorted(int(v) for v in spread_cameras(scene.cameras, centre, 4)) == [0, 2, 4, 6]
