from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from raster import RasterRenderer, rasterise
from synthetic_scene import SyntheticScene, synthetic_scene
from synthetic_solve import Solve, portrait

from reconstruct_anything.alicevision import Mesh
from reconstruct_anything.capture.masking import create_mask_set
from reconstruct_anything.evaluation.reprojection import (
    Reprojection,
    ReprojectionError,
    ReprojectionParams,
    downsample_mask,
    reproject,
    score_cameras,
    silhouette_score,
    spread_cameras,
)
from reconstruct_anything.job import BudgetLimits, Job
from reconstruct_anything.render.cameras import Camera, load_cameras, look_at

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


def test_masks_are_downsampled_by_area() -> None:
    mask = np.zeros((4, 8), bool)
    mask[0:2, 0:2] = True  # a full cell
    mask[0:2, 2:4] = [[True, True], [True, False]]  # three quarters
    mask[0, 4] = True  # one quarter

    small = downsample_mask(mask, (4, 2))

    assert small.shape == (2, 4)
    assert small.tolist() == [[True, True, False, False], [False, False, False, False]]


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

    assert renderer.calls[0][1] == pytest.approx(640 / 4000)
    assert result.score is not None
    assert result.score.agreement > 0.97 and result.score.missing < 0.02


def test_a_mask_of_the_wrong_size_or_absent_or_empty(scene: SyntheticScene) -> None:
    camera = scene.cameras[0]
    renderer = RasterRenderer()
    renderer.set_mesh(_body(scene))
    params = ReprojectionParams(max_side=160)

    with pytest.raises(ReprojectionError, match="mask is 10x10"):
        score_cameras(renderer, (camera,), (), lambda c: np.ones((10, 10), bool), params)
    (absent,) = score_cameras(renderer, (camera,), (), lambda c: None, params)
    empty_mask = np.zeros((camera.height, camera.width), bool)
    (empty,) = score_cameras(renderer, (camera,), (), lambda c: empty_mask, params)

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
