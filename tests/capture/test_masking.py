import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from synthetic_scene import SyntheticScene, synthetic_scene

from reconstruct_anything.capture.masking import (
    MASK_EXTENSION,
    MASK_SETS,
    MaskingError,
    MaskParams,
    _polygon_mask,
    box_outline,
    create_mask_set,
    mask_set_spot_check,
    mask_view,
    points_mask,
    prompt_for,
    read_mask,
    spot_check_views,
    target_regions,
)
from reconstruct_anything.capture.segmenter import (
    SAM_MODELS,
    DeviceGrant,
    GpuUnavailableError,
    SamSegmenter,
    SegmenterChoice,
    SegmenterInfo,
    SegmenterPrompt,
    segmenter_device,
)
from reconstruct_anything.engine.catalogue import load_catalogue
from reconstruct_anything.engine.pipeline_config import mask_set_problem
from reconstruct_anything.evaluation.object_frame import (
    CameraRays,
    ObjectFrame,
    SfmIdentity,
    derive_object_frame,
    record_object_frame,
)
from reconstruct_anything.experiments._procs import try_run_lock
from reconstruct_anything.experiments.cost_model import MIB, GpuMemory, VramProbeError
from reconstruct_anything.job import BudgetLimits, Job
from reconstruct_anything.render.cameras import Camera, load_cameras, project

# --- a synthetic solve on disk --------------------------------------------------------------

SENSOR_MM = (36.0, 27.0)


def _s(value: float) -> str:
    return repr(float(value))


def write_sfm(path: Path, cameras: Sequence[Camera], points: np.ndarray, images: Path) -> None:
    """An AliceVision SfM JSON of pinhole cameras (one shared intrinsic) and their photos."""
    images.mkdir(parents=True, exist_ok=True)
    first = cameras[0]
    views, poses = [], []
    for k, cam in enumerate(cameras):
        image = images / f"img{k:02d}.png"
        Image.new("RGB", (cam.width, cam.height), (110, 120, 130)).save(image)
        view_id = str(1000 + k)
        views.append(
            {
                "viewId": view_id,
                "poseId": view_id,
                "intrinsicId": "1",
                "path": str(image),
                "width": str(cam.width),
                "height": str(cam.height),
            }
        )
        c2w = np.array(cam.rotation).T
        poses.append(
            {
                "poseId": view_id,
                "pose": {
                    "transform": {
                        "rotation": [_s(v) for v in c2w.reshape(-1)],
                        "center": [_s(v) for v in cam.centre],
                    }
                },
            }
        )
    intrinsic = {
        "intrinsicId": "1",
        "type": "pinhole",
        "width": str(first.width),
        "height": str(first.height),
        "sensorWidth": _s(SENSOR_MM[0]),
        "sensorHeight": _s(SENSOR_MM[1]),
        "focalLength": _s(first.fx * max(SENSOR_MM) / max(first.width, first.height)),
        "principalPoint": [_s(first.cx - first.width / 2), _s(first.cy - first.height / 2)],
        "distortionType": "none",
    }
    structure = [{"X": [_s(v) for v in p]} for p in points]
    path.write_text(
        json.dumps(
            {"views": views, "intrinsics": [intrinsic], "poses": poses, "structure": structure}
        )
    )


class Solve:
    def __init__(self, scene: SyntheticScene, root: Path) -> None:
        self.scene = scene
        self.sfm_json = root / "sfm" / "StructureFromMotion" / ("c" * 40) / "sfm.json"
        self.sfm_json.parent.mkdir(parents=True)
        write_sfm(self.sfm_json, scene.cameras, scene.points, root / "photos")
        self.identity = SfmIdentity.of_file(self.sfm_json)
        self.geometry = derive_object_frame(scene.points, CameraRays.from_cameras(scene.cameras))

    def record(self, job: Job) -> ObjectFrame:
        return record_object_frame(
            job,
            self.geometry,
            sfm=self.identity,
            derived_from="a synthetic solve",
            actor="agent",
            reason="test",
        )


@pytest.fixture
def job(tmp_path: Path) -> Job:
    data = tmp_path / "capture"
    data.mkdir()
    return Job.create(
        tmp_path / "jobs", prompt="p", data_path=data, limits=BudgetLimits(image_budget=5)
    )


@pytest.fixture(scope="module")
def neighbour_scene() -> SyntheticScene:
    return synthetic_scene(neighbour=True, cameras=8)


@pytest.fixture
def solve(tmp_path: Path, neighbour_scene: SyntheticScene) -> Solve:
    return Solve(neighbour_scene, tmp_path)


def _loaded_cameras(solve: Solve) -> tuple[Camera, ...]:
    return load_cameras(solve.sfm_json)


def _pixels(camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uv, z = project(camera, points)
    inside = (z > 0) & np.all(np.isfinite(uv), axis=1)
    uv = uv[inside]
    inside2 = (uv[:, 0] >= 0) & (uv[:, 1] >= 0)
    inside2 &= (uv[:, 0] <= camera.width - 1) & (uv[:, 1] <= camera.height - 1)
    uv = np.round(uv[inside2]).astype(int)
    uv[:, 0] = np.clip(uv[:, 0], 0, camera.width - 1)
    uv[:, 1] = np.clip(uv[:, 1], 0, camera.height - 1)
    return uv[:, 1], uv[:, 0]


class FakeSegmenter:
    """Returns the masks it is given (or an empty one) for every prompt, and remembers them."""

    def __init__(self, grant: DeviceGrant, masks: np.ndarray | None = None) -> None:
        self.grant = grant
        self.masks = masks
        self.prompts: list[tuple[SegmenterPrompt, ...]] = []
        self.closed = False

    @property
    def info(self) -> SegmenterInfo:
        return SegmenterInfo(
            method="fake", model="fake-1", device=self.grant.device, device_reason=self.grant.reason
        )

    def segment(self, image: np.ndarray, prompts: Sequence[SegmenterPrompt]) -> list[np.ndarray]:
        self.prompts.append(tuple(prompts))
        h, w = image.shape[:2]
        masks = np.zeros((1, h, w), dtype=bool) if self.masks is None else self.masks
        return [np.asarray(masks).reshape(-1, h, w) for _ in prompts]

    def close(self) -> None:
        self.closed = True


def _no_probe() -> GpuMemory:
    raise AssertionError("the GPU must not be probed")


def _free(mib: int):
    def probe() -> GpuMemory:
        return GpuMemory(
            index=0,
            name="fake",
            total_bytes=4096 * MIB,
            used_bytes=(4096 - mib) * MIB,
            free_bytes=mib * MIB,
        )

    return probe


# --- coarse masks from the Object Frame -----------------------------------------------------


def test_projecting_the_frame_gives_a_coarse_mask_per_solved_camera(job: Job, solve: Solve) -> None:
    frame = solve.record(job)
    mask_set = create_mask_set(
        job, "coarse", frame_version=frame.version, sfm_json=solve.sfm_json, reason="t"
    )

    cameras = _loaded_cameras(solve)
    folder = mask_set.folder(job)
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        f"{c.name}.{MASK_EXTENSION}" for c in cameras
    )
    assert mask_set.method == "projection" and mask_set.segmenter is None
    centre = np.array(frame.centre)[None]
    for camera in cameras:
        with Image.open(folder / f"{camera.name}.png") as img:
            assert img.size == (camera.width, camera.height) and img.mode == "L"
            assert set(np.unique(np.asarray(img))) <= {0, 255}
        mask = read_mask(job, mask_set, camera.name)
        rows, cols = _pixels(camera, centre)
        assert mask[rows, cols].all()
        assert not mask[0, 0] and not mask[0, -1]
    view = mask_set.views[0]
    assert 0 < view.box_coverage <= view.coverage < 1
    assert 0 < view.points_coverage < view.box_coverage
    assert mask_set_problem(mask_set.engine_input(job)) is None


def test_box_outline_contains_every_projected_corner_and_is_unbounded_behind_the_camera(
    neighbour_scene: SyntheticScene,
) -> None:
    geometry = derive_object_frame(
        neighbour_scene.points, CameraRays.from_cameras(neighbour_scene.cameras)
    )
    (region,), _ = target_regions(geometry, neighbour_scene.points, ["object"])
    camera = neighbour_scene.cameras[0]
    outline = box_outline(camera, region, 8)
    assert outline is not None and len(outline) >= 4
    corners, _ = project(camera, geometry.corners())
    assert np.allclose(outline.min(axis=0), corners.min(axis=0), atol=1e-6)
    assert np.allclose(outline.max(axis=0), corners.max(axis=0), atol=1e-6)

    inside = camera.model_copy(update={"centre": tuple(region.centre)})
    assert box_outline(inside, region, 8) is None


# --- refinement -----------------------------------------------------------------------------


def _geometry_and_regions(scene: SyntheticScene, targets=("object",)):
    geometry = derive_object_frame(scene.points, CameraRays.from_cameras(scene.cameras))
    regions, others = target_regions(geometry, scene.points, targets)
    return geometry, regions, others


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_refined_mask_is_the_clipped_segmenter_mask_united_with_the_object_points(
    neighbour_scene: SyntheticScene, seed: int
) -> None:
    _, regions, others = _geometry_and_regions(neighbour_scene)
    camera = neighbour_scene.cameras[seed]
    params = MaskParams(max_restored=None)
    rng = np.random.default_rng(seed)
    noise = rng.random((camera.height, camera.width)) < 0.3
    image = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
    segmenter = FakeSegmenter(DeviceGrant(device="cpu", reason="t"), noise)

    mask, view = mask_view(camera, regions, others, params, image=image, segmenter=segmenter)

    radius = params.point_radius * max(camera.width, camera.height)
    discs, _ = points_mask(camera, regions[0].points, radius)
    outline = box_outline(camera, regions[0], params.edge_samples)
    grown = _polygon_mask((camera.width, camera.height), outline, params.box_margin * 640)
    assert np.array_equal(mask, (noise & grown) | discs)
    assert view.clipped == pytest.approx((noise & ~grown).mean())
    assert view.segmenter_coverage == pytest.approx(noise.mean())
    assert not view.fallback


def test_the_candidate_agreeing_with_the_reconstruction_is_kept(
    neighbour_scene: SyntheticScene,
) -> None:
    _, regions, others = _geometry_and_regions(neighbour_scene)
    camera = neighbour_scene.cameras[1]
    params = MaskParams()
    discs, _ = points_mask(camera, regions[0].points, params.point_radius * 640)
    wrong = np.zeros_like(discs)
    wrong[: camera.height // 3] = True
    image = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
    segmenter = FakeSegmenter(DeviceGrant(device="cpu", reason="t"), np.stack([wrong, discs]))

    mask, view = mask_view(camera, regions, others, params, image=image, segmenter=segmenter)

    (prompts,) = segmenter.prompts
    assert len(prompts) == 3  # frame box, points box, points box with clicks
    (choice,) = view.choices
    assert choice.candidate == 1 and choice.tried == 6 and choice.agreement > 0.95
    assert choice.target == "object" and not view.fallback
    assert view.restored is not None and view.restored < 0.05
    assert np.array_equal(mask, discs)


def test_a_segmenter_that_misses_the_object_cannot_drop_its_reconstructed_points(
    neighbour_scene: SyntheticScene,
) -> None:
    """Thin legs a segmenter loses stay masked in: every object point is kept."""
    _, regions, others = _geometry_and_regions(neighbour_scene)
    camera = neighbour_scene.cameras[3]
    image = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
    legs = neighbour_scene.points[neighbour_scene.parts["legs"]]
    rows, cols = _pixels(camera, legs)
    assert len(rows)

    for params in (MaskParams(max_restored=None), MaskParams()):
        segmenter = FakeSegmenter(DeviceGrant(device="cpu", reason="t"))
        mask, view = mask_view(camera, regions, others, params, image=image, segmenter=segmenter)
        assert mask[rows, cols].all()
        assert view.restored == 1.0 and view.segmenter_coverage == 0.0
    # Union only: the discs; with the default rejection, the segmenter is not trusted at all.
    plain, _ = mask_view(camera, regions, others, MaskParams())
    assert np.array_equal(mask, plain) and view.fallback


def test_prompts_box_the_target_with_clicks_on_it_and_on_the_other_object(
    neighbour_scene: SyntheticScene,
) -> None:
    geometry = derive_object_frame(
        neighbour_scene.points, CameraRays.from_cameras(neighbour_scene.cameras)
    )
    (neighbour,) = [n.id for n in geometry.neighbours if n.points > 1000]
    regions, others = target_regions(geometry, neighbour_scene.points, [neighbour])
    params = MaskParams(negatives=6)
    radius = params.point_radius * 640
    clicked = 0
    for camera in neighbour_scene.cameras:
        disc, _ = points_mask(camera, regions[0].points, radius)
        outline = box_outline(camera, regions[0], params.edge_samples)
        frame_box = prompt_for(camera, regions[0], outline, others, disc, params, "frame")
        points_box = prompt_for(camera, regions[0], outline, others, disc, params, "points")
        prompt = prompt_for(camera, regions[0], outline, others, disc, params, "clicks")
        assert frame_box is not None and points_box is not None and prompt is not None
        assert not frame_box.positive and not points_box.negative
        assert prompt.box == points_box.box
        fx0, fy0, fx1, fy1 = frame_box.box.as_xyxy()
        px0, py0, px1, py1 = points_box.box.as_xyxy()
        assert fx0 <= px0 <= px1 <= fx1 and fy0 <= py0 <= py1 <= fy1
        assert prompt.positive
        target_disc, _ = points_mask(camera, regions[0].points, radius / 4)
        for x, y in prompt.positive:
            assert target_disc[round(y), round(x)]
        for x, y in prompt.negative:
            assert prompt.box.x0 <= x <= prompt.box.x1 and prompt.box.y0 <= y <= prompt.box.y1
            assert not disc[int(y), int(x)]
        clicked += len(prompt.negative)
    assert clicked > 0


def test_targets_select_the_object_a_neighbour_or_both(neighbour_scene: SyntheticScene) -> None:
    geometry = derive_object_frame(
        neighbour_scene.points, CameraRays.from_cameras(neighbour_scene.cameras)
    )
    (neighbour,) = [n.id for n in geometry.neighbours if n.points > 1000]
    n_points = neighbour_scene.parts["neighbour"]
    expected = n_points.stop - n_points.start

    (obj,), others_of_object = target_regions(geometry, neighbour_scene.points, ["object"])
    (nb,), others_of_neighbour = target_regions(geometry, neighbour_scene.points, [neighbour])
    both, nothing_else = target_regions(geometry, neighbour_scene.points, ["object", neighbour])

    assert len(nb.points) > 0.9 * expected and len(others_of_object) == len(nb.points)
    assert len(others_of_neighbour) == len(obj.points)
    assert [r.label for r in both] == ["object", f"neighbour {neighbour}"]
    assert len(nothing_else) < len(others_of_object)
    with pytest.raises(MaskingError, match="no neighbour"):
        target_regions(geometry, neighbour_scene.points, [99])
    with pytest.raises(ValueError, match="repeat"):
        target_regions(geometry, neighbour_scene.points, ["object", "object"])


# --- the GPU gate ---------------------------------------------------------------------------


def test_cpu_policy_never_touches_the_gpu_or_the_run_locks(job: Job) -> None:
    held = try_run_lock(job.paths.run_lock_file)
    try:
        with segmenter_device(job, "cpu", vram_bytes=MIB, probe=_no_probe) as grant:
            assert grant.device == "cpu"
    finally:
        os.close(held)


def test_auto_holds_every_jobs_run_lock_while_on_the_gpu(tmp_path: Path, job: Job) -> None:
    other = Job.create(
        tmp_path / "jobs", prompt="q", data_path=Path(job.record.data_path), name="other"
    )
    other.paths.run_lock_file.touch()
    with segmenter_device(job, "auto", vram_bytes=1000 * MIB, probe=_free(2000)) as grant:
        assert grant.device == "cuda" and grant.free_vram_bytes == 2000 * MIB
        # An engine run cannot start in this job or any other until the segmenter is done.
        assert try_run_lock(job.paths.run_lock_file) is None
        assert try_run_lock(other.paths.run_lock_file) is None
    for path in (job.paths.run_lock_file, other.paths.run_lock_file):
        fd = try_run_lock(path)
        assert fd is not None
        os.close(fd)


@pytest.mark.parametrize("whose", ["this", "other"])
def test_a_live_engine_run_keeps_the_segmenter_off_the_gpu(
    tmp_path: Path, job: Job, whose: str
) -> None:
    other = Job.create(
        tmp_path / "jobs", prompt="q", data_path=Path(job.record.data_path), name="other"
    )
    live = (job if whose == "this" else other).paths.run_lock_file
    held = try_run_lock(live)
    try:
        with segmenter_device(job, "auto", vram_bytes=MIB, probe=_no_probe) as grant:
            assert grant.device == "cpu"
            assert "engine run is live" in grant.reason
        with pytest.raises(GpuUnavailableError, match="engine run is live"):
            with segmenter_device(job, "cuda", vram_bytes=MIB, probe=_no_probe):
                pass
    finally:
        os.close(held)


def test_too_little_free_vram_or_no_probe_falls_back_to_the_cpu(job: Job) -> None:
    with segmenter_device(job, "auto", vram_bytes=1000 * MIB, probe=_free(1100)) as grant:
        assert grant.device == "cpu" and "1100 MiB" in grant.reason

    def broken() -> GpuMemory:
        raise VramProbeError("nvidia-smi was not found")

    with segmenter_device(job, "auto", vram_bytes=MIB, probe=broken) as grant:
        assert grant.device == "cpu" and "nvidia-smi" in grant.reason
    with pytest.raises(GpuUnavailableError, match="MiB"):
        with segmenter_device(job, "cuda", vram_bytes=1000 * MIB, probe=_free(1100)):
            pass
    # The CPU fallback leaves the run lock free for the engine.
    with segmenter_device(job, "auto", vram_bytes=1000 * MIB, probe=_free(1100)):
        fd = try_run_lock(job.paths.run_lock_file)
        assert fd is not None
        os.close(fd)


def test_refined_mask_set_records_its_segmenter_device_and_prompts(job: Job, solve: Solve) -> None:
    frame = solve.record(job)
    built: list[FakeSegmenter] = []

    def build(grant: DeviceGrant) -> FakeSegmenter:
        built.append(FakeSegmenter(grant))
        return built[-1]

    held = try_run_lock(job.paths.run_lock_file)
    try:
        mask_set = create_mask_set(
            job,
            "refined",
            frame_version=frame.version,
            sfm_json=solve.sfm_json,
            segmenter=SegmenterChoice(build=build, vram_bytes=MIB),
            reason="t",
        )
    finally:
        os.close(held)

    (segmenter,) = built
    assert segmenter.closed
    assert mask_set.method == "refined"
    assert mask_set.segmenter is not None and mask_set.segmenter.device == "cpu"
    assert "engine run is live" in mask_set.segmenter.device_reason
    assert all(len(v.choices) == 1 and v.choices[0].tried == 3 for v in mask_set.views)
    assert all(v.restored == 1.0 and v.fallback for v in mask_set.views)
    assert MASK_SETS.load(job, mask_set.version) == mask_set
    (entry,) = [e for e in job.ledger.entries() if e.action == "mask_set.created"]
    assert entry.details["name"] == "refined" and entry.details["digest"] == mask_set.digest


# --- records and the engine contract --------------------------------------------------------


def test_mask_sets_are_write_once_and_identical_masks_share_a_folder(
    job: Job, solve: Solve
) -> None:
    frame = solve.record(job)
    first = create_mask_set(job, "m", frame_version=frame.version, sfm_json=solve.sfm_json)
    second = create_mask_set(job, "m", frame_version=frame.version, sfm_json=solve.sfm_json)
    wider = create_mask_set(
        job,
        "m",
        frame_version=frame.version,
        sfm_json=solve.sfm_json,
        params=MaskParams(point_radius=0.05),
    )
    assert (first.version, second.version, wider.version) == (1, 2, 3)
    assert first.digest == second.digest != wider.digest
    with pytest.raises(MaskingError, match="mask set name"):
        create_mask_set(job, "Not A Name", frame_version=frame.version, sfm_json=solve.sfm_json)
    assert sorted(p.name for p in (job.paths.mask_sets_dir / "m").iterdir()) == sorted(
        {first.digest, wider.digest}
    )


def test_masks_must_match_the_stored_image_size(job: Job, solve: Solve) -> None:
    frame = solve.record(job)
    image = Path(_loaded_cameras(solve)[2].image_path or "")
    Image.new("RGB", (480, 640)).save(image)
    with pytest.raises(MaskingError, match="480x640 but the solve has 640x480"):
        create_mask_set(job, "m", frame_version=frame.version, sfm_json=solve.sfm_json)
    assert not any((job.paths.mask_sets_dir).rglob("*.png"))


def test_a_frame_from_another_solve_is_refused(job: Job, solve: Solve) -> None:
    frame = record_object_frame(
        job,
        solve.geometry,
        sfm=SfmIdentity(node=None, sha256="0" * 64),
        derived_from="another solve",
        actor="agent",
        reason="t",
    )
    with pytest.raises(MaskingError, match="another SfM output"):
        create_mask_set(job, "m", frame_version=frame.version, sfm_json=solve.sfm_json)


def test_mask_files_follow_prepare_dense_scenes_default_extension() -> None:
    parameter = load_catalogue().parameter("PrepareDenseScene.maskExtension")
    assert parameter.default == MASK_EXTENSION


# --- spot check -----------------------------------------------------------------------------


def test_spot_check_composites_overlays_into_one_budgeted_image(job: Job, solve: Solve) -> None:
    frame = solve.record(job)
    mask_set = create_mask_set(job, "m", frame_version=frame.version, sfm_json=solve.sfm_json)

    picked = spot_check_views(mask_set, 3)
    worst = min(mask_set.views, key=lambda v: v.coverage).view_id
    assert len(picked) == 3 and worst in picked

    result = mask_set_spot_check(job, mask_set.version, count=3, max_side=600)
    assert result.images == picked and result.images_used == 1
    with Image.open(result.path) as img:
        assert max(img.size) <= 600
    with pytest.raises(MaskingError, match="not in mask set"):
        mask_set_spot_check(job, mask_set.version, views=["nope"])


# --- SAM 2 (optional extra) -----------------------------------------------------------------


@pytest.mark.parametrize("model", sorted(SAM_MODELS))
def test_sam_segments_a_box_prompted_object_on_the_cpu(model: str) -> None:
    """Runs where `RA_SAM_CHECKPOINTS` names a folder holding the model's checkpoint and the
    `segment` extra is installed."""
    folder = os.environ.get("RA_SAM_CHECKPOINTS")
    checkpoint = Path(folder or ".") / SAM_MODELS[model].filename
    if not folder or not checkpoint.is_file():
        pytest.skip(f"set RA_SAM_CHECKPOINTS to a folder with {SAM_MODELS[model].filename}")
    pytest.importorskip("torch")
    image = np.full((480, 640, 3), 40, dtype=np.uint8)
    image[150:330, 220:420] = (220, 60, 60)
    segmenter = SamSegmenter(
        checkpoint, model=model, grant=DeviceGrant(device="cpu", reason="test")
    )
    try:
        (stack,) = segmenter.segment(
            image,
            [SegmenterPrompt.model_validate({"box": {"x0": 200, "y0": 130, "x1": 440, "y1": 350}})],
        )
    finally:
        segmenter.close()
    truth = np.zeros((480, 640), dtype=bool)
    truth[150:330, 220:420] = True
    assert stack.shape == (3, 480, 640)
    assert max((m & truth).sum() / (m | truth).sum() for m in stack) > 0.9
