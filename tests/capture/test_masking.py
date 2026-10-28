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
    _publish,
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
from reconstruct_anything.experiments._procs import try_gpu_lock, try_run_lock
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
        # The red channel numbers the photo, so a fake segmenter knows which view it is shown.
        Image.new("RGB", (cam.width, cam.height), (k, 120, 130)).save(image)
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


def portrait(camera: Camera, offset: tuple[float, float] = (37.0, -21.0)) -> Camera:
    """The camera turned a quarter about its axis (480x640, as phones store portrait photos),
    with its principal point off the image centre."""
    r = np.array(camera.rotation)
    width, height = camera.height, camera.width
    return camera.model_copy(
        update={
            "width": width,
            "height": height,
            "rotation": tuple(tuple(float(v) for v in row) for row in (r[1], -r[0], r[2])),
            "cx": (width - 1) / 2 + offset[0],
            "cy": (height - 1) / 2 + offset[1],
        }
    )


class Solve:
    def __init__(self, scene: SyntheticScene, root: Path, orientation: str = "landscape") -> None:
        self.scene = scene
        self.cameras = scene.cameras
        if orientation == "portrait":
            self.cameras = tuple(portrait(c) for c in scene.cameras)
        self.sfm_json = root / "sfm" / "StructureFromMotion" / ("c" * 40) / "sfm.json"
        self.sfm_json.parent.mkdir(parents=True)
        write_sfm(self.sfm_json, self.cameras, scene.points, root / "photos")
        for written, loaded in zip(self.cameras, load_cameras(self.sfm_json), strict=True):
            assert (loaded.width, loaded.height) == (written.width, written.height)
            for a in ("fx", "cx", "cy"):
                assert getattr(loaded, a) == pytest.approx(getattr(written, a), abs=1e-6)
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


@pytest.fixture(params=["landscape", "portrait"])
def solve(tmp_path: Path, neighbour_scene: SyntheticScene, request: pytest.FixtureRequest) -> Solve:
    return Solve(neighbour_scene, tmp_path, request.param)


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
        masks = np.zeros((h, w), dtype=bool) if self.masks is None else np.asarray(self.masks)
        return [masks if masks.ndim == 3 else masks[None] for _ in prompts]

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
def _near(camera: Camera, points: np.ndarray, radius: float) -> np.ndarray:
    """Pixels whose centre is within `radius` of a point's projection."""
    uv, z = project(camera, points)
    uv = uv[(z > 0) & np.all(np.isfinite(uv), axis=1)]
    out = np.zeros((camera.height, camera.width), dtype=bool)
    reach = int(np.ceil(radius)) + 1
    for u, v in uv:
        x0, x1 = max(0, int(u) - reach), min(camera.width, int(u) + reach + 1)
        y0, y1 = max(0, int(v) - reach), min(camera.height, int(v) + reach + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out[y0:y1, x0:x1] |= (xx - u) ** 2 + (yy - v) ** 2 <= radius**2
    return out


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _hull_distance(camera: Camera, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: inside the convex hull of the projected corners, and distance to its edges."""
    uv, _ = project(camera, corners)
    centre = uv.mean(axis=0)
    order = np.argsort(np.arctan2(uv[:, 1] - centre[1], uv[:, 0] - centre[0]))
    ring = [uv[k] for k in order]
    hull: list[np.ndarray] = []
    for p in ring + ring[:2]:  # drop corners that are not convex (inside the silhouette)
        while len(hull) >= 2 and _cross(hull[-1] - hull[-2], p - hull[-1]) <= 0:
            hull.pop()
        hull.append(p)
    hull = hull[1:-1] if len(hull) > 3 else hull
    yy, xx = np.mgrid[0 : camera.height, 0 : camera.width]
    pix = np.stack([xx, yy], axis=-1).astype(float)
    inside = np.ones(xx.shape, dtype=bool)
    dist = np.full(xx.shape, np.inf)
    for a, b in zip(hull, hull[1:] + hull[:1], strict=True):
        edge = b - a
        inside &= _cross(edge, pix - a) >= 0
        t = np.clip(((pix - a) @ edge) / (edge @ edge), 0, 1)
        dist = np.minimum(dist, np.linalg.norm(pix - (a + t[..., None] * edge), axis=-1))
    return inside, dist


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_refined_mask_is_the_clipped_segmenter_mask_united_with_the_object_points(
    neighbour_scene: SyntheticScene, seed: int
) -> None:
    geometry, regions, others = _geometry_and_regions(neighbour_scene)
    camera = neighbour_scene.cameras[seed]
    params = MaskParams(max_restored=None)
    rng = np.random.default_rng(seed)
    noise = rng.random((camera.height, camera.width)) < 0.3
    image = np.zeros((camera.height, camera.width, 3), dtype=np.uint8)
    segmenter = FakeSegmenter(DeviceGrant(device="cpu", reason="t"), noise)

    mask, view = mask_view(camera, regions, others, params, image=image, segmenter=segmenter)

    # Checked against geometry worked out here, a pixel clear of every boundary.
    radius = params.point_radius * max(camera.width, camera.height)
    margin = params.box_margin * max(camera.width, camera.height)
    # Discs are drawn at pixel-rounded centres, on the pixel grid: 2 pixels of slack.
    on_points = _near(camera, regions[0].points, radius - 2)
    off_points = ~_near(camera, regions[0].points, radius + 2)
    inside, distance = _hull_distance(camera, geometry.corners())
    in_grown = inside | (distance < margin - 2)
    out_grown = ~inside & (distance > margin + 2)
    assert on_points.any() and (noise & out_grown).any() and (off_points & in_grown).any()
    assert mask[on_points].all()
    assert mask[noise & in_grown].all()
    assert not mask[~noise & off_points].any()
    assert not mask[out_grown & off_points].any()
    assert view.segmenter_coverage == pytest.approx(noise.mean())
    assert view.clipped == pytest.approx((noise & out_grown).mean(), abs=0.01)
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


def _other_job(tmp_path: Path, job: Job, name: str = "other") -> Job:
    return Job.create(
        tmp_path / "jobs", prompt="q", data_path=Path(job.record.data_path), name=name
    )


def _engine_start(job: Job) -> tuple[int, int] | None:
    """What `MeshroomRunner.start` takes before launching: the run lock, then the GPU lock
    shared; None when the GPU lock is refused (and the run lock let go again)."""
    run_fd = try_run_lock(job.paths.run_lock_file)
    assert run_fd is not None
    gpu_fd = try_gpu_lock(job.paths.gpu_lock_file, exclusive=False)
    if gpu_fd is None:
        os.close(run_fd)
        return None
    return run_fd, gpu_fd


def test_cpu_policy_never_touches_the_gpu_or_its_lock(job: Job) -> None:
    held = try_gpu_lock(job.paths.gpu_lock_file, exclusive=True)
    try:
        with segmenter_device(job, "cpu", vram_bytes=MIB, probe=_no_probe) as grant:
            assert grant.device == "cpu"
    finally:
        os.close(held)


def test_no_engine_can_start_in_any_job_while_the_segmenter_has_the_gpu(
    tmp_path: Path, job: Job
) -> None:
    other = _other_job(tmp_path, job)
    assert not other.paths.run_lock_file.exists()
    with segmenter_device(job, "auto", vram_bytes=1000 * MIB, probe=_free(2000)) as grant:
        assert grant.device == "cuda" and grant.free_vram_bytes == 2000 * MIB
        # A job that has never run (it had no run lock file) and one created meanwhile are
        # refused like any other.
        late = _other_job(tmp_path, job, "late")
        for each in (job, other, late):
            assert _engine_start(each) is None
            # The refused start leaves its run lock free: status and cancel see no run.
            fd = try_run_lock(each.paths.run_lock_file)
            assert fd is not None
            os.close(fd)
    started = _engine_start(other)
    assert started is not None
    for fd in started:
        os.close(fd)


@pytest.mark.parametrize("whose", ["this", "other"])
def test_a_live_engine_run_keeps_the_segmenter_off_the_gpu(
    tmp_path: Path, job: Job, whose: str
) -> None:
    other = _other_job(tmp_path, job)
    held = try_run_lock((job if whose == "this" else other).paths.run_lock_file)
    try:
        with segmenter_device(job, "auto", vram_bytes=MIB, probe=_no_probe) as grant:
            assert grant.device == "cpu"
            assert "engine run is live" in grant.reason
        with pytest.raises(GpuUnavailableError, match="engine run is live"):
            with segmenter_device(job, "cuda", vram_bytes=MIB, probe=_no_probe):
                pass
    finally:
        os.close(held)


def test_an_engine_start_in_progress_keeps_the_segmenter_off_the_gpu(
    tmp_path: Path, job: Job
) -> None:
    started = _engine_start(_other_job(tmp_path, job))
    assert started is not None
    try:
        with segmenter_device(job, "auto", vram_bytes=MIB, probe=_no_probe) as grant:
            assert grant.device == "cpu" and "being started" in grant.reason
    finally:
        for fd in started:
            os.close(fd)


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
    # The CPU fallback leaves the GPU to the engine.
    with segmenter_device(job, "auto", vram_bytes=1000 * MIB, probe=_free(1100)):
        started = _engine_start(job)
        assert started is not None
        for fd in started:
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


class DiscSegmenter:
    """One candidate per prompt: for the views in `good`, a slab across the middle third of the
    photo plus the discs of `points` (worked out here, not by masking); for the others, a band
    along the top that misses the object."""

    def __init__(self, grant: DeviceGrant, cameras, points, radius: float, good) -> None:
        self.grant, self.cameras, self.points = grant, cameras, points
        self.radius, self.good = radius, set(good)

    @property
    def info(self) -> SegmenterInfo:
        return SegmenterInfo(method="fake", model="discs", device=self.grant.device)

    def candidate(self, k: int) -> np.ndarray:
        camera = self.cameras[k]
        mask = np.zeros((camera.height, camera.width), dtype=bool)
        if k not in self.good:
            mask[: camera.height // 12] = True
            return mask
        mask[camera.height // 3 : 2 * camera.height // 3] = True
        return mask | _near(camera, self.points, self.radius)

    def segment(self, image: np.ndarray, prompts: Sequence[SegmenterPrompt]) -> list[np.ndarray]:
        candidate = self.candidate(int(image[0, 0, 0]))
        return [candidate[None] for _ in prompts]

    def close(self) -> None:
        pass


def test_a_refined_mask_set_keeps_good_segmenter_masks_and_rejects_bad_ones(
    job: Job, solve: Solve
) -> None:
    frame = solve.record(job)
    cameras = _loaded_cameras(solve)
    (region,), others = target_regions(frame, solve.scene.points, ["object"])
    params = MaskParams()
    radius = params.point_radius * max(cameras[0].width, cameras[0].height)
    good = range(0, len(cameras), 2)
    fakes: list[DiscSegmenter] = []

    def build(grant: DeviceGrant) -> DiscSegmenter:
        fakes.append(DiscSegmenter(grant, cameras, region.points, radius, good))
        return fakes[-1]

    mask_set = create_mask_set(
        job,
        "refined",
        frame_version=frame.version,
        sfm_json=solve.sfm_json,
        segmenter=SegmenterChoice(build=build, vram_bytes=MIB, device="cpu"),
    )

    margin = params.box_margin * max(cameras[0].width, cameras[0].height)
    size = (cameras[0].width, cameras[0].height)
    for k, (camera, view) in enumerate(zip(cameras, mask_set.views, strict=True)):
        stored = read_mask(job, mask_set, camera.name)
        outline = box_outline(camera, region, params.edge_samples)
        discs, _ = points_mask(camera, region.points, radius)
        (choice,) = view.choices
        assert choice.tried == 3 and choice.target == "object"
        if k in good:
            grown = _polygon_mask(size, outline, margin)
            candidate = fakes[0].candidate(k)
            assert not view.fallback and not choice.fallback and choice.restored < 0.1
            assert np.array_equal(stored, (candidate & grown) | discs)
            assert view.clipped == pytest.approx((candidate & ~grown).mean())
        else:
            assert view.fallback and choice.fallback and choice.restored > params.max_restored
            assert np.array_equal(stored, _polygon_mask(size, outline) | discs)


def test_each_target_falls_back_on_its_own(neighbour_scene: SyntheticScene) -> None:
    geometry = derive_object_frame(
        neighbour_scene.points, CameraRays.from_cameras(neighbour_scene.cameras)
    )
    (neighbour,) = [n.id for n in geometry.neighbours if n.points > 1000]
    regions, others = target_regions(geometry, neighbour_scene.points, ["object", neighbour])
    cameras = neighbour_scene.cameras
    radius = MaskParams().point_radius * 640
    # Good for the object only: the neighbour's prompts get the object's discs back.
    segmenter = DiscSegmenter(
        DeviceGrant(device="cpu", reason="t"), cameras, regions[0].points, radius, [1]
    )
    image = np.full((480, 640, 3), 1, dtype=np.uint8)

    mask, view = mask_view(
        cameras[1], regions, others, MaskParams(), image=image, segmenter=segmenter
    )

    by_target = {c.target: c for c in view.choices}
    assert not by_target["object"].fallback
    assert by_target[f"neighbour {neighbour}"].fallback and view.fallback
    neighbour_box = _polygon_mask((640, 480), box_outline(cameras[1], regions[1], 16))
    assert mask[neighbour_box].all()
    object_box = _polygon_mask((640, 480), box_outline(cameras[1], regions[0], 16))
    assert not mask[object_box & ~neighbour_box].all()


def test_segmenter_masks_of_the_wrong_shape_or_type_are_refused(
    neighbour_scene: SyntheticScene,
) -> None:
    _, regions, others = _geometry_and_regions(neighbour_scene)
    camera = neighbour_scene.cameras[0]
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    for masks in (np.zeros((1, 640, 480), dtype=bool), np.zeros((1, 480, 640), dtype=np.uint8)):
        segmenter = FakeSegmenter(DeviceGrant(device="cpu", reason="t"), masks)
        with pytest.raises(MaskingError, match="expected bool"):
            mask_view(camera, regions, others, MaskParams(), image=image, segmenter=segmenter)


def test_the_clip_region_is_the_box_grown_evenly_at_its_corners(
    neighbour_scene: SyntheticScene,
) -> None:
    geometry, regions, _ = _geometry_and_regions(neighbour_scene)
    camera = neighbour_scene.cameras[2]
    margin = 20.0
    grown = _polygon_mask((640, 480), box_outline(camera, regions[0], 16), margin)
    inside, distance = _hull_distance(camera, geometry.corners())
    assert grown[inside | (distance < margin - 2)].all()
    assert not grown[~inside & (distance > margin + 2)].any()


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


def test_a_concurrent_create_of_the_same_masks_shares_their_folder(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    folders = []
    for k in range(2):
        folder = job.paths.mask_sets_dir / "m" / f".staging-{k}"
        folder.mkdir(parents=True)
        Image.new("L", (4, 4), 255).save(folder / "1.png")
        folders.append(folder)
    digest = _publish(job, "m", folders[0])
    # The second create checked before the first renamed its folder into place.
    monkeypatch.setattr(Path, "exists", lambda self: False)
    assert _publish(job, "m", folders[1]) == digest
    monkeypatch.undo()
    assert folders[1].exists() and (job.paths.mask_sets_dir / "m" / digest).is_dir()


def test_masks_must_match_the_stored_image_size(job: Job, solve: Solve) -> None:
    frame = solve.record(job)
    camera = _loaded_cameras(solve)[2]
    Image.new("RGB", (camera.height, camera.width)).save(camera.image_path or "")
    expected = f"{camera.height}x{camera.width} but the solve has {camera.width}x{camera.height}"
    with pytest.raises(MaskingError, match=expected):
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
