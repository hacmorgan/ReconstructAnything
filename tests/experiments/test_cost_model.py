import math
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from experiment_helpers import config, propose
from pydantic import ValidationError

from reconstruct_anything.engine.stages import PIPELINE, Stage
from reconstruct_anything.experiments import (
    Experiment,
    ExperimentRecord,
    ExperimentState,
    Failure,
    Hypothesis,
    RunResult,
    StartRefusedError,
    check_start,
    get_experiment,
    start_experiment,
)
from reconstruct_anything.experiments.cost_model import (
    AdmissionMismatchError,
    CostModel,
    GpuMemory,
    MegapixelsRequiredError,
    RunFacts,
    VramProbeError,
    _settings,
    _t_quantile,
    candidate_cached_nodes,
    depth_map_plan_mb,
    effective_sgm_step,
    first_tile_requirement_bytes,
    gpu_nodes,
    history_from,
    load_cost_seed,
    nvidia_smi_probe,
    vram_admission,
)
from reconstruct_anything.experiments.experiment import StartRecord, Step
from reconstruct_anything.job import BudgetUsage

MIB = 2**20
REF_MP = 4032 * 3024 / 1e6
GPU_SIFT = {
    "FeatureExtraction.forceCpuExtraction": False,
    "FeatureExtraction.describerTypes": ["sift"],
}
ALL = tuple(n.name for n in PIPELINE)
OOM = Failure(failure_class="out-of-gpu-memory", message="oom", node="DepthMap_1")
FIXTURES = Path(__file__).parents[1] / "fixtures" / "failure_logs"
PLANS = Path(__file__).parents[1] / "fixtures" / "depthmap_plans"
# An S2 preview in several tiles, so SGM keeps stepXY 2 and the S3 defaults are finer in every
# VRAM setting (the default preview runs one tile at stepXY 1, finer than S3 in SGM).
SMALL_TILES = {"DepthMap.tiling.tileBufferWidth": 512, "DepthMap.tiling.tileBufferHeight": 512}
# Spike 0's logged DepthMap plan, MB of 2^20 bytes.
IMAGES_MB, SGM_MB, REFINE_MB = 383.722, 378.437, 94.0
FIRST_TILE_MB = IMAGES_MB + SGM_MB + REFINE_MB


@pytest.fixture(scope="module")
def model() -> CostModel:
    return CostModel(seed=load_cost_seed())


def _run(model, configuration, megapixels=REF_MP, **kw):
    return model.estimate_run(configuration, megapixels=megapixels, **kw)


def _node(run, name):
    (found,) = (n for n in run.nodes if n.node == name)
    return found


def _spread(bound) -> float:
    return bound.upper / bound.expected


def _result(seconds, vram=None, disk=None, computed=ALL, free=None) -> RunResult:
    return RunResult(
        stage_reached=Stage.S2,
        wall_clock=timedelta(seconds=sum(seconds.values())),
        gpu_hours=sum(seconds.values()) / 3600,
        disk_bytes=disk,
        node_seconds=seconds,
        node_peak_vram_bytes=vram or {},
        computed_nodes=computed,
        vram_free_at_start_bytes=free,
    )


def _observe(model, configuration, seconds, vram=None, *, megapixels=REF_MP, **kw):
    result = _result(
        seconds,
        vram,
        kw.pop("disk", None),
        kw.pop("computed", ALL),
        kw.pop("free", None),
    )
    return model.observe(configuration, result, megapixels=megapixels, **kw)


def _learn(model, configuration, times, seconds, vram=None, **kw):
    for _ in range(times):
        model = model.with_history(_observe(model, configuration, seconds, vram, **kw))
    return model


def _depth(model, configuration, megapixels=REF_MP):
    return _node(_run(model, configuration, megapixels), "DepthMap_1")


OPENMVS = {
    "OpenMVSExport_1",
    "DensifyPointCloud_1",
    "ReconstructMesh_1",
    "RefineMesh_1",
    "TextureMesh_1",
}


def _depth_size(model, configuration, size, megapixels=REF_MP):
    return _node(_run(model, configuration, megapixels, image_size=size), "DepthMap_1")


# --- the seed -------------------------------------------------------------------------------


def test_the_seed_covers_every_pipeline_node_and_says_where_it_came_from() -> None:
    seed = load_cost_seed()
    assert {n.node for n in seed.nodes} == set(ALL) | OPENMVS
    assert "Spike 0" in seed.provenance and all(n.source for n in seed.nodes)
    assert seed.reference.images == 6 and seed.reference.megapixels == pytest.approx(REF_MP)
    assert dict(seed.reference.settings)["DepthMap.downscale"] == 2
    assert seed.reference.gpu_total_bytes == 4096 * MIB and seed.run_startup_seconds == 0.5


def test_the_seed_holds_spike_0s_depth_map_plan_and_spike_2s_gpu_sift() -> None:
    seed = load_cost_seed()
    depth = seed.entry("DepthMap_1", "default")
    assert depth.seconds == 45.0 and depth.peak_vram_bytes == 1212 * MIB
    plan = seed.depth_map_plan
    assert plan.first_tile_mb == pytest.approx(856.158, abs=1e-3)
    assert plan.available_fraction == pytest.approx(0.80, abs=0.001)
    sift = seed.entry("FeatureExtraction_1", "gpu")
    assert sift.peak_vram_bytes == 1391 * MIB
    assert dict(sift.settings)["FeatureExtraction.describerTypes"] == ("sift",)


def test_at_the_reference_the_median_is_the_seed_scaled_by_image_count(
    model, library, images
) -> None:
    depth = _depth(model, config(library, images, Stage.S3))
    assert depth.seconds.expected == pytest.approx(45.0 * len(images) / 6)
    assert depth.peak_vram_bytes.expected == pytest.approx(FIRST_TILE_MB * MIB)
    assert depth.disk_bytes.expected == pytest.approx(102852820 * len(images) / 6)


def test_the_t_quantile_matches_tables() -> None:
    for dof, exact in ((2, 2.920), (4, 2.132), (10, 1.812), (30, 1.697), (1000, 1.646)):
        assert _t_quantile(0.95, dof) == pytest.approx(exact, rel=0.01)


def test_the_prior_needs_two_degrees_of_freedom() -> None:
    with pytest.raises(ValidationError):
        CostModel(seed=load_cost_seed(), prior_dof=1)
    with pytest.raises(ValidationError):
        CostModel(seed=load_cost_seed(), vram_prior_dof=1)


# --- what is covered ------------------------------------------------------------------------


def test_with_nothing_cached_every_node_is_estimated(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    run = _run(model, configuration)
    assert [n.node for n in run.nodes] == list(configuration.nodes)
    assert run.estimate.stages == (Stage.S1, Stage.S2)


def test_only_nodes_missing_from_the_cache_are_estimated(model, library, images) -> None:
    parent = config(library, images, Stage.S1)
    child = config(library, images, Stage.S2)
    run = _run(model, child, cached_nodes=candidate_cached_nodes([parent]))
    assert {n.node for n in run.nodes} == {n for n in child.nodes if n not in parent.nodes}
    full = model.estimate(child, megapixels=REF_MP)
    assert run.estimate.stages == (Stage.S2,)
    assert run.estimate.time_seconds.expected < full.time_seconds.expected
    assert run.estimate.disk_bytes.upper < full.disk_bytes.upper


def test_the_cache_contents_decide_not_the_lineage(model, library, images) -> None:
    sparse = config(library, images, Stage.S1)
    sfm = sparse.fingerprints_by_node["StructureFromMotion_1"]
    present = candidate_cached_nodes([sparse]) - {sfm}
    assert [n.node for n in _run(model, sparse, cached_nodes=present).nodes] == [
        "StructureFromMotion_1"
    ]
    changed = config(
        library,
        images,
        Stage.S1,
        {"StructureFromMotion.minNumberOfObservationsForTriangulation": 3},
    )
    run = _run(model, changed, cached_nodes=candidate_cached_nodes([sparse]))
    assert [n.node for n in run.nodes] == [
        "StructureFromMotion_1",
        "ConvertSfMFormat_1",
        "ConvertSfMFormat_2",
    ]


def test_a_fully_cached_configuration_costs_nothing(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    estimate = model.estimate(configuration, cached_nodes=candidate_cached_nodes([configuration]))
    assert estimate.stages == ()
    assert estimate.time_seconds.upper == estimate.disk_bytes.upper == 0
    assert estimate.peak_vram_bytes.upper == 0


# --- scaling --------------------------------------------------------------------------------


def test_dense_time_and_disk_scale_with_pixels_after_downscale(model, library, images) -> None:
    at2 = _depth(model, config(library, images, Stage.S3))
    at4 = _depth(model, config(library, images, Stage.S3, {"DepthMap.downscale": 4}))
    assert at4.seconds.expected == pytest.approx(at2.seconds.expected / 4)
    assert at4.disk_bytes.expected == pytest.approx(at2.disk_bytes.expected / 4)


def test_openmvs_time_scales_with_each_tools_resolution(model, library, images) -> None:
    def nodes(overrides=None):
        configuration = config(library, images, Stage.S4, overrides, dense_engine="openmvs")
        return {n.node: n for n in _run(model, configuration, REF_MP).nodes}

    base = nodes()
    coarse = nodes({"DensifyPointCloud.resolution-level": 2, "RefineMesh.resolution-level": 1})

    assert set(base) >= {"OpenMVSExport_1", "DensifyPointCloud_1", "TextureMesh_1"}
    assert "DepthMap_1" not in base and "Texturing_1" not in base
    # The reference images (4032 px) at level 1 are capped by max-resolution 2560: 2016 px.
    # Level 2 is 1008 px, a quarter of the pixels; ReconstructMesh follows Densify's cloud.
    for node in ("DensifyPointCloud_1", "ReconstructMesh_1"):
        assert coarse[node].units == pytest.approx(base[node].units / 4)
    assert coarse["RefineMesh_1"].units == pytest.approx(base["RefineMesh_1"].units / 4)
    assert coarse["TextureMesh_1"].units == base["TextureMesh_1"].units
    assert all(n.stage in (Stage.S3, Stage.S4) for n in base.values() if n.node in OPENMVS)


def test_time_scales_with_image_size_where_pixels_matter(model, library, images) -> None:
    configuration = config(library, images, Stage.S1)
    small, big = (_run(model, configuration, megapixels=mp) for mp in (REF_MP / 2, REF_MP))
    fe = [_node(r, "FeatureExtraction_1").seconds.expected for r in (small, big)]
    assert fe[0] == pytest.approx(fe[1] / 2)
    assert _node(small, "ImageMatching_1").seconds == _node(big, "ImageMatching_1").seconds


def test_feature_matching_scales_with_pairs_up_to_the_vocabulary_tree(
    model, library, images
) -> None:
    def matching(selected, overrides=None):
        run = _run(model, config(library, selected, Stage.S1, overrides))
        return _node(run, "FeatureMatching_1")

    four, two = matching(images), matching(images[:2])
    assert four.units == 6 and two.units == 1
    assert four.seconds.expected == pytest.approx(4.7 * 6 / 15)
    # 4 x (40 + 5) with the vocabulary tree is capped at every pair.
    assert matching(images, {"ImageMatching.minNbImages": 2}).units == 6
    sequential = {"ImageMatching.method": "Sequential", "ImageMatching.nbNeighbors": 1}
    assert matching(images, sequential).units == 4


def test_extrapolating_far_from_the_reference_widens_time(model, library, images) -> None:
    near = _depth(model, config(library, images, Stage.S3))
    far = _depth(model, config(library, images, Stage.S3), megapixels=REF_MP * 20)
    assert _spread(far.seconds) > _spread(near.seconds)


def test_without_gpu_nodes_an_unknown_image_size_is_assumed_and_said(
    model, library, images
) -> None:
    configuration = config(library, images, Stage.S1)
    unknown = model.estimate(configuration)
    known = model.estimate(configuration, megapixels=REF_MP)
    assert (unknown.time_seconds, unknown.disk_bytes) == (known.time_seconds, known.disk_bytes)
    assert "image size unknown" in unknown.basis and "image size" not in known.basis


def test_a_gpu_node_needs_the_image_size(model, library, images) -> None:
    with pytest.raises(MegapixelsRequiredError, match="DepthMap_1"):
        model.estimate(config(library, images, Stage.S2))


def test_the_run_totals_are_the_node_sums_plus_startup(model, library, images) -> None:
    run = _run(model, config(library, images, Stage.S2))
    estimate = run.estimate
    assert estimate.time_seconds.expected == pytest.approx(
        0.5 + sum(n.seconds.expected for n in run.nodes)
    )
    assert estimate.time_seconds.upper == pytest.approx(
        1.0 + sum(n.seconds.upper for n in run.nodes)
    )
    assert estimate.disk_bytes.upper == pytest.approx(sum(n.disk_bytes.upper for n in run.nodes))
    assert estimate.peak_vram_bytes.upper == max(n.peak_vram_bytes.upper for n in run.nodes)
    assert "GPU node DepthMap_1" in estimate.basis


# --- VRAM -----------------------------------------------------------------------------------


def test_default_sparse_runs_use_no_gpu(model, library, images) -> None:
    configuration = config(library, images, Stage.S1)
    assert gpu_nodes(configuration) == ()
    assert model.estimate(configuration).peak_vram_bytes.upper == 0


@pytest.mark.parametrize(
    ("describers", "gpu", "variant"),
    [
        (["sift"], True, "gpu"),
        (["sift_upright"], True, "gpu"),
        (["sift", "dspsift"], True, "cpu"),
        (["sift_float"], False, "cpu"),
        (["dspsift"], False, "cpu"),
    ],
)
def test_feature_extraction_is_on_the_gpu_only_for_popsift_describers(
    model, library, images, describers, gpu, variant
) -> None:
    configuration = config(
        library,
        images,
        Stage.S1,
        {
            "FeatureExtraction.forceCpuExtraction": False,
            "FeatureExtraction.describerTypes": describers,
        },
    )
    assert (gpu_nodes(configuration) == ("FeatureExtraction_1",)) is gpu
    fe = _node(_run(model, configuration), "FeatureExtraction_1")
    assert (fe.gpu, fe.variant) == (gpu, variant)
    seconds = 2.3 if variant == "gpu" else 19.1
    assert fe.seconds.expected == pytest.approx(seconds * len(images) / 6)
    if gpu:
        assert fe.peak_vram_bytes.expected == pytest.approx(1391 * MIB)


def test_the_vram_figure_covers_only_gpu_nodes_that_rerun(model, library, images) -> None:
    sparse = config(library, images, Stage.S1, GPU_SIFT)
    full = config(library, images, Stage.S3, GPU_SIFT)
    assert gpu_nodes(full) == ("FeatureExtraction_1", "DepthMap_1")
    assert _run(model, full).estimate.peak_vram_bytes.expected == pytest.approx(1391 * MIB)
    reused = _run(model, full, cached_nodes=candidate_cached_nodes([sparse]))
    assert reused.gpu_nodes == ("DepthMap_1",)
    assert reused.estimate.peak_vram_bytes.expected == pytest.approx(FIRST_TILE_MB * MIB)


def _plan_mb(library, images, stage=Stage.S3, overrides=None, megapixels=REF_MP):
    return depth_map_plan_mb(_settings(config(library, images, stage, overrides)), megapixels)


@pytest.mark.parametrize(
    ("stage", "overrides", "logged"),
    [
        # Spike 0's reference: S3 defaults (downscale 2), two 1024 px tiles' worth of buffers.
        (Stage.S3, {}, (IMAGES_MB, SGM_MB, REFINE_MB)),
        # The S2 preview on mini6 (fixture): downscale 4, one tile, SGM stepXY dropped to 1.
        (Stage.S2, {}, (95.931, 757.867, 94.0)),
        # The forced OOM (fixture): downscale 1, 2000 px tiles, 5000 SGM depths.
        (
            Stage.S3,
            {
                "DepthMap.downscale": 1,
                "DepthMap.tiling.tileBufferWidth": 2000,
                "DepthMap.tiling.tileBufferHeight": 2000,
                "DepthMap.sgm.sgmMaxDepths": 5000,
            },
            (1534.89, 2462.91, 367.188),
        ),
    ],
)
def test_depth_map_requirement_reproduces_every_logged_plan(
    library, images, stage, overrides, logged
) -> None:
    settings = _settings(config(library, images, stage, overrides))
    plan = depth_map_plan_mb(settings, REF_MP, (4032, 3024))
    assert plan == pytest.approx(logged, abs=0.01)


def test_the_logged_plans_first_tiles_are_the_estimates(model, library, images) -> None:
    for stage, overrides, log in (
        (Stage.S2, {}, PLANS / "s2-preview-mini6.depthmap.log"),
        (
            Stage.S3,
            {
                "DepthMap.downscale": 1,
                "DepthMap.tiling.tileBufferWidth": 2000,
                "DepthMap.tiling.tileBufferHeight": 2000,
                "DepthMap.sgm.sgmMaxDepths": 5000,
            },
            FIXTURES / "depthmap-out-of-gpu-memory.log",
        ),
    ):
        need = _depth(model, config(library, images, stage, overrides)).peak_vram_bytes
        logged = first_tile_requirement_bytes(log.read_text())
        assert need.expected == pytest.approx(logged, rel=1e-5)
        assert need.upper >= logged


def test_sgm_step_drops_to_one_only_for_a_single_small_tile(library, images) -> None:
    def step(stage=Stage.S2, overrides=None, megapixels=REF_MP, size=(4032, 3024)):
        settings = _settings(config(library, images, stage, overrides))
        return effective_sgm_step(settings, megapixels, size)

    assert step() == 1  # 1008 x 756 fits one 1024 px tile, at SGM scale under half of it
    assert step(Stage.S3) == 2  # 2016 x 1512 needs several tiles
    assert step(megapixels=24.0, size=(5657, 4243)) == 2  # 1415 px wide at downscale 4
    assert step(overrides={"DepthMap.sgm.sgmStepXY": 3}) == 3  # only a default 2 drops
    assert step(overrides={"DepthMap.sgm.sgmScale": -1}) == 2  # nor an automatic scale/step
    # Untiled, the buffer is the image itself: one tile only if it is portrait (the quirk below).
    untiled = {"DepthMap.tiling.tileBufferWidth": -1}
    assert step(overrides=untiled) == 2
    assert step(overrides=untiled, size=(3024, 4032)) == 1
    # Without a size, the orientation that needs more counts.
    assert step(overrides=untiled, size=None) == 1
    # hasOnlyOneTile reads the buffer height for both sides (as AliceVision 3.3 does), so a
    # buffer narrower than the image still counts as one tile.
    assert step(overrides={"DepthMap.tiling.tileBufferWidth": 600}) == 1
    assert step(overrides={"DepthMap.tiling.tileBufferWidth": 500}) == 2  # 252 px >= 250


UNTILED = {"DepthMap.tiling.tileBufferWidth": 0, "DepthMap.tiling.tileBufferHeight": 0}


@pytest.mark.parametrize(
    ("downscale", "size", "by_hand"),
    [
        # Portrait 3000 x 4000, untiled: buffers are the 750 x 1000 image, which counts as one
        # tile (bufferHeight >= both sides), so SGM runs at stepXY 1 over 375 x 500.
        (4, (3000, 4000), (94.414, 739.754, 68.848)),
        # At downscale 2 the 1500 x 2000 image is still one tile: SGM 750 x 1000 at stepXY 1,
        # its 750-byte volume rows padded to 1024.
        (2, (3000, 4000), (377.655, 2947.275, 275.391)),
    ],
)
def test_portrait_untiled_buffers_follow_the_real_image_size(
    library, images, downscale, size, by_hand
) -> None:
    overrides = {**UNTILED, "DepthMap.downscale": downscale}
    settings = _settings(config(library, images, Stage.S3, overrides))
    assert depth_map_plan_mb(settings, 12.0, size) == pytest.approx(by_hand, abs=0.01)
    # Landscape the same pixels is not one tile (hasOnlyOneTile reads bufferHeight), so SGM
    # keeps stepXY 2: a 4:3 guess in the wrong orientation would miss most of it.
    landscape = depth_map_plan_mb(settings, 12.0, (size[1], size[0]))
    assert landscape[1] < by_hand[1] / 2
    # Without a size, both 4:3 orientations are tried and the larger kept.
    assert sum(depth_map_plan_mb(settings, 12.0)) == pytest.approx(sum(by_hand), abs=0.01)


def test_a_square_image_at_downscale_4_runs_one_tile(library, images) -> None:
    settings = _settings(config(library, images, Stage.S2))
    assert effective_sgm_step(settings, 16.0, (4000, 4000)) == 1
    images_mb, sgm, refine = depth_map_plan_mb(settings, 16.0, (4000, 4000))
    # 1000 x 1000 images; SGM over 512 x 512 (the 1024 px buffer at scale 2, step 1).
    assert images_mb == pytest.approx(1000 * 1.5 * 1000 * 8 * 11 / MIB, abs=0.01)
    assert (sgm, refine) == pytest.approx((757.867, 94.0), abs=0.01)


def test_the_largest_image_size_reaches_the_estimate(model, library, images) -> None:
    preview = config(library, images, Stage.S2, UNTILED)
    landscape = _depth_size(model, preview, (4032, 3024))
    portrait = _depth_size(model, preview, (3024, 4032))
    assert portrait.peak_vram_bytes.expected > 2 * landscape.peak_vram_bytes.expected
    assert dict(portrait.vram_settings)["DepthMap.sgm.sgmStepXY"] == 1
    assert _depth(model, preview).peak_vram_bytes == portrait.peak_vram_bytes


def test_depth_map_requirement_follows_its_settings(library, images) -> None:
    def total(stage=Stage.S3, overrides=None, megapixels=REF_MP):
        return sum(_plan_mb(library, images, stage, overrides, megapixels))

    base = total()
    assert total(megapixels=REF_MP * 2) > base
    assert total(overrides={"DepthMap.maxTCams": 20}) == pytest.approx(
        base + IMAGES_MB * 10 / 11, abs=0.01
    )
    assert total(overrides={"DepthMap.sgm.sgmMaxDepths": 3000}) > base + SGM_MB * 0.99
    assert total(overrides={"DepthMap.refine.refineStepXY": 2}) < base - REFINE_MB * 0.7
    # No tiling: one buffer for the whole downscaled image (2016 x 1512 > 1024 x 1024).
    assert total(overrides={"DepthMap.tiling.tileBufferWidth": -1}) > base * 1.4


def test_the_forced_oom_logs_input_images_are_its_mipmaps(model, library, images) -> None:
    logged = first_tile_requirement_bytes((FIXTURES / "depthmap-out-of-gpu-memory.log").read_text())
    assert logged == round(4364.99 * MIB)
    assert IMAGES_MB * 4 == pytest.approx(1534.89, abs=0.01)


def test_depth_map_is_admitted_on_its_share_of_free_memory(model, library, images) -> None:
    depth = _depth(model, config(library, images, Stage.S3))
    assert depth.admission_free_bytes == pytest.approx(depth.peak_vram_bytes.upper / 0.8, rel=1e-3)


def test_gpu_sift_vram_follows_the_pixels_sift_processes(model, library, images) -> None:
    def peak(overrides=None, megapixels=REF_MP):
        configuration = config(library, images, Stage.S1, GPU_SIFT | (overrides or {}))
        fe = _node(_run(model, configuration, megapixels=megapixels), "FeatureExtraction_1")
        return fe.peak_vram_bytes.expected / MIB

    assert peak() == pytest.approx(1391)
    assert peak(megapixels=24) == pytest.approx(1391 * 24 / REF_MP)
    # 6 MP and less are upscaled one octave: four times the pixels.
    assert peak(megapixels=6) == pytest.approx(1391 * 24 / REF_MP)
    assert peak({"FeatureExtraction.describerQuality": "ultra"}) == pytest.approx(1391 * 4)


def test_scaled_gpu_sift_gets_a_wider_bound(model, library, images) -> None:
    configuration = config(library, images, Stage.S1, GPU_SIFT)
    at_reference = _node(_run(model, configuration), "FeatureExtraction_1")
    scaled = _node(_run(model, configuration, megapixels=24), "FeatureExtraction_1")
    assert _spread(scaled.peak_vram_bytes) > _spread(at_reference.peak_vram_bytes)


def test_a_coarser_setting_is_capped_by_the_seeds_reference_bound(model, library, images) -> None:
    coarser = _depth(model, config(library, images, Stage.S3, {"DepthMap.maxTCams": 5}))
    full = _depth(model, config(library, images, Stage.S3))
    assert coarser.peak_vram_bytes.expected < full.peak_vram_bytes.expected
    assert coarser.peak_vram_bytes.upper <= full.peak_vram_bytes.upper


def test_the_single_tile_preview_is_not_capped_by_the_full_runs_bound(
    model, library, images
) -> None:
    # A coarser downscale that makes SGM finer needs more than the full run: no cap applies.
    preview = _depth(model, config(library, images, Stage.S2))
    full = _depth(model, config(library, images, Stage.S3))
    assert dict(preview.vram_settings)["DepthMap.sgm.sgmStepXY"] == 1
    assert preview.peak_vram_bytes.expected > full.peak_vram_bytes.expected
    assert "capped" not in preview.vram_basis
    assert preview.peak_vram_bytes.upper >= 947.798 * MIB  # the fixture's logged requirement


def test_raised_settings_without_a_model_are_not_admitted_without_a_measurement(
    model, library, images
) -> None:
    for overrides in (
        {"FeatureExtraction.describerPreset": "high"},
        {"FeatureExtraction.maxNbFeatures": 50_000},
    ):
        configuration = config(library, images, Stage.S1, GPU_SIFT | overrides)
        fe = _node(_run(model, configuration), "FeatureExtraction_1")
        assert fe.unmeasured and fe.peak_vram_bytes.upper >= 4096 * MIB
        assert "not admitted on the GPU without a measurement" in fe.vram_basis
        learned = _learn(
            model,
            configuration,
            1,
            {"FeatureExtraction_1": 3.0},
            {"FeatureExtraction_1": 1500 * MIB},
        )
        measured = _node(_run(learned, configuration), "FeatureExtraction_1")
        assert not measured.unmeasured and measured.peak_vram_bytes.upper < 4096 * MIB
    lower = config(library, images, Stage.S1, GPU_SIFT | {"FeatureExtraction.maxNbFeatures": 5_000})
    assert not _node(_run(model, lower), "FeatureExtraction_1").unmeasured


@pytest.mark.parametrize("megapixels", [REF_MP, 24.0])
@pytest.mark.parametrize("stage", [Stage.S2, Stage.S3])
def test_cold_start_depth_map_runs_are_admitted_on_enzo(
    model, library, images, megapixels, stage
) -> None:
    # enzo's desktop leaves ~2130 MiB free.
    run = _run(model, config(library, images, stage), megapixels)
    admit = vram_admission(run, probe=lambda: _gpu(2130))
    assert admit(_experiment(config(library, images, stage)), run.estimate) == ()


def test_cold_start_gpu_sift_at_its_reference_is_admitted_on_enzo(model, library, images) -> None:
    configuration = config(library, images, Stage.S1, GPU_SIFT)
    run = _run(model, configuration)
    assert (
        vram_admission(run, probe=lambda: _gpu(2130))(_experiment(configuration), run.estimate)
        == ()
    )


# --- learning -------------------------------------------------------------------------------


def test_uncertainty_narrows_as_consistent_runs_are_recorded(model, library, images) -> None:
    configuration = config(library, images, Stage.S3)
    before = _depth(model, configuration)
    disk_before = _run(model, configuration).estimate.disk_bytes
    # Runs a little slower than the seed predicts: consistent with it, and with each other.
    seconds = {"DepthMap_1": before.seconds.expected * 1.2, "Meshing_1": 5.0}
    disk = round(_observe(model, configuration, seconds, disk=1).disk_predicted_bytes)
    requirement = {"DepthMap_1": round(FIRST_TILE_MB * MIB)}
    learned, spreads = model, []
    for _ in range(4):
        learned = learned.with_history(
            _observe(learned, configuration, seconds, disk=disk, vram_requirement_bytes=requirement)
        )
        depth = _depth(learned, configuration)
        spreads.append(
            (
                _spread(depth.seconds),
                _spread(depth.peak_vram_bytes),
                _spread(_run(learned, configuration).estimate.disk_bytes),
            )
        )
    first = (_spread(before.seconds), _spread(before.peak_vram_bytes), _spread(disk_before))
    for earlier, later in zip([first, *spreads], spreads, strict=False):
        assert all(lat < ear for lat, ear in zip(later, earlier, strict=True))
    depth = _depth(learned, configuration)
    assert before.seconds.expected < depth.seconds.expected < seconds["DepthMap_1"]
    assert depth.peak_vram_bytes.expected == pytest.approx(FIRST_TILE_MB * MIB)
    assert depth.observations == depth.vram_observations == 4


def test_a_logged_requirement_moves_the_estimate(model, library, images) -> None:
    configuration = config(library, images, Stage.S3)
    learned = _learn(
        model,
        configuration,
        5,
        {"DepthMap_1": 30.0},
        vram_requirement_bytes={"DepthMap_1": 700 * MIB},
    )
    assert _depth(learned, configuration).peak_vram_bytes.expected == pytest.approx(
        700 * MIB, rel=0.05
    )


def test_depth_map_peaks_are_kept_but_never_taken_as_requirements(model, library, images) -> None:
    # Task 18 on enzo: an S2 DepthMap at downscale 4 rose ~1.8 GiB with 2950 MiB free.
    preview = config(library, images, Stage.S2)
    observation = _observe(
        model, preview, {"DepthMap_1": 12.0}, {"DepthMap_1": 1843 * MIB}, free=2950 * MIB
    )
    (depth,) = (o for o in observation.nodes if o.node == "DepthMap_1")
    assert (depth.peak_vram_bytes, depth.vram_free_at_start_bytes) == (1843 * MIB, 2950 * MIB)
    learned = _learn(
        model, preview, 3, {"DepthMap_1": 12.0}, {"DepthMap_1": 1843 * MIB}, free=2950 * MIB
    )
    assert _depth(learned, preview).peak_vram_bytes == _depth(model, preview).peak_vram_bytes
    run = _run(learned, preview)
    assert vram_admission(run, probe=lambda: _gpu(2130))(_experiment(preview), run.estimate) == ()


def test_gpu_sift_learns_its_peaks(model, library, images) -> None:
    configuration = config(library, images, Stage.S1, GPU_SIFT)
    learned = _learn(
        model, configuration, 5, {"FeatureExtraction_1": 3.0}, {"FeatureExtraction_1": 1200 * MIB}
    )
    fe = _node(_run(learned, configuration), "FeatureExtraction_1")
    assert fe.peak_vram_bytes.expected == pytest.approx(1200 * MIB, rel=0.05)


def test_spread_never_collapses_below_its_floor(model, library, images) -> None:
    configuration = config(library, images, Stage.S1)
    learned = _learn(model, configuration, 50, {"FeatureMatching_1": 3.0})
    assert _spread(_node(_run(learned, configuration), "FeatureMatching_1").seconds) > 1.1


def test_disagreeing_runs_widen_the_spread(model, library, images) -> None:
    configuration = config(library, images, Stage.S1)
    agree = _learn(model, configuration, 4, {"FeatureMatching_1": 3.0})
    disagree = model
    for seconds in (0.5, 30.0, 0.5, 30.0):
        disagree = _learn(disagree, configuration, 1, {"FeatureMatching_1": seconds})
    a = _node(_run(agree, configuration), "FeatureMatching_1")
    d = _node(_run(disagree, configuration), "FeatureMatching_1")
    assert _spread(d.seconds) > _spread(a.seconds)


def test_observed_rates_transfer_across_image_counts(model, library, images) -> None:
    four = config(library, images, Stage.S2)
    two = config(library, images[:2], Stage.S2)
    learned = _learn(model, four, 3, {"DepthMap_1": 40.0})
    on_four, on_two = _depth(learned, four).seconds, _depth(learned, two).seconds
    assert on_four.expected > _depth(model, four).seconds.expected
    assert on_two.expected == pytest.approx(on_four.expected / 2)


def test_gpu_and_cpu_feature_extraction_learn_separately(model, library, images) -> None:
    cpu = config(library, images, Stage.S1)
    gpu = config(library, images, Stage.S1, GPU_SIFT)
    learned = _learn(model, cpu, 3, {"FeatureExtraction_1": 100.0})
    assert _node(_run(learned, gpu), "FeatureExtraction_1") == _node(
        _run(model, gpu), "FeatureExtraction_1"
    )


def test_preview_requirements_never_lower_the_full_runs_bound(model, library, images) -> None:
    preview = config(library, images, Stage.S2)
    full = config(library, images, Stage.S3)
    learned = _learn(
        model, preview, 5, {"DepthMap_1": 10.0}, vram_requirement_bytes={"DepthMap_1": 700 * MIB}
    )
    assert _depth(learned, full).peak_vram_bytes == _depth(model, full).peak_vram_bytes
    assert _depth(learned, preview).peak_vram_bytes.expected < 760 * MIB


def test_a_coarser_key_borrows_a_finer_runs_bound(model, library, images) -> None:
    finer = config(library, images, Stage.S3, {"DepthMap.maxTCams": 20})
    coarser = config(library, images, Stage.S3, {"DepthMap.maxTCams": 15})
    learned = _learn(
        model, finer, 4, {"DepthMap_1": 40.0}, vram_requirement_bytes={"DepthMap_1": 700 * MIB}
    )
    borrowed = _depth(learned, coarser)
    assert borrowed.peak_vram_bytes.upper < _depth(model, coarser).peak_vram_bytes.upper
    assert "capped" in borrowed.vram_basis
    assert borrowed.peak_vram_bytes.upper <= _depth(learned, finer).peak_vram_bytes.upper


def test_vram_learns_per_megapixel_bucket(model, library, images) -> None:
    configuration = config(library, images, Stage.S3)
    learned = _learn(
        model,
        configuration,
        4,
        {"DepthMap_1": 30.0},
        megapixels=6.0,
        vram_requirement_bytes={"DepthMap_1": 500 * MIB},
    )
    assert _depth(learned, configuration, 6.0).vram_observations == 4
    big = _depth(learned, configuration, 24.0)
    assert big.vram_observations == 0
    assert big.peak_vram_bytes == _depth(model, configuration, 24.0).peak_vram_bytes


# --- out of GPU memory ----------------------------------------------------------------------


def _oom(model, configuration, free_mib, **kw):
    return _observe(
        model,
        configuration,
        {"PrepareDenseScene_1": 2.0},
        failure=OOM,
        complete=False,
        free=free_mib * MIB,
        **kw,
    )


def _admits(model, configuration, free_mib) -> tuple[str, ...]:
    run = _run(model, configuration)
    return vram_admission(run, probe=lambda: _gpu(free_mib))(
        _experiment(configuration), run.estimate
    )


def test_an_oom_without_a_logged_requirement_blocks_a_retry_until_more_is_free(
    model, library, images
) -> None:
    preview = config(library, images, Stage.S2)
    observation = _oom(model, preview, 2130)
    (depth,) = (o for o in observation.nodes if o.node == "DepthMap_1")
    assert (depth.seconds, depth.peak_vram_bytes, depth.oom_free_bytes) == (None, None, 2130 * MIB)
    learned = model.with_history(observation)
    # Not a VRAM estimate: the requirement is unchanged, the basis names the failure.
    estimate = _depth(learned, preview)
    assert estimate.peak_vram_bytes == _depth(model, preview).peak_vram_bytes
    assert estimate.oom_free_bytes == 2130 * MIB and "ran out of GPU memory" in estimate.vram_basis
    (problem,) = _admits(learned, preview, 2130)
    assert "ran out of GPU memory" in problem and "2130 MiB free" in problem
    assert _admits(learned, preview, 2300)
    assert _admits(learned, preview, 2600) == ()


def test_after_an_s2_oom_s3_is_admitted_once_free_vram_is_clearly_higher(
    model, library, images
) -> None:
    learned = model.with_history(_oom(model, config(library, images, Stage.S2, SMALL_TILES), 2130))
    full = config(library, images, Stage.S3)
    assert _admits(learned, full, 2130)
    assert _admits(learned, full, 2600) == ()
    # A coarser key than the failure's is not blocked.
    coarser = config(library, images, Stage.S2, {"DepthMap.downscale": 8})
    assert _admits(learned, coarser, 2130) == ()


def test_a_later_completed_run_at_least_as_demanding_supersedes_an_oom(
    model, library, images
) -> None:
    preview = config(library, images, Stage.S2, SMALL_TILES)
    full = config(library, images, Stage.S3)
    learned = model.with_history(_oom(model, preview, 2130))
    learned = learned.with_history(_observe(learned, full, {"DepthMap_1": 30.0}, free=2600 * MIB))
    assert _depth(learned, preview).oom_free_bytes is None
    assert _admits(learned, preview, 2130) == ()


def test_an_oom_with_a_logged_requirement_is_learned_as_the_requirement(
    model, library, images
) -> None:
    full = config(library, images, Stage.S3)
    observation = _oom(model, full, 1500, vram_requirement_bytes={"DepthMap_1": 2000 * MIB})
    (depth,) = (o for o in observation.nodes if o.node == "DepthMap_1")
    assert (depth.vram_requirement_bytes, depth.oom_free_bytes) == (2000 * MIB, None)
    learned = model.with_history(observation)
    assert _depth(learned, full).peak_vram_bytes.expected == pytest.approx(
        math.sqrt(FIRST_TILE_MB * 2000) * MIB, rel=1e-3
    )


def test_an_oom_whose_logged_requirement_fitted_still_blocks_a_like_retry(
    model, library, images
) -> None:
    full = config(library, images, Stage.S3)
    # 900 MiB fits 80% of 2130 MiB, so the requirement does not explain the failure.
    observation = _oom(model, full, 2130, vram_requirement_bytes={"DepthMap_1": 900 * MIB})
    (depth,) = (o for o in observation.nodes if o.node == "DepthMap_1")
    assert (depth.vram_requirement_bytes, depth.oom_free_bytes) == (900 * MIB, 2130 * MIB)
    learned = model.with_history(observation)
    assert _admits(learned, full, 2130)
    assert _admits(learned, full, 2600) == ()


def test_an_oom_with_no_free_vram_measurement_is_noted(model, library, images) -> None:
    observation = _observe(
        model,
        config(library, images, Stage.S2),
        {"PrepareDenseScene_1": 2.0},
        failure=OOM,
        complete=False,
    )
    assert [o.node for o in observation.nodes] == ["PrepareDenseScene_1"]
    assert any("free VRAM at start is unknown" in n for n in observation.notes)


# --- what a run teaches ---------------------------------------------------------------------


def test_reused_nodes_figures_are_not_learned(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    observation = _observe(
        model,
        configuration,
        {"FeatureExtraction_1": 20.0, "DepthMap_1": 10.0},
        computed=("DepthMap_1",),
    )
    assert [n.node for n in observation.nodes] == ["DepthMap_1"]
    assert _observe(model, configuration, {"DepthMap_1": 1.0}, computed=()).notes


def test_cpu_nodes_vram_figures_are_ignored(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    observation = _observe(
        model,
        configuration,
        {"Meshing_1": 10.0, "DepthMap_1": 5.0},
        {"Meshing_1": 500 * MIB, "DepthMap_1": 1000 * MIB},
    )
    by_node = {n.node: n for n in observation.nodes}
    assert by_node["Meshing_1"].peak_vram_bytes is None
    assert by_node["DepthMap_1"].peak_vram_bytes == 1000 * MIB


def test_recording_a_gpu_node_needs_the_image_size(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    with pytest.raises(MegapixelsRequiredError):
        _observe(model, configuration, {"DepthMap_1": 10.0}, megapixels=None)
    lenient = _observe(model, configuration, {"DepthMap_1": 10.0}, megapixels=None, strict=False)
    (depth,) = lenient.nodes
    assert depth.seconds == 10.0 and depth.vram_settings == ()
    assert any("VRAM not learned" in n for n in lenient.notes)


def test_run_facts_refuse_a_gpu_run_without_an_image_size(library, images) -> None:
    configuration = config(library, images, Stage.S2)
    result = _result({"DepthMap_1": 1.0})
    with pytest.raises(MegapixelsRequiredError, match="DepthMap_1"):
        RunFacts.for_run(configuration, result, megapixels=None)
    sparse = _result({"FeatureMatching_1": 1.0}, computed=("FeatureMatching_1",))
    assert RunFacts.for_run(configuration, sparse, megapixels=None).megapixels is None
    facts = RunFacts.for_run(
        configuration, result, megapixels=12.0, vram_requirement_bytes={"DepthMap_1": 5}
    )
    assert facts.vram_requirement_bytes == (("DepthMap_1", 5),)


def test_the_failing_nodes_figures_are_not_learned(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    observation = _observe(
        model,
        configuration,
        {"DepthMap_1": 3.0, "PrepareDenseScene_1": 2.0},
        disk=5 * 10**8,
        failure=Failure(failure_class="other", message="crash", node="DepthMap_1"),
        complete=False,
    )
    assert [n.node for n in observation.nodes] == ["PrepareDenseScene_1"]
    assert observation.disk_bytes is None


def test_disk_learns_a_run_level_ratio_over_the_computed_nodes(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    run = _run(model, configuration)
    predicted = sum(
        n.disk_bytes.expected for n in run.nodes if n.node in ("DepthMap_1", "DepthMapFilter_1")
    )
    observation = _observe(
        model,
        configuration,
        {"DepthMap_1": 10.0, "DepthMapFilter_1": 2.0},
        disk=round(predicted * 2),
    )
    assert observation.disk_predicted_bytes == pytest.approx(predicted)
    learned = model.with_history(observation, observation, observation)
    ratio = (
        _run(learned, configuration).estimate.disk_bytes.expected / run.estimate.disk_bytes.expected
    )
    assert 1.5 < ratio < 2.0


def _record(configuration, number=1) -> ExperimentRecord:
    return ExperimentRecord(
        id=number,
        created_at=datetime(2026, 10, 1, tzinfo=UTC),
        hypothesis=Hypothesis(change="baseline", expectation="cameras register"),
        configuration=configuration,
        image_sha256=tuple((i, "0" * 64) for i in configuration.images),
    )


def _finished(model, configuration, state, result, failure=None, number=1) -> Experiment:
    estimate = model.estimate(configuration, megapixels=REF_MP)
    start = StartRecord(
        estimate=estimate, spend=estimate.spend(), projected=BudgetUsage(), free_after_bytes=0
    )
    at = datetime(2026, 10, 1, tzinfo=UTC)
    path = [ExperimentState.QUEUED, ExperimentState.RUNNING, state]
    steps = tuple(
        Step(seq=i, timestamp=at, actor="server", action="t", previous=p, state=s)
        for i, (p, s) in enumerate(zip([ExperimentState.PROPOSED, *path], path, strict=False))
    )
    return Experiment(
        record=_record(configuration, number),
        state=state,
        steps=steps,
        start=start,
        result=result,
        failure=failure,
    )


def test_history_comes_from_finished_runs_and_their_results(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    ok = _finished(
        model, configuration, ExperimentState.SUCCEEDED, _result({"DepthMap_1": 10.0}, disk=10**8)
    )
    failed = _finished(
        model,
        configuration,
        ExperimentState.FAILED,
        _result({"PrepareDenseScene_1": 2.0}, disk=10**8, free=900 * MIB),
        OOM,
        number=2,
    )
    no_size = _finished(
        model, configuration, ExperimentState.SUCCEEDED, _result({"DepthMap_1": 7.0}), number=4
    )
    proposed = Experiment(record=_record(configuration, 3))
    facts = {1: RunFacts(megapixels=REF_MP), 2: RunFacts(megapixels=REF_MP)}
    history = history_from(model, [ok, failed, proposed, no_size], lambda e: facts.get(e.id))
    assert [[n.node for n in h.nodes] for h in history] == [
        ["DepthMap_1"],
        ["PrepareDenseScene_1", "DepthMap_1"],
        ["DepthMap_1"],
    ]
    assert [h.disk_bytes for h in history] == [10**8, None, None]
    assert history[1].nodes[1].oom_free_bytes == 900 * MIB
    # The record without an image size keeps its seconds; its VRAM is skipped and noted.
    assert history[2].nodes[0].seconds == 7.0 and history[2].nodes[0].vram_settings == ()
    assert any(n.startswith("experiment 4: DepthMap_1: VRAM not learned") for n in history[2].notes)


def test_the_results_own_vram_requirement_is_learned_without_run_facts(
    model, library, images
) -> None:
    configuration = config(library, images, Stage.S2)
    logged = RunResult.model_validate(
        {
            **_result({"DepthMap_1": 10.0}, free=2000 * MIB).model_dump(),
            "vram_requirement_bytes": {"DepthMap_1": 700 * MIB},
        }
    )
    (depth,) = model.observe(configuration, logged, megapixels=REF_MP).nodes
    assert depth.vram_requirement_bytes == 700 * MIB
    assert depth.vram_free_at_start_bytes == 2000 * MIB
    # An explicitly given requirement (a log parsed later) still wins.
    (depth,) = model.observe(
        configuration,
        logged,
        megapixels=REF_MP,
        vram_requirement_bytes={"DepthMap_1": 800 * MIB},
    ).nodes
    assert depth.vram_requirement_bytes == 800 * MIB
    ok = _finished(model, configuration, ExperimentState.SUCCEEDED, logged)
    (run,) = history_from(model, [ok], lambda e: RunFacts(megapixels=REF_MP))
    assert run.nodes[0].vram_requirement_bytes == 700 * MIB


def test_an_unreadable_record_is_noted_not_fatal(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    ok = _finished(model, configuration, ExperimentState.SUCCEEDED, _result({"DepthMap_1": 10.0}))
    other = model.model_copy(
        update={"seed": model.seed.model_copy(update={"nodes": model.seed.nodes[:1]})}
    )
    (run,) = history_from(other, [ok], lambda e: RunFacts(megapixels=REF_MP))
    assert run.nodes == () and run.notes[0].startswith("experiment 1: not learned")


def test_a_learned_model_round_trips_through_json(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    learned = _learn(
        model, configuration, 1, {"DepthMap_1": 10.0}, vram_requirement_bytes={"DepthMap_1": MIB}
    )
    learned = learned.with_history(_oom(learned, configuration, 2000))
    assert CostModel.model_validate_json(learned.model_dump_json()) == learned


# --- admission ------------------------------------------------------------------------------


def _gpu(free_mib: float, total_mib: int = 4096) -> GpuMemory:
    return GpuMemory(
        index=0,
        name="NVIDIA GeForce GTX 980",
        total_bytes=total_mib * MIB,
        used_bytes=round((total_mib - free_mib) * MIB),
        free_bytes=round(free_mib * MIB),
    )


def _experiment(configuration) -> Experiment:
    return Experiment(record=_record(configuration))


def test_admission_allows_a_run_that_fits_free_vram_with_the_margin(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    run = _run(model, configuration)
    free = math.ceil(_depth(model, configuration).admission_free_bytes / MIB) + 256
    admit = vram_admission(run, probe=lambda: _gpu(free), margin_bytes=256 * MIB)
    assert admit(_experiment(configuration), run.estimate) == ()
    assert vram_admission(run, probe=lambda: _gpu(free - 2))(
        _experiment(configuration), run.estimate
    )


def test_admission_refuses_when_the_desktop_holds_too_much(model, library, images) -> None:
    configuration = config(library, images, Stage.S3)
    (problem,) = _admits(model, configuration, 1200)
    assert "DepthMap_1" in problem and "1200 MiB free" in problem
    assert "DepthMap.downscale" in problem


def test_admission_names_the_gpu_nodes_actually_estimated(model, library, images) -> None:
    sparse = config(library, images, Stage.S1, GPU_SIFT)
    full = config(library, images, Stage.S3, GPU_SIFT)
    run = _run(model, full, cached_nodes=candidate_cached_nodes([sparse]))
    (problem,) = vram_admission(run, probe=lambda: _gpu(100))(_experiment(full), run.estimate)
    assert "DepthMap_1" in problem and "FeatureExtraction_1" not in problem
    (problem,) = _admits(model, sparse, 800)
    assert "FeatureExtraction_1" in problem and "forceCpuExtraction" in problem


def test_an_unmeasured_setting_is_refused_plainly_without_probing(model, library, images) -> None:
    def probe() -> GpuMemory:
        raise AssertionError("probed")

    configuration = config(
        library, images, Stage.S1, GPU_SIFT | {"FeatureExtraction.describerPreset": "ultra"}
    )
    run = _run(model, configuration)
    (problem,) = vram_admission(run, probe=probe)(_experiment(configuration), run.estimate)
    assert "not admitted on the GPU" in problem and "never been measured" in problem
    assert "forceCpuExtraction on to extract on the CPU" in problem
    assert "admission override reason" in problem
    assert "until measured" not in problem


def test_the_margin_is_configurable(model, library, images) -> None:
    configuration = config(library, images, Stage.S2)
    run = _run(model, configuration)
    free = math.ceil(_depth(model, configuration).admission_free_bytes / MIB) + 100
    experiment = _experiment(configuration)
    assert (
        vram_admission(run, probe=lambda: _gpu(free), margin_bytes=64 * MIB)(
            experiment, run.estimate
        )
        == ()
    )
    assert vram_admission(run, probe=lambda: _gpu(free), margin_bytes=512 * MIB)(
        experiment, run.estimate
    )


def test_a_cpu_only_run_is_admitted_without_probing(model, library, images) -> None:
    def probe() -> GpuMemory:
        raise AssertionError("probed")

    configuration = config(library, images, Stage.S1)
    run = _run(model, configuration)
    assert vram_admission(run, probe=probe)(_experiment(configuration), run.estimate) == ()


def test_a_failed_probe_is_a_refusal_not_a_crash(model, library, images) -> None:
    def probe() -> GpuMemory:
        raise VramProbeError("nvidia-smi was not found")

    configuration = config(library, images, Stage.S2)
    run = _run(model, configuration)
    (problem,) = vram_admission(run, probe=probe)(_experiment(configuration), run.estimate)
    assert "nvidia-smi was not found" in problem and "cannot measure free GPU memory" in problem


def test_admission_raises_on_an_estimate_it_was_not_built_from(model, library, images) -> None:
    preview = config(library, images, Stage.S2)
    full = config(library, images, Stage.S3)
    admit = vram_admission(_run(model, preview), probe=lambda: _gpu(4000))
    with pytest.raises(AdmissionMismatchError, match="another estimate"):
        admit(_experiment(full), _run(model, full).estimate)
    with pytest.raises(AdmissionMismatchError, match="another estimate"):
        admit(_experiment(preview), _run(model, full).estimate)


def test_an_admission_override_cannot_pass_a_mismatched_estimate(
    job, library, images, policy, model
) -> None:
    preview = config(library, images, Stage.S2)
    propose(job, preview)
    stale = _run(model, config(library, images, Stage.S3))
    with pytest.raises(AdmissionMismatchError):
        start_experiment(
            job,
            1,
            _run(model, preview).estimate,
            policy=policy,
            reason="preview",
            free_space=lambda _: 500 * 10**9,
            job_bytes=0,
            admission=vram_admission(stale, probe=lambda: _gpu(4000)),
            admission_override_reason="measuring it",
        )
    assert get_experiment(job, 1).state == ExperimentState.PROPOSED


def _start(job, policy, model, configuration, free_mib, **kw):
    run = _run(model, configuration)
    return start_experiment(
        job,
        1,
        run.estimate,
        policy=policy,
        reason="preview",
        free_space=kw.pop("free_space", lambda _: 500 * 10**9),
        job_bytes=0,
        admission=vram_admission(run, probe=lambda: _gpu(free_mib)),
        **kw,
    )


def test_admission_refuses_a_start_through_the_hook(job, library, images, policy, model) -> None:
    configuration = config(library, images, Stage.S2)
    propose(job, configuration)
    with pytest.raises(StartRefusedError, match=r"\[admission\]"):
        _start(job, policy, model, configuration, 500)
    with pytest.raises(StartRefusedError, match=r"\[admission\]"):
        _start(job, policy, model, configuration, 500, admission_override_reason="  ")


def test_an_admission_override_starts_the_run_and_is_recorded(
    job, library, images, policy, model
) -> None:
    configuration = config(library, images, Stage.S2)
    propose(job, configuration)
    started = _start(
        job,
        policy,
        model,
        configuration,
        500,
        admission_override_reason="the user closed the game; measuring at this setting",
    )
    assert started.state == ExperimentState.QUEUED
    assert started.start.admission_override_reason.startswith("the user closed the game")
    (problem,) = started.start.admission_overridden
    assert "500 MiB free" in problem
    assert get_experiment(job, 1).start == started.start


def test_an_admission_override_does_not_override_the_disk_floor(
    job, library, images, policy, model
) -> None:
    configuration = config(library, images, Stage.S2)
    propose(job, configuration)
    run = _run(model, configuration)
    check = check_start(
        job,
        1,
        run.estimate,
        policy=policy,
        free_space=lambda _: 0,
        job_bytes=0,
        admission=vram_admission(run, probe=lambda: _gpu(500)),
        admission_override_reason="measuring it",
    )
    assert [r.rule for r in check.refusals] == ["disk"]
    assert len(check.admission_warnings) == 1


def test_a_start_without_admission_problems_records_no_override(
    job, library, images, policy, model
) -> None:
    configuration = config(library, images, Stage.S2)
    propose(job, configuration)
    started = _start(
        job, policy, model, configuration, 4000, admission_override_reason="just in case"
    )
    assert started.start.admission_override_reason is None
    assert started.start.admission_overridden == ()


# --- nvidia-smi -----------------------------------------------------------------------------


def _runner(stdout="", returncode=0, stderr="", raises=None):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if raises is not None:
            raise raises
        return subprocess.CompletedProcess(args, returncode, stdout, stderr)

    run.calls = calls  # type: ignore[attr-defined]
    return run


def test_nvidia_smi_is_parsed() -> None:
    run = _runner("0, NVIDIA GeForce GTX 980, 4096, 1966, 2130\n")
    memory = nvidia_smi_probe(run=run)
    assert memory == GpuMemory(
        index=0,
        name="NVIDIA GeForce GTX 980",
        total_bytes=4096 * MIB,
        used_bytes=1966 * MIB,
        free_bytes=2130 * MIB,
    )
    ((args, kwargs),) = run.calls
    assert args[0] == "nvidia-smi" and "--format=csv,noheader,nounits" in args
    assert kwargs["timeout"] > 0


def test_nvidia_smi_picks_the_requested_gpu_and_tolerates_commas_and_blank_lines() -> None:
    out = "\n0, GPU A, 4096, 100, 3996\n1, Odd, Name, 8192, 192, 8000\n\n"
    assert nvidia_smi_probe(run=_runner(out), gpu=1).name == "Odd, Name"
    assert nvidia_smi_probe(run=_runner(out), gpu=1).free_bytes == 8000 * MIB


@pytest.mark.parametrize(
    ("run", "message"),
    [
        (_runner(raises=FileNotFoundError("nvidia-smi")), "nvidia-smi was not found"),
        (_runner(raises=subprocess.TimeoutExpired("nvidia-smi", 10)), "timed out"),
        (
            _runner(returncode=9, stderr="NVIDIA-SMI has failed because it couldn't communicate"),
            "couldn't communicate",
        ),
        (_runner(""), "no GPU 0"),
        (_runner("0, GTX 980, [N/A], [N/A], [N/A]\n"), "could not read"),
        (_runner("garbage\n"), "could not read"),
        (_runner("1, GTX 980, 4096, 1966, 2130\n"), "no GPU 0"),
    ],
)
def test_nvidia_smi_problems_are_probe_errors(run, message) -> None:
    with pytest.raises(VramProbeError, match=message):
        nvidia_smi_probe(run=run)
