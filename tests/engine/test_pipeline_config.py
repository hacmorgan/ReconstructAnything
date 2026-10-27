import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from reconstruct_anything.capture import (
    create_selection,
    load_image_set,
    prepare_working_copies,
    working_copy_path,
)
from reconstruct_anything.engine.catalogue import load_catalogue
from reconstruct_anything.engine.fingerprint import FINGERPRINT_SCHEME
from reconstruct_anything.engine.pipeline_config import (
    MaskSetInput,
    ObjectFrameBounds,
    Override,
    PipelineConfigError,
    PipelineConfiguration,
    configure_for_job,
    configure_pipeline,
    invalidated_nodes,
    invalidated_stages,
    mask_set_digest,
    mask_set_folder,
    mask_set_input,
    mask_set_problem,
)
from reconstruct_anything.engine.recipes import ComposedRecipes, load_recipe_library
from reconstruct_anything.engine.stages import (
    NODES,
    PIPELINE,
    RESOLUTION_PARAMETERS,
    STAGE_SETTINGS,
    Stage,
    nodes_for,
    stage_of,
)
from reconstruct_anything.job import Job

S1_NODES = (
    "CameraInit_1",
    "FeatureExtraction_1",
    "ImageMatching_1",
    "FeatureMatching_1",
    "StructureFromMotion_1",
    "ConvertSfMFormat_1",
    "ConvertSfMFormat_2",
)
DENSE_NODES = (
    "PrepareDenseScene_1",
    "DepthMap_1",
    "DepthMapFilter_1",
    "Meshing_1",
    "MeshFiltering_1",
)


@pytest.fixture(scope="module")
def library():
    return load_recipe_library()


@pytest.fixture
def images(tmp_path: Path) -> list[Path]:
    folder = tmp_path / "job" / "images"
    folder.mkdir(parents=True)
    paths = []
    for i in range(3):
        path = folder / f"IMG_{i}.JPG"
        path.write_bytes(b"jpeg %d" % i)
        paths.append(path)
    return paths


def _compose(library, *ids: str) -> ComposedRecipes:
    return library.compose(list(ids))


def _config(
    library,
    images: Sequence[Path],
    stage: Stage | str = Stage.S2,
    recipes: Sequence[str] = (),
    overrides: Sequence[Override] = (),
    **kwargs: Any,
) -> PipelineConfiguration:
    return configure_pipeline(
        stage, _compose(library, *recipes), images, overrides=overrides, **kwargs
    )


def _override(path: str, value: Any, **kwargs: Any) -> Override:
    return Override(path=path, value=value, reason="Testing.", **kwargs)


def _publish_masks(masks_dir: Path, name: str = "subject", content: bytes = b"mask") -> Path:
    """Write masks the way Masking must: a staging folder renamed to `<name>/<digest>`."""
    staging = masks_dir / f".{name}.staging"
    staging.mkdir(parents=True)
    (staging / "1.png").write_bytes(content)
    (staging / "2.png").write_bytes(content + b"2")
    folder = masks_dir / name / mask_set_digest(staging)
    folder.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(folder)
    return folder


def _mask(folder: Path) -> MaskSetInput:
    return MaskSetInput(name=folder.parent.name, digest=folder.name, folder=str(folder))


def _setting(config: PipelineConfiguration, path: str):
    return next(s for s in config.settings if s.path == path)


# --- stages ---------------------------------------------------------------------------------


def test_stage_node_sets_follow_spike_two() -> None:
    assert [n.name for n in nodes_for(Stage.S1)] == list(S1_NODES)
    assert [n.name for n in nodes_for(Stage.S2)] == [*S1_NODES, *DENSE_NODES]
    assert nodes_for(Stage.S3) == nodes_for(Stage.S2)
    assert [n.name for n in nodes_for(Stage.S4)] == [*S1_NODES, *DENSE_NODES, "Texturing_1"]
    assert "Publish_1" not in NODES


def test_node_names_are_type_and_index() -> None:
    for node in PIPELINE:
        node_type, _, index = node.name.rpartition("_")
        assert node_type == node.type
        assert index == ("2" if node.name == "ConvertSfMFormat_2" else "1")


def test_converts_write_json_and_ply_from_sfm() -> None:
    assert NODES["ConvertSfMFormat_1"].values == {"fileExt": "json"}
    assert NODES["ConvertSfMFormat_2"].values == {"fileExt": "ply"}
    assert NODES["ConvertSfMFormat_1"].links["input"].node == "StructureFromMotion_1"


def test_links_point_at_earlier_nodes_with_real_attributes() -> None:
    catalogue = load_catalogue()
    seen: set[str] = set()
    for node in PIPELINE:
        for attribute, link in node.links.items():
            catalogue.parameter(f"{node.type}.{attribute}")
            for target in link if isinstance(link, tuple) else (link,):
                assert target.node in seen
                catalogue.parameter(f"{NODES[target.node].type}.{target.attribute}")
        seen.add(node.name)


def test_dense_nodes_belong_to_preview_or_full() -> None:
    assert stage_of("DepthMap_1", Stage.S2) is Stage.S2
    assert stage_of("DepthMap_1", Stage.S3) is Stage.S3
    assert stage_of("DepthMap_1", Stage.S4) is Stage.S3
    assert stage_of("Texturing_1", Stage.S4) is Stage.S4
    assert stage_of("StructureFromMotion_1", Stage.S3) is Stage.S1


def test_preview_settings_only_change_resolution() -> None:
    assert set(STAGE_SETTINGS) == {Stage.S2}
    assert set(STAGE_SETTINGS[Stage.S2]) <= RESOLUTION_PARAMETERS


# --- composition ----------------------------------------------------------------------------


def test_configuration_lists_its_nodes(library, images) -> None:
    config = _config(library, images, Stage.S1)
    assert config.nodes == S1_NODES
    assert config.images == tuple(str(p) for p in images)
    assert config.engine_version == "2025.1.0"


def test_stage_accepts_its_name_and_rejects_s0(library, images) -> None:
    assert _config(library, images, "S3").stage is Stage.S3
    with pytest.raises(PipelineConfigError, match="S0"):
        _config(library, images, "S0")


def test_precedence_is_base_recipe_stage_override(library, images) -> None:
    config = _config(library, images, Stage.S4, recipes=["draft"])
    assert _setting(config, "DepthMap.downscale").value == 4
    assert _setting(config, "DepthMap.downscale").source == "recipe"
    texture = _setting(config, "Texturing.colorMapping.colorMappingFileType")
    assert (texture.value, texture.source) == ("png", "pipeline")

    preview = _config(library, images, Stage.S2, recipes=["thin-structures"])
    downscale = _setting(preview, "DepthMap.downscale")
    assert (downscale.value, downscale.source) == (4, "stage")
    assert downscale.superseded == ("recipe thin-structures v1: 1",)

    chosen = _config(
        library,
        images,
        Stage.S2,
        recipes=["thin-structures"],
        overrides=[_override("DepthMap.downscale", 8)],
    )
    downscale = _setting(chosen, "DepthMap.downscale")
    assert (downscale.value, downscale.source, downscale.reason) == (8, "override", "Testing.")
    assert downscale.superseded == ("recipe thin-structures v1: 1", "stage: 4")


def test_preview_takes_the_coarser_of_its_bound_and_the_recipe(library, images) -> None:
    preview = _config(library, images, Stage.S2, recipes=["draft"])
    # draft is already as coarse as the bound, so its settings stand.
    assert _setting(preview, "DepthMap.downscale").source == "recipe"
    assert _setting(preview, "Meshing.maxPoints").source == "recipe"
    plain = _config(library, images, Stage.S2)
    assert _setting(plain, "DepthMap.downscale").value == 4
    assert _setting(plain, "Meshing.maxPoints").value == 1_000_000
    full = _config(library, images, Stage.S3)
    assert full.settings_for("DepthMap") == () and full.settings_for("Meshing") == ()


@pytest.mark.parametrize(
    ("path", "value"), [("DepthMap.downscale", 2), ("Meshing.maxPoints", 2_000_000)]
)
def test_preview_override_finer_than_its_bound_is_an_error(library, images, path, value) -> None:
    with pytest.raises(PipelineConfigError, match="target S3"):
        _config(library, images, Stage.S2, overrides=[_override(path, value)])
    _config(library, images, Stage.S3, overrides=[_override(path, value)])


def test_recipe_setting_cites_each_recipe_and_reason(library, images) -> None:
    config = _config(library, images, Stage.S3, recipes=["low-vram"])
    setting = _setting(config, "DepthMap.tiling.tileBufferWidth")
    assert setting.value == 512
    assert [r.id for r in setting.recipes] == ["low-vram"]
    assert "similarity volume" in setting.reason
    assert [r.id for r in config.recipes] == ["low-vram"]


def test_recipe_changes_beyond_the_target_stage_are_deferred_not_dropped(library, images) -> None:
    config = _config(library, images, Stage.S2, recipes=["draft"])
    deferred = {d.path: d for d in config.deferred}
    assert set(deferred) == {"Texturing.downscale", "Texturing.textureSide"}
    assert deferred["Texturing.textureSide"].stage is Stage.S4
    assert deferred["Texturing.textureSide"].recipes == ("draft",)
    assert not any(s.path.startswith("Texturing.") for s in config.settings)


def test_overrides_are_validated_against_the_catalogue(library, images) -> None:
    with pytest.raises(PipelineConfigError) as err:
        _config(
            library,
            images,
            overrides=[
                _override("DepthMap.sgm.sgmWsh", 3),
                _override("DepthMap.downscale", 3),
            ],
        )
    message = str(err.value)
    assert "DepthMap.sgm.sgmWSH" in message
    assert "DepthMap.downscale" in message and "not valid" in message


def test_out_of_range_override_needs_permission(library, images) -> None:
    with pytest.raises(PipelineConfigError, match="UI range"):
        _config(library, images, overrides=[_override("DepthMap.maxTCams", 30)])
    config = _config(
        library, images, overrides=[_override("DepthMap.maxTCams", 30, allow_out_of_range=True)]
    )
    assert _setting(config, "DepthMap.maxTCams").value == 30


def test_override_value_is_normalised(library, images) -> None:
    config = _config(library, images, overrides=[_override("DepthMap.sgm.sgmWSH", 3.0)])
    value = _setting(config, "DepthMap.sgm.sgmWSH").value
    assert value == 3 and isinstance(value, int)


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("Texturing.downscale", "S4"),
        ("Publish.inputFiles", "not part of the pipeline"),
        ("ConvertSfMFormat.fileExt", "fixed by the pipeline"),
        ("DepthMap.imagesFolder", "fixed by the pipeline"),
        ("FeatureMatching.describerTypes", "fixed by the pipeline"),
    ],
)
def test_overrides_on_absent_or_wired_inputs_are_rejected(
    library, images, path: str, message: str
) -> None:
    with pytest.raises(PipelineConfigError, match=message):
        _config(library, images, Stage.S2, overrides=[_override(path, "x")])


def test_override_given_twice_is_rejected(library, images) -> None:
    with pytest.raises(PipelineConfigError, match="more than once"):
        _config(
            library,
            images,
            overrides=[_override("DepthMap.maxTCams", 8), _override("DepthMap.maxTCams", 9)],
        )


def test_override_needs_a_reason() -> None:
    with pytest.raises(ValueError, match="reason"):
        Override(path="DepthMap.maxTCams", value=8, reason=" ")


def test_every_problem_is_reported_at_once(library, images) -> None:
    with pytest.raises(PipelineConfigError) as err:
        _config(
            library,
            images,
            Stage.S1,
            recipes=["textured-background"],
            overrides=[_override("DepthMap.maxTCams", 8), _override("Nope.x", 1)],
        )
    message = str(err.value)
    for part in ("DepthMap.maxTCams", "Nope"):
        assert part in message
    assert "object-frame" not in message


# --- requirements: object frame and mask set ------------------------------------------------


FRAME = ObjectFrameBounds(
    frame="object-frame-1", translation=(0.5, -1.0, 2.0), rotation=(0, 90, 10), scale=(1, 2, 30)
)


def test_requirement_without_its_consumer_is_deferred(library, images) -> None:
    config = _config(library, images, Stage.S1, recipes=["textured-background"])
    [deferred] = config.deferred_requirements
    assert (deferred.requirement, deferred.consumer, deferred.stage) == (
        "object-frame",
        "Meshing",
        Stage.S2,
    )
    assert config.requires == ("object-frame",)


def test_unmet_requirement_is_an_error(library, images) -> None:
    with pytest.raises(PipelineConfigError, match="object-frame") as err:
        _config(library, images, Stage.S3, recipes=["textured-background"])
    assert "textured-background" in str(err.value)


def test_object_frame_bounds_meshing(library, images) -> None:
    config = _config(library, images, Stage.S3, recipes=["textured-background"], object_frame=FRAME)
    assert _setting(config, "Meshing.useBoundingBox").value is True
    scale = _setting(config, "Meshing.boundingBox.bboxScale.z")
    assert (scale.value, scale.source) == (30.0, "object-frame")
    assert _setting(config, "Meshing.boundingBox.bboxRotation.y").value == 90.0
    assert config.object_frame == FRAME


def test_object_frame_owns_the_bounding_box(library, images) -> None:
    with pytest.raises(PipelineConfigError, match="object frame"):
        _config(
            library,
            images,
            Stage.S3,
            object_frame=FRAME,
            overrides=[_override("Meshing.boundingBox.bboxScale.x", 2.0)],
        )


def test_object_frame_needs_a_stage_that_meshes(library, images) -> None:
    with pytest.raises(PipelineConfigError, match="Meshing"):
        _config(library, images, Stage.S1, object_frame=FRAME)


@pytest.mark.parametrize("bad", [(1, 0, 1), (1, -1, 1), (1, float("nan"), 1)])
def test_object_frame_scale_must_be_positive(bad) -> None:
    with pytest.raises(ValueError):
        ObjectFrameBounds(frame="f", translation=(0, 0, 0), rotation=(0, 0, 0), scale=bad)


@pytest.fixture
def mask_folder(tmp_path: Path) -> Path:
    return _publish_masks(tmp_path / "job" / "masks")


def test_mask_set_feeds_prepare_dense_scene(library, images, mask_folder) -> None:
    config = _config(library, images, Stage.S2, mask_set=_mask(mask_folder))
    assert config.mask_set is not None
    assert config.mask_set.folder == str(mask_folder)
    with pytest.raises(PipelineConfigError, match="PrepareDenseScene"):
        _config(library, images, Stage.S1, mask_set=_mask(mask_folder))


def test_mask_set_requirement_counts_as_met(library, images, mask_folder) -> None:
    composed = _compose(library).model_copy(update={"requires": ("mask-set",)})
    with pytest.raises(PipelineConfigError, match="mask-set"):
        configure_pipeline(Stage.S2, composed, images)
    configure_pipeline(Stage.S2, composed, images, mask_set=_mask(mask_folder))


def test_mask_folder_must_exist_unlinked(library, images, mask_folder, tmp_path) -> None:
    missing = tmp_path / "missing" / "subject" / mask_folder.name
    with pytest.raises(PipelineConfigError, match="does not exist"):
        _config(library, images, mask_set=_mask(missing))
    link = tmp_path / "linked" / "subject" / mask_folder.name
    link.parent.mkdir(parents=True)
    link.symlink_to(mask_folder)
    with pytest.raises(PipelineConfigError, match="symlink"):
        _config(library, images, mask_set=_mask(link))


def test_mask_folder_must_be_named_by_its_digest(mask_folder) -> None:
    with pytest.raises(ValueError, match="must end in"):
        MaskSetInput(name="subject", digest="0" * 64, folder=str(mask_folder))
    with pytest.raises(ValueError, match="must end in"):
        MaskSetInput(name="other", digest=mask_folder.name, folder=str(mask_folder))


def test_masks_changed_in_place_are_refused(library, images, mask_folder) -> None:
    (mask_folder / "1.png").write_bytes(b"refined")
    with pytest.raises(PipelineConfigError, match="write-once"):
        _config(library, images, mask_set=_mask(mask_folder))


def test_mask_digest_covers_names_and_bytes(tmp_path) -> None:
    def digest(files: dict[str, bytes]) -> str:
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        folder.mkdir()
        for name, data in files.items():
            (folder / name).write_bytes(data)
        return mask_set_digest(folder)

    base = digest({"a.png": b"1", "b.png": b"2"})
    assert base == digest({"a.png": b"1", "b.png": b"2"})
    assert base != digest({"a.png": b"1", "b.png": b"3"})
    assert base != digest({"a.png": b"1", "c.png": b"2"})


def test_refined_masks_invalidate_the_dense_nodes(library, images, mask_folder) -> None:
    refined = _publish_masks(mask_folder.parents[1], content=b"refined")
    first = _config(library, images, Stage.S2, mask_set=_mask(mask_folder))
    second = _config(library, images, Stage.S2, mask_set=_mask(refined))
    assert invalidated_nodes(first, second) == DENSE_NODES


# --- image paths ----------------------------------------------------------------------------


def test_images_must_be_real_files_at_their_own_paths(library, images, tmp_path) -> None:
    link = tmp_path / "link.jpg"
    link.symlink_to(images[0])
    with pytest.raises(PipelineConfigError, match="symlink"):
        _config(library, [link])

    linked_dir = tmp_path / "linked_dir"
    linked_dir.symlink_to(images[0].parent)
    with pytest.raises(PipelineConfigError, match="symlink"):
        _config(library, [linked_dir / images[0].name])

    with pytest.raises(PipelineConfigError, match="absolute"):
        _config(library, [Path(os.path.relpath(images[0]))])
    with pytest.raises(PipelineConfigError, match="not a canonical path"):
        _config(library, [images[0].parent / ".." / images[0].parent.name / images[0].name])
    with pytest.raises(PipelineConfigError, match="does not exist"):
        _config(library, [images[0].parent / "missing.jpg"])
    with pytest.raises(PipelineConfigError, match="more than once"):
        _config(library, [images[0], images[0]])
    with pytest.raises(PipelineConfigError, match="at least one image"):
        _config(library, [])


def _jpeg(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (seed * 40, 80, 120)).save(path, quality=90)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    capture = tmp_path / "capture"
    for i in range(3):
        _jpeg(capture / f"IMG_{i}.jpg", i)
    job = Job.create(tmp_path / "jobs", prompt="Reconstruct", data_path=capture)
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    create_selection(
        job,
        image_set,
        name="no-blur",
        reason="Testing.",
        exclusions={"IMG_1.jpg": "Blurred."},
    )
    return job


def _configure_locked(job: Job, *args: Any, **kwargs: Any) -> PipelineConfiguration:
    # The caller holds the job lock; configure_for_job must not take it again (not re-entrant).
    with job.locked():
        return configure_for_job(job, *args, **kwargs)


def test_job_configuration_uses_the_working_copy_paths(library, job: Job) -> None:
    config = _configure_locked(job, Stage.S1, _compose(library), selection="no-blur")
    expected = [working_copy_path(job, i) for i in ("IMG_0.jpg", "IMG_2.jpg")]
    assert config.images == tuple(str(p) for p in expected)
    assert all(p.is_relative_to(job.paths.images_dir) for p in expected)
    assert config.selection == "no-blur"


def test_job_configuration_needs_the_caller_to_hold_the_lock(library, job: Job) -> None:
    with pytest.raises(RuntimeError, match="job.locked"):
        configure_for_job(job, Stage.S1, _compose(library), selection="no-blur")


def test_job_configuration_refuses_changed_working_copies(library, job: Job) -> None:
    working_copy_path(job, "IMG_2.jpg").write_bytes(b"edited")
    with pytest.raises(PipelineConfigError, match="IMG_2.jpg"):
        _configure_locked(job, Stage.S1, _compose(library), selection="no-blur")


def test_job_mask_set_lives_at_its_fixed_path(library, job: Job, tmp_path) -> None:
    folder = _publish_masks(job.paths.mask_sets_dir)
    assert folder == mask_set_folder(job, "subject", folder.name)
    masks = mask_set_input(job, "subject", folder.name)
    config = _configure_locked(
        job, Stage.S2, _compose(library), selection="no-blur", mask_set=masks
    )
    assert config.mask_set == masks
    with pytest.raises(ValueError, match="name"):
        mask_set_folder(job, "../escape", folder.name)
    with pytest.raises(ValueError, match="digest"):
        mask_set_folder(job, "subject", "latest")

    elsewhere = _publish_masks(tmp_path / "other-masks")
    with pytest.raises(PipelineConfigError, match="not this job's"):
        _configure_locked(
            job, Stage.S2, _compose(library), selection="no-blur", mask_set=_mask(elsewhere)
        )


def test_job_under_a_symlinked_root_has_canonical_paths(library, tmp_path) -> None:
    capture = tmp_path / "capture"
    for i in range(2):
        _jpeg(capture / f"IMG_{i}.jpg", i)
    real = tmp_path / "real-jobs"
    real.mkdir()
    linked = tmp_path / "jobs-link"
    linked.symlink_to(real, target_is_directory=True)
    job = Job.create(linked, prompt="Reconstruct", data_path=capture)
    assert job.paths.root.parent == real
    assert Job.open(linked, job.id).paths.root.parent == real
    image_set = load_image_set(capture)
    prepare_working_copies(job, image_set)
    create_selection(job, image_set, name="all", reason="Testing.")
    config = _configure_locked(job, Stage.S1, _compose(library), selection="all")
    assert all(p.startswith(str(real)) for p in config.images)


# --- fingerprints and invalidation ----------------------------------------------------------


def test_identical_configurations_have_identical_fingerprints(library, images) -> None:
    """Spec test 10: re-proposing an experiment yields the same fingerprint."""
    first = _config(library, images, Stage.S3, recipes=["low-vram", "reflective"])
    again = _config(library, images, Stage.S3, recipes=["low-vram", "reflective"])
    assert first.fingerprint == again.fingerprint
    assert first.node_fingerprints == again.node_fingerprints
    assert invalidated_nodes(first, again) == ()
    assert invalidated_stages(first, again) == ()


def test_fingerprint_follows_the_effective_graph_not_its_provenance(library, images) -> None:
    by_recipe = _config(library, images, Stage.S3, recipes=["reflective"])
    by_override = _config(
        library,
        images,
        Stage.S3,
        overrides=[_override("DepthMapFilter.minNumOfConsistentCamsWithLowSimilarity", 3)],
    )
    assert by_recipe.fingerprint == by_override.fingerprint

    restating_default = _config(
        library, images, Stage.S3, overrides=[_override("DepthMap.maxTCams", 10)]
    )
    assert restating_default.fingerprint == _config(library, images, Stage.S3).fingerprint


def test_fingerprint_survives_a_round_trip(library, images, mask_folder) -> None:
    config = _config(
        library,
        images,
        Stage.S4,
        recipes=["thin-structures", "textured-background"],
        object_frame=FRAME,
        mask_set=_mask(mask_folder),
        overrides=[_override("FeatureExtraction.describerTypes", ["sift", "akaze"])],
    )
    text = config.model_dump_json()
    reloaded = PipelineConfiguration.model_validate_json(text)
    assert reloaded == config
    assert json.loads(reloaded.model_dump_json()) == json.loads(text)


def test_dense_only_change_invalidates_only_dense_and_later(library, images) -> None:
    """Spec test 3."""
    parent = _config(library, images, Stage.S4)
    child = _config(library, images, Stage.S4, overrides=[_override("DepthMap.sgm.sgmWSH", 3)])
    assert invalidated_nodes(parent, child) == (
        "DepthMap_1",
        "DepthMapFilter_1",
        "Meshing_1",
        "MeshFiltering_1",
        "Texturing_1",
    )
    assert invalidated_stages(parent, child) == (Stage.S3, Stage.S4)
    for name in (*S1_NODES, "PrepareDenseScene_1"):
        assert child.fingerprints_by_node[name] == parent.fingerprints_by_node[name]
    assert child.fingerprint != parent.fingerprint


def test_preview_change_invalidates_only_the_preview(library, images) -> None:
    parent = _config(library, images, Stage.S2)
    child = _config(
        library, images, Stage.S2, overrides=[_override("DepthMapFilter.minNumOfConsistentCams", 2)]
    )
    assert invalidated_stages(parent, child) == (Stage.S2,)


def test_texture_change_invalidates_only_texturing(library, images) -> None:
    parent = _config(library, images, Stage.S4)
    child = _config(library, images, Stage.S4, overrides=[_override("Texturing.padding", 6)])
    assert invalidated_nodes(parent, child) == ("Texturing_1",)
    assert invalidated_stages(parent, child) == (Stage.S4,)


def test_sparse_change_cascades(library, images) -> None:
    parent = _config(library, images, Stage.S2)
    child = _config(
        library,
        images,
        Stage.S2,
        overrides=[_override("StructureFromMotion.minNumberOfObservationsForTriangulation", 3)],
    )
    nodes = invalidated_nodes(parent, child)
    assert nodes[0] == "StructureFromMotion_1"
    assert "FeatureMatching_1" not in nodes and "DepthMap_1" in nodes
    assert invalidated_stages(parent, child) == (Stage.S1, Stage.S2)


def test_non_invalidating_change_reruns_nothing_but_is_a_new_configuration(library, images) -> None:
    parent = _config(library, images, Stage.S2)
    child = _config(library, images, Stage.S2, overrides=[_override("DepthMap.nbGPUs", 1)])
    assert invalidated_nodes(parent, child) == ()
    assert child.fingerprint != parent.fingerprint


def test_image_path_change_invalidates_everything(library, images, tmp_path) -> None:
    moved = tmp_path / "elsewhere"
    moved.mkdir()
    copies = []
    for path in images:
        copy = moved / path.name
        copy.write_bytes(path.read_bytes())
        copies.append(copy)
    parent = _config(library, images, Stage.S2)
    child = _config(library, copies, Stage.S2)
    assert invalidated_nodes(parent, child) == parent.nodes


def test_extending_to_a_later_stage_runs_only_the_new_nodes(library, images) -> None:
    parent = _config(library, images, Stage.S1)
    child = _config(library, images, Stage.S3)
    assert invalidated_nodes(parent, child) == DENSE_NODES
    assert invalidated_stages(parent, child) == (Stage.S3,)
    for name in S1_NODES:
        assert child.fingerprints_by_node[name] == parent.fingerprints_by_node[name]


def test_node_names_stay_stable_between_parent_and_child(library, images) -> None:
    parent = _config(library, images, Stage.S2)
    child = _config(library, images, Stage.S4, recipes=["low-vram"])
    assert child.nodes[: len(parent.nodes)] == parent.nodes


def test_mask_set_invalidates_from_prepare_dense_scene(library, images, mask_folder) -> None:
    parent = _config(library, images, Stage.S2)
    child = _config(library, images, Stage.S2, mask_set=_mask(mask_folder))
    assert invalidated_nodes(parent, child) == DENSE_NODES


def test_tampered_fingerprints_are_rejected(library, images) -> None:
    config = _config(library, images, Stage.S1)
    data = config.model_dump()
    data["settings"] = [
        *data["settings"],
        _setting(
            _config(
                library,
                images,
                Stage.S1,
                overrides=[_override("FeatureExtraction.maxNbFeatures", 9)],
            ),
            "FeatureExtraction.maxNbFeatures",
        ).model_dump(),
    ]
    with pytest.raises(ValueError, match="do not match"):
        PipelineConfiguration.model_validate(data)
    data = config.model_dump()
    data["node_fingerprints"] = data["node_fingerprints"][:-1]
    with pytest.raises(ValueError, match="do not match"):
        PipelineConfiguration.model_validate(data)


@pytest.mark.parametrize(
    "path",
    ["Meshing.densify", "Meshing.addMaskHelperPoints", "Texturing.colorMapping.enable"],
)
def test_switches_that_enable_other_settings_invalidate(library, images, path) -> None:
    """These are `invalidate: false`, but they enable or disable invalidating attributes."""
    parent = _config(library, images, Stage.S4)
    default = load_catalogue().parameter(path).default
    child = _config(library, images, Stage.S4, overrides=[_override(path, not default)])
    assert invalidated_nodes(parent, child)[0] == path.split(".")[0] + "_1"


def test_choice_order_does_not_matter(library, images) -> None:
    one = _config(
        library,
        images,
        Stage.S1,
        overrides=[_override("FeatureExtraction.describerTypes", ["sift", "akaze"])],
    )
    other = _config(
        library,
        images,
        Stage.S1,
        overrides=[_override("FeatureExtraction.describerTypes", ["akaze", "sift"])],
    )
    assert one.fingerprint == other.fingerprint
    assert _setting(one, "FeatureExtraction.describerTypes").value == ("akaze", "sift")


def test_recipes_for_another_engine_are_refused(library, images) -> None:
    composed = _compose(library, "draft").model_copy(update={"engine_version": "2024.1.0"})
    with pytest.raises(PipelineConfigError, match="2024.1.0"):
        configure_pipeline(Stage.S2, composed, images)


def test_recipe_values_are_checked_against_the_catalogue(library, images) -> None:
    composed = _compose(library, "draft")
    bad = composed.changes[0].model_copy(update={"value": 3})
    composed = composed.model_copy(update={"changes": (bad, *composed.changes[1:])})
    with pytest.raises(PipelineConfigError, match="draft"):
        configure_pipeline(Stage.S2, composed, images)


def test_record_of_another_scheme_loads_unverified(library, images) -> None:
    data = _config(library, images, Stage.S1).model_dump()
    data["fingerprint_scheme"] = FINGERPRINT_SCHEME - 1
    data["fingerprint"] = "0" * 64
    old = PipelineConfiguration.model_validate(data)
    assert not old.verified
    with pytest.raises(PipelineConfigError, match="scheme"):
        old.verify()


def test_tampered_record_of_this_scheme_is_rejected(library, images) -> None:
    data = _config(library, images, Stage.S1).model_dump()
    data["fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="do not match"):
        PipelineConfiguration.model_validate(data)


def test_record_for_an_unknown_engine_loads_but_cannot_run(library, images) -> None:
    config = _config(library, images, Stage.S1)
    assert config.verified
    config.verify()
    data = config.model_dump()
    data["engine_version"] = "1999.0.0"
    unknown = PipelineConfiguration.model_validate(data)
    assert not unknown.verified
    with pytest.raises(PipelineConfigError, match="1999.0.0"):
        unknown.verify()


def test_verify_rechecks_the_masks(library, images, mask_folder) -> None:
    config = _config(library, images, Stage.S2, mask_set=_mask(mask_folder))
    config.verify()
    assert mask_set_problem(config.mask_set) is None
    (mask_folder / "1.png").write_bytes(b"refined in place")
    assert "write-once" in mask_set_problem(config.mask_set)
    with pytest.raises(PipelineConfigError, match="write-once"):
        config.verify()


def test_empty_mask_folder_has_no_digest(tmp_path) -> None:
    with pytest.raises(ValueError, match="no masks"):
        mask_set_digest(tmp_path)
