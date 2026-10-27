import json
from pathlib import Path
from typing import Any

import pytest

from reconstruct_anything.engine.catalogue import load_catalogue
from reconstruct_anything.engine.graph_writer import (
    GraphWriterError,
    build_graph,
    prepare_project,
    write_graph,
)
from reconstruct_anything.engine.meshroom_api import ResolvedGraph
from reconstruct_anything.engine.pipeline_config import (
    MaskSetInput,
    ObjectFrameBounds,
    Override,
    PipelineConfiguration,
    configure_pipeline,
    mask_set_digest,
)
from reconstruct_anything.engine.recipes import load_recipe_library
from reconstruct_anything.engine.stages import Stage

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_sfm" / "project.mg"
FIXTURE_IMAGES = ("IMG_1024", "IMG_1026", "IMG_1028", "IMG_1030", "IMG_1032", "IMG_1040")


@pytest.fixture(scope="module")
def library():
    return load_recipe_library()


@pytest.fixture
def images(tmp_path: Path) -> list[Path]:
    folder = tmp_path / "images"
    folder.mkdir()
    paths = []
    for name in FIXTURE_IMAGES:
        path = folder / f"{name}.JPG"
        path.write_bytes(name.encode())
        paths.append(path)
    return paths


def _config(
    library, images, stage: Stage, recipes=(), overrides: dict[str, Any] | None = None, **kwargs
) -> PipelineConfiguration:
    return configure_pipeline(
        stage,
        library.compose(list(recipes)),
        images,
        overrides=[
            Override(path=p, value=v, reason="Testing.") for p, v in (overrides or {}).items()
        ],
        **kwargs,
    )


def _fixture_with(images_dir: Path) -> dict[str, Any]:
    return json.loads(FIXTURE.read_text().replace("<DATASET>", str(images_dir)))


def test_sparse_graph_matches_the_spike_fixture(library, images) -> None:
    """The S1 graph is the one Spike 2 ran, apart from the converts' (layout-only) positions."""
    config = _config(
        library,
        images,
        Stage.S1,
        overrides={
            "FeatureExtraction.describerPreset": "high",
            "StructureFromMotion.minNumberOfObservationsForTriangulation": 3,
        },
    )
    graph = build_graph(config)
    expected = _fixture_with(images[0].parent)
    assert graph["header"] == expected["header"]
    assert list(graph["graph"]) == list(expected["graph"])
    for name, node in graph["graph"].items():
        want = expected["graph"][name]
        assert node["nodeType"] == want["nodeType"]
        assert node["inputs"] == want["inputs"], name


def test_header_is_a_pinned_template(library, images) -> None:
    graph = build_graph(_config(library, images, Stage.S4))
    header = graph["header"]
    assert header["template"] is True
    assert header["fileVersion"] == "2.0"
    assert header["releaseVersion"] == "2025.1.0"
    catalogue = load_catalogue()
    types = {n["nodeType"] for n in graph["graph"].values()}
    assert header["nodesVersions"] == {t: catalogue.node(t).version for t in sorted(types)}
    assert header["nodesVersions"]["DepthMap"] == "5.0"


@pytest.mark.parametrize("stage", list(Stage))
def test_graph_holds_only_the_stage_nodes(library, images, stage: Stage) -> None:
    config = _config(library, images, stage)
    graph = build_graph(config)
    assert tuple(graph["graph"]) == config.nodes
    assert ("Texturing_1" in graph["graph"]) == (stage is Stage.S4)
    assert "Publish_1" not in graph["graph"]


def test_viewpoints_are_complete_and_use_the_given_paths(library, images) -> None:
    graph = build_graph(_config(library, images, Stage.S1))
    viewpoints = graph["graph"]["CameraInit_1"]["inputs"]["viewpoints"]
    assert [v["path"] for v in viewpoints] == [str(p) for p in images]
    assert set(viewpoints[0]) == {
        "viewId",
        "poseId",
        "path",
        "intrinsicId",
        "rigId",
        "subPoseId",
        "metadata",
    }


def test_changed_group_is_written_whole_from_catalogue_defaults(library, images) -> None:
    graph = build_graph(_config(library, images, Stage.S3, recipes=["low-vram"]))
    inputs = graph["graph"]["DepthMap_1"]["inputs"]
    assert inputs["tiling"] == {
        "tileBufferWidth": 512,
        "tileBufferHeight": 512,
        "tilePadding": 64,
        "autoAdjustSmallImage": True,
    }
    assert inputs["sgm"]["sgmMaxTCamsPerTile"] == 3
    assert inputs["sgm"]["sgmWSH"] == 4
    assert len(inputs["sgm"]) == 17
    assert "colorOptimization" not in inputs
    # low-vram restates FeatureExtraction's default, which a template leaves out.
    assert "forceCpuExtraction" not in graph["graph"]["FeatureExtraction_1"]["inputs"]


def test_group_holding_a_list_is_written_whole(library, images) -> None:
    graph = build_graph(
        _config(
            library,
            images,
            Stage.S3,
            overrides={"DepthMap.customPatchPattern.sgmUseCustomPatchPattern": True},
        )
    )
    group = graph["graph"]["DepthMap_1"]["inputs"]["customPatchPattern"]
    assert group == {
        "sgmUseCustomPatchPattern": True,
        "refineUseCustomPatchPattern": False,
        "customPatchPatternSubparts": [],
        "customPatchPatternGroupSubpartsPerLevel": False,
    }


def test_object_frame_writes_the_nested_bounding_box(library, images) -> None:
    frame = ObjectFrameBounds(
        frame="f1", translation=(1, 2, 3), rotation=(0, 0, 45), scale=(1, 1, 2)
    )
    graph = build_graph(_config(library, images, Stage.S3, object_frame=frame))
    inputs = graph["graph"]["Meshing_1"]["inputs"]
    assert inputs["useBoundingBox"] is True
    assert inputs["boundingBox"] == {
        "bboxTranslation": {"x": 1.0, "y": 2.0, "z": 3.0},
        "bboxRotation": {"x": 0.0, "y": 0.0, "z": 45.0},
        "bboxScale": {"x": 1.0, "y": 1.0, "z": 2.0},
    }


def test_mask_set_and_preview_settings_are_written(library, images, tmp_path) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "mask.png").write_bytes(b"mask")
    digest = mask_set_digest(staging)
    masks = tmp_path / "masks" / "subject" / digest
    masks.parent.mkdir(parents=True)
    staging.rename(masks)
    config = _config(
        library,
        images,
        Stage.S2,
        mask_set=MaskSetInput(name="subject", digest=digest, folder=str(masks)),
    )
    graph = build_graph(config)["graph"]
    assert graph["PrepareDenseScene_1"]["inputs"]["masksFolders"] == [str(masks)]
    assert graph["DepthMap_1"]["inputs"]["downscale"] == 4


def test_texturing_writes_png_textures(library, images) -> None:
    graph = build_graph(_config(library, images, Stage.S4))["graph"]
    assert graph["Texturing_1"]["inputs"]["colorMapping"] == {
        "enable": True,
        "colorMappingFileType": "png",
    }
    assert graph["Texturing_1"]["inputs"]["imagesFolder"] == "{DepthMap_1.imagesFolder}"


def test_non_exclusive_choice_is_written_as_a_list(library, images) -> None:
    graph = build_graph(
        _config(library, images, Stage.S1, overrides={"FeatureExtraction.describerTypes": ["sift"]})
    )
    assert graph["graph"]["FeatureExtraction_1"]["inputs"]["describerTypes"] == ["sift"]


def test_write_graph_is_deterministic(library, images, tmp_path) -> None:
    config = _config(library, images, Stage.S4, recipes=["thin-structures"])
    first, second = tmp_path / "a.mg", tmp_path / "b.mg"
    write_graph(config, first)
    write_graph(config, second)
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_text(encoding="utf-8")) == build_graph(config)


def test_prepare_project_writes_the_graph_and_resolves_it(library, images, tmp_path) -> None:
    config = _config(library, images, Stage.S1)
    calls = []

    def resolve(graph_file, project_file, cache_dir, install):
        calls.append((graph_file, project_file, cache_dir))
        project_file.write_text("{}")
        return ResolvedGraph(
            uids={n: "u" for n in config.nodes},
            folders={n: cache_dir / n.split("_")[0] / "u" for n in config.nodes},
        )

    prepared = prepare_project(config, tmp_path, tmp_path / "cache", resolve=resolve)
    assert calls == [(tmp_path / "graph.mg", tmp_path / "project.mg", tmp_path / "cache")]
    assert json.loads(prepared.graph_file.read_text()) == build_graph(config)
    assert prepared.resolved.folders["StructureFromMotion_1"] == (
        tmp_path / "cache" / "StructureFromMotion" / "u"
    )


def test_prepare_project_refuses_a_different_node_set(library, images, tmp_path) -> None:
    config = _config(library, images, Stage.S1)

    def resolve(graph_file, project_file, cache_dir, install):
        return ResolvedGraph(uids={"CameraInit_1": "u"}, folders={"CameraInit_1": cache_dir})

    with pytest.raises(GraphWriterError, match="expected"):
        prepare_project(config, tmp_path, tmp_path / "cache", resolve=resolve)
