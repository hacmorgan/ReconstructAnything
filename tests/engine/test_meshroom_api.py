"""Meshroom graph resolution. Tests marked `engine` need the source tag and engine on enzo."""

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from reconstruct_anything.engine.graph_writer import build_graph, prepare_project, write_graph
from reconstruct_anything.engine.meshroom_api import (
    DEFAULT_ENGINE_ROOT,
    DEFAULT_SOURCE_TAG,
    IncompatibleGraphError,
    MeshroomError,
    MeshroomInstall,
    resolve_graph,
    strtobool,
)
from reconstruct_anything.engine.pipeline_config import (
    MaskSetInput,
    ObjectFrameBounds,
    Override,
    PipelineConfiguration,
    configure_pipeline,
    invalidated_nodes,
    mask_set_digest,
)
from reconstruct_anything.engine.recipes import load_recipe_library
from reconstruct_anything.engine.stages import Stage

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_sfm" / "project.mg"
# The path Spike 2 ran the fixture graph with; uids hash it as a string, so it need not exist.
SPIKE_DATASET = "/home/hamish/datasets/dataset_monstree/mini6"
# Folder names the engine (`meshroom_compute`) created for the fixture graph in Spike 2.
ENGINE_UIDS = {
    "CameraInit_1": "d6b8996e0fec9c6be155de035be229a01a3a0e17",
    "FeatureExtraction_1": "4d6b1263568e89dc1749559d1c2494e8078712b3",
    "ImageMatching_1": "ef5cdc76e11ec564933119595008ad671e6788ad",
    "FeatureMatching_1": "190e755e596df3057b1f8140d5ac2d330fc65099",
    "StructureFromMotion_1": "7002bc1c35048edb3b22b27ff1bcfed8d9b72149",
    "ConvertSfMFormat_1": "64d538d4393998933310a0067df92063b4c6b9a7",
    "ConvertSfMFormat_2": "2571097988b2b30ed23d435d5c78ead5f80c8bf6",
}
FIXTURE_IMAGES = ("IMG_1024", "IMG_1026", "IMG_1028", "IMG_1030", "IMG_1032", "IMG_1040")


# --- without the engine ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [("True", 1), ("yes", 1), ("on", 1), ("1", 1), (True, 1), ("false", 0), ("OFF", 0), (0, 0)],
)
def test_strtobool_matches_distutils(value: Any, expected: int) -> None:
    assert strtobool(value) == expected


def test_strtobool_rejects_other_values() -> None:
    with pytest.raises(ValueError):
        strtobool("maybe")


def test_install_defaults_and_environment() -> None:
    assert MeshroomInstall() == MeshroomInstall(DEFAULT_ENGINE_ROOT, DEFAULT_SOURCE_TAG)
    assert DEFAULT_SOURCE_TAG == Path.home() / "opt" / "meshroom-src-2025.1.0"
    install = MeshroomInstall.from_env({"RA_MESHROOM_ROOT": "/e", "RA_MESHROOM_SRC": "/s"})
    assert install == MeshroomInstall(Path("/e"), Path("/s"))
    assert install.nodes_path == Path("/e/aliceVision/share/meshroom")


@pytest.fixture
def fake_install(tmp_path: Path) -> MeshroomInstall:
    install = MeshroomInstall(tmp_path / "engine", tmp_path / "src")
    install.nodes_path.mkdir(parents=True)
    (install.source_tag / "meshroom" / "core").mkdir(parents=True)
    (install.source_tag / "meshroom" / "core" / "graph.py").write_text("")
    return install


def _fake_run(returncode: int = 0, reply: dict | None = None, stderr: str = ""):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, returncode, json.dumps(reply or {}), stderr)

    return run, calls


def test_resolve_runs_the_source_tag_in_a_child_process(fake_install, tmp_path) -> None:
    reply = {
        "nodes": {"CameraInit_1": {"uid": "abc", "folder": str(tmp_path / "c/CameraInit/abc")}},
        "issues": {},
        "warnings": ["something"],
    }
    run, calls = _fake_run(reply=reply)
    resolved = resolve_graph(
        tmp_path / "g.mg", tmp_path / "p.mg", tmp_path / "c", fake_install, run=run
    )
    assert resolved.uids == {"CameraInit_1": "abc"}
    assert resolved.folders == {"CameraInit_1": tmp_path / "c/CameraInit/abc"}
    assert resolved.warnings == ("something",)
    command, kwargs = calls[0]
    assert command[1:] == ["-m", "reconstruct_anything.engine.meshroom_api"]
    assert kwargs["env"]["MESHROOM_NODES_PATH"] == str(fake_install.nodes_path)
    assert json.loads(kwargs["input"])["source_tag"] == str(fake_install.source_tag)


def test_resolve_reports_compatibility_issues(fake_install, tmp_path) -> None:
    run, _ = _fake_run(reply={"nodes": {}, "issues": {"DepthMap_1": "DescriptionConflict"}})
    with pytest.raises(IncompatibleGraphError, match="DepthMap_1 \\(DescriptionConflict\\)"):
        resolve_graph(tmp_path / "g", tmp_path / "p", tmp_path / "c", fake_install, run=run)


def test_resolve_failure_shows_the_log_tail(fake_install, tmp_path) -> None:
    run, _ = _fake_run(returncode=1, stderr="Traceback\nImportError: no meshroom")
    with pytest.raises(MeshroomError, match="no meshroom"):
        resolve_graph(tmp_path / "g", tmp_path / "p", tmp_path / "c", fake_install, run=run)


def test_resolve_timeout_is_a_meshroom_error(fake_install, tmp_path) -> None:
    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    with pytest.raises(MeshroomError, match="longer than"):
        resolve_graph(tmp_path / "g", tmp_path / "p", tmp_path / "c", fake_install, run=run)


def test_resolve_unreadable_reply_is_a_meshroom_error(fake_install, tmp_path) -> None:
    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "noise{", "")

    with pytest.raises(MeshroomError, match="unreadable reply"):
        resolve_graph(tmp_path / "g", tmp_path / "p", tmp_path / "c", fake_install, run=run)


def test_resolve_without_an_install_says_what_is_missing(tmp_path) -> None:
    install = MeshroomInstall(tmp_path / "engine", tmp_path / "src")
    with pytest.raises(MeshroomError, match="no Meshroom source tag"):
        resolve_graph(tmp_path / "g", tmp_path / "p", tmp_path / "c", install)


# --- with the engine (enzo) -----------------------------------------------------------------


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


def _fixture_graph(tmp_path: Path, dataset: str) -> Path:
    graph = tmp_path / "fixture.mg"
    graph.write_text(FIXTURE.read_text().replace("<DATASET>", dataset))
    return graph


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


def _resolve(config: PipelineConfiguration, directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    prepared = prepare_project(config, directory, directory / "cache")
    assert prepared.resolved.warnings == ()
    return dict(prepared.resolved.uids)


@pytest.mark.engine
def test_fixture_resolves_to_the_engines_cache_folders(tmp_path) -> None:
    cache = tmp_path / "cache"
    project = tmp_path / "project.mg"
    resolved = resolve_graph(_fixture_graph(tmp_path, SPIKE_DATASET), project, cache)
    assert dict(resolved.uids) == ENGINE_UIDS
    assert resolved.folders == {
        name: cache / name.rsplit("_", 1)[0] / uid for name, uid in ENGINE_UIDS.items()
    }
    saved = json.loads(project.read_text())
    assert {n: d["uid"] for n, d in saved["graph"].items()} == ENGINE_UIDS
    assert all(d["internalFolder"] == "{cache}/{nodeType}/{uid}" for d in saved["graph"].values())


@pytest.mark.engine
def test_written_sparse_graph_resolves_like_the_fixture(library, images, tmp_path) -> None:
    config = _config(
        library,
        images,
        Stage.S1,
        overrides={
            "FeatureExtraction.describerPreset": "high",
            "StructureFromMotion.minNumberOfObservationsForTriangulation": 3,
        },
    )
    ours = _resolve(config, tmp_path / "ours")
    fixture = resolve_graph(
        _fixture_graph(tmp_path, str(images[0].parent)), tmp_path / "f.mg", tmp_path / "cache"
    )
    assert ours == dict(fixture.uids)


@pytest.mark.engine
@pytest.mark.parametrize("stage", [Stage.S2, Stage.S3, Stage.S4])
def test_every_stage_graph_is_accepted_as_written(library, images, tmp_path, stage) -> None:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "mask.png").write_bytes(b"mask")
    digest = mask_set_digest(staging)
    masks = tmp_path / "masks" / "subject" / digest
    masks.parent.mkdir(parents=True)
    staging.rename(masks)
    frame = ObjectFrameBounds(
        frame="f1", translation=(0.1, -0.2, 0.3), rotation=(5, 10, 15), scale=(1, 2, 3)
    )
    config = _config(
        library,
        images,
        stage,
        recipes=["thin-structures", "textured-background", "low-vram"],
        overrides={
            "DepthMap.customPatchPattern.sgmUseCustomPatchPattern": True,
            "FeatureExtraction.describerTypes": ["sift", "akaze"],
        },
        object_frame=frame,
        mask_set=MaskSetInput(name="subject", digest=digest, folder=str(masks)),
    )
    uids = _resolve(config, tmp_path / "exp")
    assert tuple(uids) == config.nodes
    project = json.loads((tmp_path / "exp" / "project.mg").read_text())
    depth = project["graph"]["DepthMap_1"]["inputs"]
    assert depth["downscale"] == (4 if stage is Stage.S2 else 1)
    assert depth["sgm"]["sgmWSH"] == 3
    assert depth["tiling"]["tileBufferWidth"] == 512
    meshing = project["graph"]["Meshing_1"]["inputs"]
    assert meshing["useBoundingBox"] is True
    assert meshing["boundingBox"]["bboxScale"]["z"] == 3.0
    assert project["graph"]["PrepareDenseScene_1"]["inputs"]["masksFolders"] == [str(masks)]


@pytest.mark.engine
@pytest.mark.parametrize(
    ("node", "edit", "issue"),
    [
        ("DepthMap_1", {"downscale": "banana"}, "DescriptionConflict"),
        ("DepthMap_1", {"sgm": {"sgmWSH": 3}}, "DescriptionConflict"),
        ("DepthMap_1", {"noSuchParameter": 1}, "DescriptionConflict"),
    ],
)
def test_nodes_the_engine_would_upgrade_are_errors(
    library, images, tmp_path, node, edit, issue
) -> None:
    graph = build_graph(_config(library, images, Stage.S3))
    graph["graph"][node]["inputs"].update(edit)
    path = tmp_path / "graph.mg"
    path.write_text(json.dumps(graph))
    with pytest.raises(IncompatibleGraphError) as err:
        resolve_graph(path, tmp_path / "project.mg", tmp_path / "cache")
    assert err.value.issues == {node: issue}
    assert not (tmp_path / "project.mg").exists()


@pytest.mark.engine
def test_other_node_version_is_an_error(library, images, tmp_path) -> None:
    graph = build_graph(_config(library, images, Stage.S3))
    graph["header"]["nodesVersions"]["DepthMap"] = "4.0"
    path = tmp_path / "graph.mg"
    path.write_text(json.dumps(graph))
    with pytest.raises(IncompatibleGraphError) as err:
        resolve_graph(path, tmp_path / "project.mg", tmp_path / "cache")
    assert err.value.issues == {"DepthMap_1": "VersionConflict"}


def _changed_uids(parent: dict[str, str], child: dict[str, str]) -> tuple[str, ...]:
    return tuple(n for n, uid in child.items() if parent.get(n) != uid)


@pytest.mark.engine
@pytest.mark.parametrize(
    "overrides",
    [
        {"DepthMap.sgm.sgmWSH": 3},
        {"Texturing.padding": 6},
        {"StructureFromMotion.minNumberOfObservationsForTriangulation": 3},
        {"FeatureExtraction.describerPreset": "high"},
        {"DepthMap.nbGPUs": 1},
        {"FeatureExtraction.maxThreads": 4},
        {"Meshing.densify": True},
        {"Texturing.colorMapping.enable": False},
        {"FeatureExtraction.describerTypes": ["sift", "akaze"]},
    ],
)
def test_fingerprint_invalidation_agrees_with_the_engine(
    library, images, tmp_path, overrides
) -> None:
    parent = _config(library, images, Stage.S4)
    child = _config(library, images, Stage.S4, overrides=overrides)
    engine_parent = _resolve(parent, tmp_path / "parent")
    engine_child = _resolve(child, tmp_path / "child")
    assert invalidated_nodes(parent, child) == _changed_uids(engine_parent, engine_child)


@pytest.mark.engine
def test_image_paths_are_part_of_every_uid(library, images, tmp_path) -> None:
    link = tmp_path / "linked"
    link.symlink_to(images[0].parent, target_is_directory=True)
    config = _config(library, images, Stage.S1)
    real = _resolve(config, tmp_path / "real")
    graph = tmp_path / "linked.mg"
    write_graph(config, graph)
    graph.write_text(graph.read_text().replace(str(images[0].parent), str(link)))
    linked = resolve_graph(graph, tmp_path / "linked-project.mg", tmp_path / "cache")
    assert all(linked.uids[n] != uid for n, uid in real.items())
