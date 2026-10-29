"""OpenMVS as the dense engine of a Pipeline Configuration, and its catalogue (Task 32)."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from reconstruct_anything.engine.catalogue import CatalogueError
from reconstruct_anything.engine.graph_writer import build_graph, prepare_project
from reconstruct_anything.engine.meshroom_api import ResolvedGraph
from reconstruct_anything.engine.openmvs.catalogue import (
    DEFAULT_VERSION,
    OpenMVSOption,
    load_openmvs_catalogue,
    parse_help,
)
from reconstruct_anything.engine.pipeline_config import (
    ObjectFrameBounds,
    Override,
    PipelineConfigError,
    PipelineConfiguration,
    configure_pipeline,
    invalidated_nodes,
    invalidated_stages,
)
from reconstruct_anything.engine.recipes import load_recipe_library
from reconstruct_anything.engine.stages import Stage, nodes_for, openmvs_nodes_for

S1 = tuple(n.name for n in nodes_for(Stage.S1))
OPENMVS_S3 = ("OpenMVSExport_1", "DensifyPointCloud_1", "ReconstructMesh_1", "RefineMesh_1")

HELP = """\
02:54:40 [App     ] OpenMVS x64 v2.4.0
02:54:40 [App     ] Available options:

Generic options:
  -h [ --help ]                         produce this help message
  -w [ --working-folder ] arg           working directory (default current
                                        directory)
  --max-threads arg (=0)                maximum number of threads (0 for using
                                        all available cores)

Refine options:
  --resolution-level arg (=0)           how many times to scale down the images
                                        before mesh refinement
  --decimate arg (=0)                   decimation factor in range [0..1] to be
                                        applied to the input surface
  --scale-step arg (=0.5)               image scale factor used at each mesh
                                        optimization step
  --reduce-memory arg (=1)              recompute some data in order to reduce
                                        memory requirement02:54:48 [App     ] MEMORYINFO: {
02:54:48 [App     ] 	VmPeak:	  186732 kB
"""


@pytest.fixture(scope="module")
def library():
    return load_recipe_library()


@pytest.fixture
def images(tmp_path: Path) -> list[Path]:
    folder = tmp_path / "images"
    folder.mkdir()
    paths = []
    for i in range(3):
        path = folder / f"IMG_{i}.JPG"
        path.write_bytes(b"jpeg %d" % i)
        paths.append(path)
    return paths


def _config(
    library,
    images: Sequence[Path],
    stage: Stage = Stage.S3,
    overrides: dict[str, Any] | None = None,
    **kwargs: Any,
) -> PipelineConfiguration:
    kwargs.setdefault("dense_engine", "openmvs")
    return configure_pipeline(
        stage,
        library.compose(list(kwargs.pop("recipes", ()))),
        images,
        overrides=[
            Override(path=p, value=v, reason="Testing.") for p, v in (overrides or {}).items()
        ],
        **kwargs,
    )


# --- catalogue ------------------------------------------------------------------------------


def test_help_text_is_parsed_with_types_and_continuations() -> None:
    options = {o.name: o for o in parse_help("RefineMesh", HELP)}
    assert options["resolution-level"].kind == "int"
    assert options["resolution-level"].default == 0
    assert options["decimate"].kind == "float"  # an integral default hiding a fraction
    assert options["scale-step"].default == 0.5
    assert options["help"].kind == "flag"
    assert options["working-folder"].description == "working directory (default current directory)"
    assert options["reduce-memory"].description.endswith("memory requirement")
    assert options["reduce-memory"].group == "Refine options"


def test_the_shipped_catalogue_names_its_build() -> None:
    catalogue = load_openmvs_catalogue()
    assert catalogue.version == DEFAULT_VERSION
    assert catalogue.build.tag == "v2.4.0"
    assert catalogue.build.commit == "58117204c86bbb11a0b25b26a8987676cf11274d"
    assert {"DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh"} <= set(
        catalogue.tools
    )
    assert catalogue.option("DensifyPointCloud.resolution-level").default == 1


def test_options_are_validated_with_nearest_names() -> None:
    catalogue = load_openmvs_catalogue()
    with pytest.raises(CatalogueError, match="did you mean DensifyPointCloud.resolution-level"):
        catalogue.option("DensifyPointCloud.resolution-levels")
    with pytest.raises(CatalogueError, match="did you mean DensifyPointCloud"):
        catalogue.option("DensifyPointClod.resolution-level")
    with pytest.raises(CatalogueError, match="takes an integer"):
        catalogue.validate("DensifyPointCloud.resolution-level", "two")
    with pytest.raises(CatalogueError, match="set by the OpenMVS driver"):
        catalogue.validate("DensifyPointCloud.output-file", "x.mvs")
    assert catalogue.validate("RefineMesh.decimate", 1) == 1.0
    assert [o.path for o in catalogue.search("resolution-level")][:1]


def test_the_cuda_build_has_its_own_catalogue() -> None:
    cuda = load_openmvs_catalogue("2.4.0-cuda")
    assert cuda.build.cuda and cuda.build.cuda_architectures == "52"
    assert cuda.option("DensifyPointCloud.cuda-device").resource


# --- configuration --------------------------------------------------------------------------


def test_an_openmvs_graph_keeps_sparse_and_undistortion_then_runs_openmvs(library, images) -> None:
    config = _config(library, images)
    assert config.dense_engine == "openmvs"
    assert config.meshroom_nodes == (*S1, "PrepareDenseScene_1")
    assert config.openmvs_nodes == OPENMVS_S3
    assert config.nodes == (*config.meshroom_nodes, *OPENMVS_S3)
    texture = _config(library, images, Stage.S4)
    assert texture.openmvs_nodes == (*OPENMVS_S3, "TextureMesh_1")
    assert "Texturing_1" not in texture.nodes


def test_the_meshroom_graph_written_holds_no_openmvs_node(library, images) -> None:
    graph = build_graph(_config(library, images, Stage.S4))["graph"]
    assert set(graph) == {*S1, "PrepareDenseScene_1"}


def test_openmvs_runs_full_stages_only(library, images) -> None:
    for stage in (Stage.S1, Stage.S2):
        with pytest.raises(PipelineConfigError, match="OpenMVS runs S3 and S4 only"):
            _config(library, images, stage)
    with pytest.raises(PipelineConfigError, match="Unknown dense engine"):
        _config(library, images, dense_engine="colmap")


def test_openmvs_options_are_validated_against_its_catalogue(library, images) -> None:
    config = _config(library, images, overrides={"DensifyPointCloud.resolution-level": 2})
    (setting,) = [s for s in config.openmvs_settings if s.source == "override"]
    assert (setting.path, setting.value) == ("DensifyPointCloud.resolution-level", 2)
    with pytest.raises(PipelineConfigError) as err:
        _config(
            library,
            images,
            overrides={
                "DensifyPointCloud.resolution-levels": 2,
                "TextureMesh.resolution-level": 1,
                "DepthMap.downscale": 4,
            },
        )
    message = str(err.value)
    assert "did you mean DensifyPointCloud.resolution-level" in message
    assert "TextureMesh runs from S4" in message
    assert "with the OpenMVS dense engine Meshroom's dense nodes do not run" in message


def test_openmvs_options_need_the_openmvs_engine(library, images) -> None:
    with pytest.raises(PipelineConfigError, match="needs the OpenMVS dense engine"):
        _config(
            library,
            images,
            dense_engine="meshroom",
            overrides={"DensifyPointCloud.resolution-level": 2},
        )


def test_an_object_frame_is_refused_for_openmvs(library, images) -> None:
    frame = ObjectFrameBounds(
        frame="object-frame-1", translation=(0, 0, 0), rotation=(0, 0, 0), scale=(1, 1, 1)
    )
    with pytest.raises(PipelineConfigError, match="an OpenMVS run does not use"):
        _config(library, images, object_frame=frame)


def test_fingerprints_cover_openmvs_options_and_build(library, images) -> None:
    base = _config(library, images)
    again = _config(library, images)
    refine = _config(library, images, overrides={"RefineMesh.scales": 1})
    threads = _config(library, images, overrides={"RefineMesh.max-threads": 4})
    assert base.fingerprint == again.fingerprint
    assert invalidated_nodes(base, refine) == ("RefineMesh_1",)
    assert invalidated_stages(base, refine) == (Stage.S3,)
    # Resource options change no node, but are part of what was asked for.
    assert invalidated_nodes(base, threads) == ()
    assert threads.fingerprint != base.fingerprint


def test_a_meshroom_configuration_is_unchanged_by_openmvs(library, images) -> None:
    meshroom = _config(library, images, dense_engine="meshroom")
    openmvs = _config(library, images)
    assert meshroom.openmvs_nodes == () and meshroom.openmvs_settings == ()
    shared = {*S1, "PrepareDenseScene_1"}
    before, after = meshroom.fingerprints_by_node, openmvs.fingerprints_by_node
    assert {n: before[n] for n in shared} == {n: after[n] for n in shared}
    assert meshroom.fingerprint != openmvs.fingerprint
    # Switching engines on the same S2 reruns only the dense nodes.
    preview = _config(library, images, Stage.S2, dense_engine="meshroom")
    assert set(invalidated_nodes(preview, openmvs)) == set(OPENMVS_S3)


def test_the_record_round_trips_and_detects_tampering(library, images) -> None:
    config = _config(library, images, overrides={"RefineMesh.scales": 1})
    data = json.loads(config.model_dump_json())
    assert PipelineConfiguration.model_validate(data) == config
    data["openmvs_settings"][-1]["value"] = 3
    with pytest.raises(ValueError, match="do not match"):
        PipelineConfiguration.model_validate(data)


def test_prepare_project_adds_openmvs_folders_by_fingerprint(library, images, tmp_path) -> None:
    config = _config(library, images)

    def resolve(graph_file, project_file, cache_dir, install):
        project_file.write_text("{}")
        return ResolvedGraph(
            uids={n: "u" for n in config.meshroom_nodes},
            folders={n: cache_dir / n.split("_")[0] / "u" for n in config.meshroom_nodes},
        )

    prepared = prepare_project(config, tmp_path, tmp_path / "cache", resolve=resolve)
    fingerprint = config.fingerprints_by_node["RefineMesh_1"]
    assert prepared.resolved.folders["RefineMesh_1"] == (
        tmp_path / "cache" / "RefineMesh" / fingerprint
    )
    assert tuple(prepared.resolved.folders) == config.nodes


def test_openmvs_stage_nodes() -> None:
    assert openmvs_nodes_for(Stage.S2) == ()
    assert openmvs_nodes_for(Stage.S3, "meshroom") == ()
    assert [n.name for n in openmvs_nodes_for(Stage.S4)][-1] == "TextureMesh_1"


def test_the_project_texturing_defaults_apply_from_s4(library, images) -> None:
    s3 = _config(library, images)
    s4 = _config(library, images, Stage.S4, overrides={"TextureMesh.local-seam-leveling": 1})
    assert s3.openmvs_settings == ()
    settings = {s.path: s for s in s4.openmvs_settings}
    assert settings["TextureMesh.global-seam-leveling"].source == "pipeline"
    local = settings["TextureMesh.local-seam-leveling"]
    assert (local.value, local.source) == (1, "override")
    assert local.superseded == ("pipeline: 0",)


@pytest.mark.parametrize(
    ("path", "value", "reason"),
    [
        ("DensifyPointCloud.mask-path", "masks", "give a mask set"),
        ("DensifyPointCloud.view-neighbors-file", "n.txt", "outside the node's folder"),
        ("DensifyPointCloud.output-view-neighbors-file", "n.txt", "outside the node's folder"),
        ("DensifyPointCloud.normalize-coordinates", 1, "out of the SfM frame"),
        ("DensifyPointCloud.fusion-mode", 1, "fuse no cloud"),
    ],
)
def test_options_reaching_outside_the_node_are_refused(path, value, reason) -> None:
    catalogue = load_openmvs_catalogue()
    assert not catalogue.option(path).settable
    with pytest.raises(CatalogueError, match=reason):
        catalogue.validate(path, value)


@pytest.mark.parametrize("value", ["/etc/passwd", "../../other/x", "a/../../b"])
def test_string_options_never_name_paths_outside_the_folder(value) -> None:
    shipped = load_openmvs_catalogue()
    # The shipped build has no settable string option; a future one might.
    future = OpenMVSOption(tool="TextureMesh", name="atlas-name", kind="string", default="a")
    catalogue = shipped.model_copy(update={"options": (*shipped.options, future)})
    assert catalogue.validate(future.path, "atlas_1") == "atlas_1"
    with pytest.raises(CatalogueError, match="outside the node's folder"):
        catalogue.validate(future.path, value)


def test_no_settable_string_option_is_left_unreviewed() -> None:
    # A new build's string options must be reviewed into FIXED_OPTIONS or FORBIDDEN_OPTIONS.
    for version in ("2.4.0-cpu", "2.4.0-cuda"):
        catalogue = load_openmvs_catalogue(version)
        tools = {"DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh"}
        strings = [o.path for o in catalogue.options if o.tool in tools and o.kind == "string"]
        assert [p for p in strings if catalogue.option(p).settable] == []


def test_fractional_options_with_integral_defaults_are_floats() -> None:
    catalogue = load_openmvs_catalogue()
    for name in ("sample-mesh", "sub-scene-area"):
        assert catalogue.option(f"DensifyPointCloud.{name}").kind == "float"
    assert catalogue.validate("DensifyPointCloud.sub-scene-area", 2.5) == 2.5
