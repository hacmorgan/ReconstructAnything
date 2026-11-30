from pathlib import Path

import pytest

from reconstruct_anything.engine.catalogue import load_catalogue
from reconstruct_anything.engine.openmvs.catalogue import load_openmvs_catalogue
from reconstruct_anything.engine.pipeline_config import Override, configure_pipeline
from reconstruct_anything.engine.recipes import load_recipe_library
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.tuning.knobs import KNOBS, UnknownKnobError, knob, knobs_for, stock_value


def _ids(engine: str, stopping_point: str) -> list[str]:
    return [k.id for k in knobs_for(engine, stopping_point)]  # type: ignore[arg-type]


def _config(tmp_path: Path, engine: str = "meshroom", **overrides: object):
    folder = tmp_path / "images"
    folder.mkdir(exist_ok=True)
    images = []
    for i in range(3):
        path = folder / f"IMG_{i}.JPG"
        path.write_bytes(b"jpeg %d" % i)
        images.append(path)
    return configure_pipeline(
        Stage.S3,
        load_recipe_library().compose([]),
        images,
        overrides=[Override(path=p, value=v, reason="Testing.") for p, v in overrides.items()],
        dense_engine=engine,
    )


def test_knobs_for_meshroom_dense_cloud() -> None:
    assert _ids("meshroom", "dense-cloud") == [
        "min-consistent-cams",
        "min-consistent-cams-low-sim",
        "max-sim",
    ]


def test_knobs_for_meshroom_mesh() -> None:
    assert _ids("meshroom", "mesh") == ["large-triangles", "cloud-distance"]


def test_knobs_for_openmvs() -> None:
    assert _ids("openmvs", "dense-cloud") == ["min-views"]
    assert _ids("openmvs", "mesh") == ["cloud-distance"]


def test_cloud_distance_is_one_knob_for_both_engines() -> None:
    assert [k.id for k in KNOBS].count("cloud-distance") == 1
    assert knob("cloud-distance").engines == ("meshroom", "openmvs")


def test_keep_directions() -> None:
    keeps = {k.id: k.keep for k in KNOBS}
    assert keeps == {
        "min-consistent-cams": "at-least",
        "min-consistent-cams-low-sim": "at-least",
        "max-sim": "at-most",
        "min-views": "at-least",
        "large-triangles": "below",
        "cloud-distance": "at-most",
    }


def test_max_sim_fallback_range_covers_weak_matches() -> None:
    k = knob("max-sim")
    assert (k.minimum, k.maximum, k.step) == (-1.0, 5.0, 0.01)


def test_openmvs_view_count_is_a_translation() -> None:
    k = knob("min-views")
    assert (
        k.target == "engine-override"
        and k.translation
        and k.path == "DensifyPointCloud.number-views-fuse"
    )


def test_every_engine_override_knob_names_a_catalogue_path() -> None:
    meshroom = load_catalogue()
    openmvs = load_openmvs_catalogue()
    for k in KNOBS:
        if k.target != "engine-override":
            assert k.path is None
        elif k.engines == ("openmvs",):
            openmvs.option(k.path)
        else:
            meshroom.parameter(k.path)


def test_unknown_knob_names_the_valid_ids() -> None:
    with pytest.raises(UnknownKnobError, match="min-consistent-cams"):
        knob("min-cams")


def test_stock_value_reads_the_experiment_setting(tmp_path: Path) -> None:
    config = _config(tmp_path, **{"DepthMapFilter.minNumOfConsistentCams": 2})
    assert stock_value(knob("min-consistent-cams"), config, load_catalogue()) == 2


def test_stock_value_reads_the_openmvs_setting(tmp_path: Path) -> None:
    config = _config(tmp_path, "openmvs", **{"DensifyPointCloud.number-views-fuse": 5})
    assert stock_value(knob("min-views"), config, load_catalogue()) == 5


def test_an_openmvs_knob_reads_the_openmvs_setting_whatever_its_engine_order(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path, "openmvs", **{"DensifyPointCloud.number-views-fuse": 5})
    widened = knob("min-views").model_copy(update={"engines": ("meshroom", "openmvs")})
    assert stock_value(widened, config, load_catalogue()) == 5


def test_stock_value_falls_back_to_catalogue_default(tmp_path: Path) -> None:
    config = _config(tmp_path)
    catalogue = load_catalogue()
    k = knob("large-triangles")
    set_paths = {s.path for s in config.settings}
    assert k.path not in set_paths
    assert stock_value(k, config, catalogue) == catalogue.parameter(k.path).default


def test_openmvs_stock_falls_back_to_catalogue_default(tmp_path: Path) -> None:
    config = _config(tmp_path, "openmvs")
    expected = load_openmvs_catalogue().option("DensifyPointCloud.number-views-fuse").default
    assert stock_value(knob("min-views"), config, load_catalogue()) == expected


def test_fused_cloud_and_cut_knobs_have_no_stock_engine_value(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert stock_value(knob("max-sim"), config, load_catalogue()) is None
    assert stock_value(knob("cloud-distance"), config, load_catalogue()) is None
