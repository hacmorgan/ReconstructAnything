import numpy as np
import pytest

from reconstruct_anything.engine.catalogue import (
    Catalogue,
    CatalogueError,
    load_catalogue,
)


@pytest.fixture(scope="module")
def cat() -> Catalogue:
    return load_catalogue()


def test_reports_engine_version(cat):
    assert cat.engine == "meshroom"
    assert cat.version == "2025.1.0"
    assert cat.alicevision_version == "3.3.0"
    assert len(cat.node_types()) == 103
    assert "DepthMap" in cat.node_types()


def test_unknown_catalogue_version_is_rejected():
    with pytest.raises(CatalogueError, match="2025.1.0"):
        load_catalogue("1999.0.0")


def test_node_info(cat):
    node = cat.node("DepthMap")
    assert node.type == "DepthMap"
    assert node.category
    assert node.documentation
    assert node.gpu
    with pytest.raises(CatalogueError, match="DepthMap"):
        cat.node("Depthmap")


def test_downscale_choices(cat):
    p = cat.parameter("DepthMap.downscale")
    assert p.kind == "ChoiceParam"
    assert p.default == 2
    assert p.choices == (1, 2, 4, 8, 16)
    assert p.exclusive is True
    assert p.invalidates is True
    assert not p.is_output


def test_nested_param_with_range(cat):
    p = cat.parameter("DepthMap.sgm.sgmWSH")
    assert p.kind == "IntParam"
    assert p.default == 4
    assert (p.min, p.max) == (1, 20)


def test_known_defaults(cat):
    assert cat.parameter("DepthMapFilter.minNumOfConsistentCams").default == 3
    assert cat.parameter("Meshing.useBoundingBox").default is False
    p = cat.parameter("Texturing.colorMapping.colorMappingFileType")
    assert p.default == "exr"
    assert "jpg" in p.choices


def test_three_level_path(cat):
    assert cat.parameter("Meshing.boundingBox.bboxScale.x").kind == "FloatParam"


def test_group_and_list_are_reportable(cat):
    assert cat.parameter("DepthMap.tiling").kind == "GroupAttribute"
    assert cat.parameter("CameraInit.viewpoints").kind == "ListAttribute"


def test_outputs_are_flagged(cat):
    assert cat.parameter("DepthMap.output").is_output


@pytest.mark.parametrize(
    ("path", "suggestion"),
    [
        ("DepthMap.sgmWSH", "DepthMap.sgm.sgmWSH"),
        ("DepthMap.downscal", "DepthMap.downscale"),
        ("Depthmap.downscale", "DepthMap.downscale"),
        ("DraftMeshing.maxPoints", "Meshing"),
    ],
)
def test_misspellings_suggest_nearest(cat, path, suggestion):
    with pytest.raises(CatalogueError) as exc:
        cat.validate(path, 1)
    assert suggestion in str(exc.value)
    assert "Unknown" in str(exc.value)


def test_unknown_parameter_without_close_name_suggests_by_keyword(cat):
    with pytest.raises(CatalogueError) as exc:
        cat.validate("DepthMap.tileSize", 512)
    assert "DepthMap.tiling.tileBufferWidth" in str(exc.value)


def test_unknown_node_with_nothing_close_lists_no_suggestion(cat):
    with pytest.raises(CatalogueError, match="Unknown node 'Zzzzzz'"):
        cat.validate("Zzzzzz.x", 1)


def test_node_only_path_is_rejected(cat):
    with pytest.raises(CatalogueError, match="parameter"):
        cat.validate("DepthMap", 1)


def test_list_element_path_is_unsupported(cat):
    with pytest.raises(CatalogueError, match="CameraInit.viewpoints"):
        cat.validate("CameraInit.viewpoints.path", "x.jpg")


@pytest.mark.parametrize(
    ("path", "value", "expected"),
    [
        ("DepthMap.sgm.sgmWSH", 5, 5),
        ("DepthMap.sgm.sgmWSH", 5.0, 5),
        ("DepthMap.downscale", 4, 4),
        ("DepthMap.minViewAngle", 3, 3.0),
        ("Meshing.useBoundingBox", True, True),
        ("Texturing.colorMapping.colorMappingFileType", "jpg", "jpg"),
    ],
)
def test_valid_values_are_normalised(cat, path, value, expected):
    out = cat.validate(path, value)
    assert out == expected
    assert type(out) is type(expected)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("DepthMap.sgm.sgmWSH", 5.5, "integer"),
        ("DepthMap.sgm.sgmWSH", "5", "integer"),
        ("DepthMap.sgm.sgmWSH", True, "integer"),
        ("DepthMap.sgm.sgmWSH", 21, r"range 1\.\.20"),
        ("DepthMap.sgm.sgmWSH", 0, r"range 1\.\.20"),
        ("DepthMap.minViewAngle", "x", "number"),
        ("DepthMap.minViewAngle", True, "number"),
        ("DepthMap.minViewAngle", float("nan"), "finite"),
        ("Meshing.useBoundingBox", 1, "boolean"),
        ("DepthMap.downscale", 3, r"one of \[1, 2, 4, 8, 16\]"),
        ("DepthMap.downscale", True, r"one of"),
        ("Texturing.colorMapping.colorMappingFileType", "bmp", "one of"),
        ("DepthMap.comment", 3, "string"),
    ],
)
def test_bad_values_are_rejected(cat, path, value, message):
    with pytest.raises(CatalogueError, match=message) as exc:
        cat.validate(path, value)
    assert path in str(exc.value)


def test_group_is_not_settable(cat):
    with pytest.raises(CatalogueError, match="group.*DepthMap.tiling.tileBufferWidth"):
        cat.validate("DepthMap.tiling", {"tileBufferWidth": 1})


def test_list_is_not_settable(cat):
    with pytest.raises(CatalogueError, match="list"):
        cat.validate("CameraInit.viewpoints", [])


def test_output_is_not_settable(cat):
    with pytest.raises(CatalogueError, match="output"):
        cat.validate("DepthMap.output", "/tmp/x")


def test_non_exclusive_choice_takes_list_subset(cat):
    path = "FeatureExtraction.describerTypes"
    info = cat.parameter(path)
    assert not info.exclusive
    first, second = info.choices[:2]
    assert cat.validate(path, [first]) == [first]
    assert cat.validate(path, (second, first, second)) == [second, first]
    with pytest.raises(CatalogueError, match="list of choices"):
        cat.validate(path, first)
    with pytest.raises(CatalogueError, match="not valid"):
        cat.validate(path, ["__nope__"])
    with pytest.raises(CatalogueError, match="at least one"):
        cat.validate(path, [])


def test_int_choice_accepts_integral_float_and_returns_the_choice(cat):
    out = cat.validate("DepthMap.downscale", 4.0)
    assert out == 4
    assert type(out) is int
    assert cat.validate("DepthMap.downscale", np.float64(8)) == 8
    with pytest.raises(CatalogueError):
        cat.validate("DepthMap.downscale", 4.5)


def test_bool_does_not_match_int_choice(cat):
    with pytest.raises(CatalogueError):
        cat.validate("DepthMap.downscale", True)
    with pytest.raises(CatalogueError):
        cat.validate("DepthMap.downscale", np.True_)


def _settable_leaves(cat):
    return [
        p
        for p in cat.parameters()
        if not p.is_output and p.kind not in ("GroupAttribute", "ListAttribute")
    ]


def test_every_settable_default_round_trips(cat):
    leaves = _settable_leaves(cat)
    assert len(leaves) > 800
    for p in leaves:
        if p.default is None:
            continue
        assert cat.validate(p.path, p.default) == p.default, p.path


def test_out_of_range_default_is_accepted_but_other_values_are_not(cat):
    p = cat.parameter("StructureFromMotion.localBAGraphDistance")
    assert p.default < p.min
    assert cat.validate(p.path, p.default) == p.default
    with pytest.raises(CatalogueError, match=r"UI range.*allow_out_of_range=True"):
        cat.validate(p.path, p.default - 1)


def test_allow_out_of_range_overrides_the_range(cat):
    assert cat.validate("DepthMap.sgm.sgmWSH", 99, allow_out_of_range=True) == 99
    with pytest.raises(CatalogueError, match="integer"):
        cat.validate("DepthMap.sgm.sgmWSH", 99.5, allow_out_of_range=True)


def test_numpy_values_are_normalised(cat):
    out = cat.validate("DepthMap.sgm.sgmWSH", np.int64(5))
    assert (out, type(out)) == (5, int)
    out = cat.validate("DepthMap.sgm.sgmWSH", np.float32(5))
    assert (out, type(out)) == (5, int)
    out = cat.validate("DepthMap.minViewAngle", np.float32(3))
    assert (out, type(out)) == (3.0, float)
    out = cat.validate("Meshing.useBoundingBox", np.True_)
    assert out is True
    with pytest.raises(CatalogueError, match="integer"):
        cat.validate("DepthMap.sgm.sgmWSH", np.bool_(True))


def test_error_messages_survive_unjsonable_values(cat):
    for bad in (np.float32(0.5), {1}, object()):
        with pytest.raises(CatalogueError):
            cat.validate("DepthMap.sgm.sgmWSH", bad)


def test_leaf_substring_suggests_nested_param(cat):
    with pytest.raises(CatalogueError, match=r"Texturing\.colorMapping\.colorMappingFileType"):
        cat.validate("Texturing.fileType", "jpg")


def test_trailing_dot_gets_a_hint(cat):
    with pytest.raises(CatalogueError, match="trailing"):
        cat.parameter("DepthMap.")


def test_parameters_of_empty_node_name_is_an_error(cat):
    with pytest.raises(CatalogueError, match="Unknown node"):
        list(cat.parameters(""))


def test_load_catalogue_is_cached():
    assert load_catalogue() is load_catalogue()


def test_enabled_dynamic_is_carried(cat):
    dynamic = [p for p in cat.parameters() if p.enabled_dynamic]
    assert dynamic
    assert all(r.enabled_dynamic for r in cat.search(dynamic[0].leaf) if r.path == dynamic[0].path)
    assert not cat.parameter("DepthMap.downscale").enabled_dynamic


def test_invalidates_is_bool_for_leaves(cat):
    assert all(isinstance(p.invalidates, bool) for p in _settable_leaves(cat))
    assert cat.parameter("DepthMap.tiling").invalidates is None


def test_search_tile_finds_tiling_params(cat):
    paths = [r.path for r in cat.search("tile", node="DepthMap")]
    assert "DepthMap.tiling.tileBufferWidth" in paths
    assert "DepthMap.tiling.tileBufferHeight" in paths


def test_search_consistent_cameras(cat):
    paths = [r.path for r in cat.search("consistent cameras")]
    assert paths[:2] == [
        "DepthMapFilter.minNumOfConsistentCams",
        "DepthMapFilter.minNumOfConsistentCamsWithLowSimilarity",
    ]


def test_search_exact_name_ranks_first_and_carries_details(cat):
    results = cat.search("downscale")
    assert all(r.path.endswith(".downscale") for r in results[:4])
    exact = next(r for r in results if r.path == "DepthMap.downscale")
    assert exact.default == 2
    assert exact.choices == (1, 2, 4, 8, 16)
    assert "\n" not in exact.description
    assert exact.description.startswith("Downscale the input images")


def test_search_finds_node_types(cat):
    results = cat.search("meshing")
    assert any(r.kind == "node" and r.path == "Meshing" for r in results)


def test_search_is_deterministic_and_limited(cat):
    assert cat.search("size", limit=5) == cat.search("size", limit=5)
    assert len(cat.search("size", limit=5)) == 5


def test_search_can_hide_advanced(cat):
    assert all(not r.advanced for r in cat.search("size", include_advanced=False))


def test_search_no_match(cat):
    assert cat.search("qqqqzzzz") == []


def test_search_skips_internal_inputs_and_lists_by_default(cat):
    paths = [r.path for r in cat.search("color", limit=40)]
    assert "Texturing.colorMapping.colorMappingFileType" in paths
    assert "DepthMap.color" not in paths
    internal = [r.path for r in cat.search("color", include_internal=True, limit=500)]
    assert "DepthMap.color" in internal
    assert "CameraInit.viewpoints" not in [r.path for r in cat.search("viewpoints")]
    assert "CameraInit.viewpoints" in [
        r.path for r in cat.search("viewpoints", include_internal=True)
    ]
