from importlib import resources
from pathlib import Path
from typing import Any

import pytest
import yaml

from reconstruct_anything.engine.catalogue import load_catalogue
from reconstruct_anything.engine.recipes import (
    RecipeError,
    RecipeLibrary,
    RecipeRef,
    load_recipe_library,
)

STARTERS = {"thin-structures", "reflective", "textured-background", "low-vram", "draft"}


@pytest.fixture(scope="module")
def library() -> RecipeLibrary:
    return load_recipe_library()


def _recipe(recipe_id: str, **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": recipe_id,
        "version": 1,
        "title": recipe_id.title(),
        "summary": "A test recipe.",
        "targets": ["thin-structures"],
        "engine_versions": ["2025.1.0"],
        "changes": [
            {
                "path": "DepthMap.maxTCams",
                "value": 8,
                "reason": "Fewer neighbours.",
                "confidence": "plausible",
            }
        ],
        "effects": {"time": "lower", "vram": "lower", "noise": "higher"},
    }
    data.update(overrides)
    return data


def _write(directory: Path, *recipes: dict[str, Any], name: str | None = None) -> Path:
    for recipe in recipes:
        filename = name or f"{recipe['id']}.yaml"
        (directory / filename).write_text(yaml.safe_dump(recipe, sort_keys=False))
    return directory


def _change(path: str, value: Any, reason: str = "Because.", **extra: Any) -> dict[str, Any]:
    return {"path": path, "value": value, "reason": reason, "confidence": "plausible", **extra}


# --- shipped starter recipes -------------------------------------------------------------


def test_starter_recipes_ship_as_package_data():
    shipped = resources.files("reconstruct_anything.engine").joinpath("recipe_data")
    assert {p.name for p in shipped.iterdir() if p.name.endswith(".yaml")} == {
        f"{r}.yaml" for r in STARTERS
    }


def test_all_starter_recipes_load(library):
    assert {r.id for r in library.all()} == STARTERS
    assert library.unsupported == {}
    assert library.engine_version == "2025.1.0"


def test_starter_changes_use_exact_catalogue_paths_and_normalised_values(library):
    cat = load_catalogue()
    for recipe in library.all():
        assert "2025.1.0" in recipe.engine_versions
        for change in recipe.changes:
            info = cat.parameter(change.path)
            assert info.path == change.path
            assert change.value == cat.validate(
                change.path, change.value, allow_out_of_range=change.allow_out_of_range
            )
            assert change.reason.strip()


def test_starter_recipes_declare_targets_or_conditions(library):
    assert library.get("thin-structures").targets == ("thin-structures",)
    assert library.get("reflective").targets == ("reflective",)
    assert library.get("textured-background").requires == ("object-frame",)
    assert library.get("low-vram").conditions == ("limited-vram",)
    assert library.get("draft").conditions == ("fast-preview",)
    assert library.get("draft").effects.time == "lower"
    assert library.get("low-vram").effects.vram == "lower"
    thin = library.get("thin-structures")
    assert (thin.effects.time, thin.effects.vram) == ("higher", "higher")
    assert next(c for c in thin.changes if c.path == "DepthMap.downscale").value == 1
    assert library.get("textured-background").changes == ()


def test_starter_declared_conflicts(library):
    declared = {(r.id, c.recipe) for r in library.all() for c in r.conflicts}
    assert declared == {("thin-structures", "draft")}


def test_thin_structures_combines_with_low_vram(library):
    composed = library.compose(["thin-structures", "low-vram"])
    assert composed.as_overrides()["DepthMap.downscale"] == 1
    assert composed.as_overrides()["DepthMap.tiling.tileBufferWidth"] == 512


def test_for_traits(library):
    assert [r.id for r in library.for_traits(["reflective", "low-light"])] == ["reflective"]
    assert library.for_traits(["low-light"]) == ()
    with pytest.raises(RecipeError, match="shiny"):
        library.for_traits(["shiny"])


def test_get_unknown_id_suggests_nearest(library):
    with pytest.raises(RecipeError, match="'thin-structures'") as err:
        library.get("thin-structure")
    assert "draft" in str(err.value)


# --- compose -----------------------------------------------------------------------------


@pytest.mark.parametrize("order", [("draft", "thin-structures"), ("thin-structures", "draft")])
def test_declared_conflict_is_rejected_naming_both(library, order):
    with pytest.raises(RecipeError) as err:
        library.compose(order)
    message = str(err.value)
    assert "'draft'" in message and "'thin-structures'" in message
    assert "conflict" in message
    assert ".." not in message


def test_identical_value_overlap_is_allowed_with_both_sources(library):
    composed = library.compose(["thin-structures", "reflective"])
    shared = composed.change("DepthMapFilter.minNumOfConsistentCamsWithLowSimilarity")
    assert shared.value == 3
    assert [s.recipe for s in shared.sources] == ["thin-structures", "reflective"]
    assert len({c.path for c in composed.changes}) == len(composed.changes)


def test_compose_keeps_provenance_and_order(library):
    composed = library.compose(["low-vram", "textured-background"])
    assert composed.recipes == (
        RecipeRef(id="low-vram", version=1),
        RecipeRef(id="textured-background", version=1),
    )
    assert composed.requires == ("object-frame",)
    first = composed.changes[0]
    low_vram = library.get("low-vram")
    assert first.path == low_vram.changes[0].path
    assert first.sources[0].recipe == "low-vram"
    assert first.sources[0].reason == low_vram.changes[0].reason
    assert first.sources[0].confidence == low_vram.changes[0].confidence
    assert first.sources[0].version == low_vram.version
    assert first.sources[0].out_of_range_reason is None
    assert composed.as_overrides()[first.path] == first.value


def test_compose_rejects_repeated_and_unknown_ids(library):
    with pytest.raises(RecipeError, match="more than once"):
        library.compose(["draft", "draft"])
    with pytest.raises(RecipeError, match="Unknown recipe 'nope'"):
        library.compose(["nope"])
    with pytest.raises(RecipeError) as err:
        library.compose(["nope", "draft", "nada"])
    assert "'nope'" in str(err.value) and "'nada'" in str(err.value)


def test_compose_nothing_is_empty(library):
    composed = library.compose([])
    assert composed.changes == ()
    assert composed.as_overrides() == {}


def test_merge_keeps_out_of_range_allowance_from_either_source(tmp_path):
    allowed = _change(
        "DepthMap.maxTCams", 8, allow_out_of_range=True, out_of_range_reason="Belt and braces."
    )
    _write(
        tmp_path,
        _recipe("one", changes=[_change("DepthMap.maxTCams", 8)]),
        _recipe("two", changes=[allowed]),
    )
    shared = load_recipe_library(path=tmp_path).compose(["one", "two"]).changes[0]
    assert shared.allow_out_of_range is True
    assert [s.out_of_range_reason for s in shared.sources] == [None, "Belt and braces."]


def test_non_exclusive_choices_compare_ignoring_order(tmp_path):
    path = "FeatureExtraction.describerTypes"
    _write(
        tmp_path,
        _recipe("one", changes=[_change(path, ["dspsift", "akaze"])]),
        _recipe("two", changes=[_change(path, ["akaze", "dspsift"])]),
    )
    composed = load_recipe_library(path=tmp_path).compose(["one", "two"])
    assert composed.change(path).value == ("dspsift", "akaze")
    assert len(composed.change(path).sources) == 2


def test_three_way_implicit_clash_reports_every_pair(tmp_path):
    _write(
        tmp_path,
        _recipe("one", changes=[_change("DepthMap.maxTCams", 8)]),
        _recipe("two", changes=[_change("DepthMap.maxTCams", 6)]),
        _recipe("three", changes=[_change("DepthMap.maxTCams", 4)]),
    )
    with pytest.raises(RecipeError) as err:
        load_recipe_library(path=tmp_path).compose(["one", "two", "three"])
    message = str(err.value)
    assert "'one' and 'two'" in message and "'one' and 'three'" in message
    assert "'three' to 4" in message


def test_implicit_conflict_names_path_and_both_values(tmp_path):
    _write(
        tmp_path,
        _recipe("one", changes=[_change("DepthMap.maxTCams", 8)]),
        _recipe("two", changes=[_change("DepthMap.maxTCams", 6)]),
    )
    lib = load_recipe_library(path=tmp_path)
    with pytest.raises(RecipeError) as err:
        lib.compose(["one", "two"])
    message = str(err.value)
    for part in ("'one'", "'two'", "'DepthMap.maxTCams'", "8", "6"):
        assert part in message


# --- engine versions ---------------------------------------------------------------------


def test_recipe_not_supporting_the_pinned_engine_is_excluded(tmp_path):
    _write(
        tmp_path,
        _recipe("current"),
        # Validated only against its own engine, so a path this catalogue lacks is fine here.
        _recipe(
            "future",
            engine_versions=["2026.1.0"],
            changes=[_change("DepthMap.notInThisVersion", 1)],
            conflicts=[{"recipe": "current", "reason": "Test."}],
        ),
    )
    lib = load_recipe_library(path=tmp_path)
    assert [r.id for r in lib.all()] == ["current"]
    assert "2026.1.0" in lib.unsupported["future"]
    for call in (lambda: lib.get("future"), lambda: lib.compose(["current", "future"])):
        with pytest.raises(RecipeError, match=r"'future' supports engine versions.*2025\.1\.0"):
            call()


def test_unknown_engine_version_has_no_catalogue(tmp_path):
    _write(tmp_path, _recipe("current"))
    with pytest.raises(RecipeError, match="1999.0.0"):
        load_recipe_library(engine_version="1999.0.0", path=tmp_path)


# --- schema ------------------------------------------------------------------------------


def test_recipe_with_no_changes_is_allowed(tmp_path):
    _write(tmp_path, _recipe("requires-only", changes=[], requires=["mask-set"]))
    recipe = load_recipe_library(path=tmp_path).get("requires-only")
    assert recipe.changes == ()
    assert recipe.requires == ("mask-set",)


def test_values_are_normalised_by_the_catalogue(tmp_path):
    _write(tmp_path, _recipe("norm", changes=[_change("DepthMap.downscale", 4.0)]))
    value = load_recipe_library(path=tmp_path).get("norm").changes[0].value
    assert value == 4 and isinstance(value, int)


def test_out_of_range_value_needs_explicit_allowance_and_reason(tmp_path):
    _write(tmp_path, _recipe("wide", changes=[_change("DepthMap.maxTCams", 30)]))
    with pytest.raises(RecipeError, match="outside the engine's UI range"):
        load_recipe_library(path=tmp_path)
    _write(
        tmp_path,
        _recipe("wide", changes=[_change("DepthMap.maxTCams", 30, allow_out_of_range=True)]),
    )
    with pytest.raises(RecipeError, match="out_of_range_reason"):
        load_recipe_library(path=tmp_path)
    _write(
        tmp_path,
        _recipe(
            "wide",
            changes=[
                _change(
                    "DepthMap.maxTCams",
                    30,
                    allow_out_of_range=True,
                    out_of_range_reason="The engine accepts it.",
                )
            ],
        ),
    )
    assert load_recipe_library(path=tmp_path).get("wide").changes[0].value == 30


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"targets": ["shiny"]}, "unknown scene trait 'shiny'"),
        ({"targets": [], "conditions": ["sunny"]}, "sunny"),
        ({"requires": ["tripod"]}, "tripod"),
        ({"targets": []}, "at least one target trait or condition"),
        ({"changes": [_change("DepthMap.maxTCams", 8, reason="  ")]}, "reason"),
        (
            {"changes": [{"path": "DepthMap.maxTCams", "value": 8, "confidence": "plausible"}]},
            "reason",
        ),
        ({"changes": [_change("DepthMap.maxTCams", 8) | {"confidence": "sure"}]}, "confidence"),
        (
            {"changes": [_change("DepthMap.maxTCams", 8), _change("DepthMap.maxTCams", 6)]},
            "'DepthMap.maxTCams' is set more than once",
        ),
        ({"changes": [_change("DepthMap.maxTCam", 8)]}, "Did you mean: DepthMap.maxTCams"),
        ({"changes": [_change("DepthMap.maxTCams", "many")]}, "expects an integer"),
        ({"effects": {"time": "faster", "vram": "same", "noise": "same"}}, "time"),
        ({"version": 0}, "version"),
        ({"engine_versions": []}, "engine_versions"),
        ({"surprise": True}, "surprise"),
        ({"conflicts": [{"recipe": "ghost", "reason": "x"}]}, "unknown recipe 'ghost'"),
        ({"conflicts": [{"recipe": "bad", "reason": "x"}]}, "conflicts with itself"),
    ],
)
def test_schema_errors_name_the_file_and_problem(tmp_path, overrides, expected):
    _write(tmp_path, _recipe("bad", **overrides))
    with pytest.raises(RecipeError, match="bad.yaml") as err:
        load_recipe_library(path=tmp_path)
    assert expected in str(err.value)


def test_id_must_match_filename(tmp_path):
    _write(tmp_path, _recipe("inner"), name="outer.yaml")
    with pytest.raises(RecipeError, match="outer.yaml.*'inner'.*'outer'"):
        load_recipe_library(path=tmp_path)


def test_id_must_be_kebab_case(tmp_path):
    _write(tmp_path, _recipe("Not_Kebab"))
    with pytest.raises(RecipeError, match="kebab-case"):
        load_recipe_library(path=tmp_path)


def test_errors_from_every_file_are_reported_together(tmp_path):
    _write(tmp_path, _recipe("a", targets=["shiny"]), _recipe("b", version=0))
    with pytest.raises(RecipeError) as err:
        load_recipe_library(path=tmp_path)
    assert "a.yaml" in str(err.value) and "b.yaml" in str(err.value)


def test_non_mapping_yaml_is_rejected(tmp_path):
    (tmp_path / "list.yaml").write_text("- 1\n- 2\n")
    with pytest.raises(RecipeError, match="list.yaml.*mapping"):
        load_recipe_library(path=tmp_path)


def test_invalid_yaml_is_rejected(tmp_path):
    (tmp_path / "broken.yaml").write_text("id: [unclosed\n")
    with pytest.raises(RecipeError, match="broken.yaml"):
        load_recipe_library(path=tmp_path)


def test_missing_directory_is_rejected(tmp_path):
    with pytest.raises(RecipeError, match="absent"):
        load_recipe_library(path=tmp_path / "absent")


def test_empty_directory_is_rejected(tmp_path):
    with pytest.raises(RecipeError, match="no recipes"):
        load_recipe_library(path=tmp_path)
