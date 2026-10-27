import pytest

from reconstruct_anything.traits import SCENE_TRAITS, trait_description


def test_starter_vocabulary_is_kebab_case_with_descriptions() -> None:
    assert {
        "thin-structures",
        "reflective",
        "textured-background",
        "low-texture",
        "repetitive-texture",
        "transparent",
        "low-light",
        "motion-blur",
    } <= set(SCENE_TRAITS)
    for trait_id, description in SCENE_TRAITS.items():
        assert trait_id == trait_id.lower() and " " not in trait_id
        assert description.strip()


def test_lookup_returns_the_description() -> None:
    assert trait_description("reflective") == SCENE_TRAITS["reflective"]


def test_unknown_trait_lists_the_valid_ids() -> None:
    with pytest.raises(ValueError, match="unknown scene trait 'shiny'") as error:
        trait_description("shiny")
    for trait_id in SCENE_TRAITS:
        assert trait_id in str(error.value)


def test_vocabulary_is_read_only() -> None:
    with pytest.raises(TypeError):
        SCENE_TRAITS["new"] = "x"  # type: ignore[index]
