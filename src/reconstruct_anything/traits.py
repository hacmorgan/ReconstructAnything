"""The scene-trait vocabulary shared by Scene Assessments and the Recipe Library.

An assessment may only claim, and a recipe may only target, a trait listed here, so the two
always speak the same language. Add a trait by adding an entry.
"""

from collections.abc import Mapping
from types import MappingProxyType

SCENE_TRAITS: Mapping[str, str] = MappingProxyType(
    {
        "thin-structures": "Legs, wires, struts or edges only a few pixels wide.",
        "reflective": "Specular metal, lacquer or gloss causing view-dependent highlights.",
        "textured-background": (
            "A strongly textured floor or backdrop (e.g. patterned carpet) that dominates the "
            "features."
        ),
        "low-texture": "Large uniform surfaces with little detail to match.",
        "repetitive-texture": (
            "Repeated patterns (e.g. identical bars or keys) that cause false matches."
        ),
        "transparent": "Glass or clear plastic.",
        "low-light": "A dark or noisy capture.",
        "motion-blur": "Frames smeared by camera or subject movement.",
    }
)


def trait_description(trait_id: str) -> str:
    """The description of `trait_id`; ValueError listing the valid ids if it is unknown."""
    try:
        return SCENE_TRAITS[trait_id]
    except KeyError:
        raise ValueError(
            f"unknown scene trait {trait_id!r}; valid traits: {', '.join(SCENE_TRAITS)}"
        ) from None
