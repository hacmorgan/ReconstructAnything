"""The Recipe Library: versioned, named parameter deltas the agent picks and combines.

Recipes are YAML data (one file per recipe, named after its id) so others can contribute them.
Each declares the scene traits or conditions it targets, every parameter change with its reason
and how well-established it is, its expected effect on time / VRAM / noise, the recipes it
conflicts with, and the engine versions it supports.

Every change is validated against the Engine Catalogue of the library's engine version when the
library loads. A recipe whose `engine_versions` excludes that version is not loaded into the
library: it is listed in `RecipeLibrary.unsupported` with the reason, and asking for it (`get` or
`compose`) is an error. Its changes are not checked, since this catalogue cannot speak for
another engine.

Error text is written for an LLM agent: ids and paths appear exactly as they must be typed.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from ..traits import trait_description
from .catalogue import DEFAULT_VERSION, Catalogue, CatalogueError, load_catalogue

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
_KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_CLOSE_MATCHES = 3

RECIPE_CONDITIONS: Mapping[str, str] = MappingProxyType(
    {
        "limited-vram": "The GPU has little free memory (for example about 2 GiB).",
        "fast-preview": "A quick, lower-quality result is wanted before committing to a full run.",
    }
)

RECIPE_REQUIREMENTS: Mapping[str, str] = MappingProxyType(
    {
        "object-frame": "An accepted Object Frame, whose bounding box the pipeline injects.",
        "mask-set": "A Mask Set separating the subject from its surroundings.",
    }
)

Confidence = Literal["established", "plausible", "speculative"]
Effect = Literal["lower", "same", "higher"]


class RecipeError(ValueError):
    """A recipe, or a combination of recipes, the library does not accept."""


def _not_blank(value: str, what: str) -> str:
    if not value.strip():
        raise ValueError(f"{what} must not be blank")
    return value


def _from_vocabulary(values: tuple[str, ...], vocabulary: Mapping[str, str], what: str) -> None:
    for value in values:
        if value not in vocabulary:
            raise ValueError(f"unknown {what} {value!r}; valid: {', '.join(vocabulary)}")


class Change(BaseModel):
    """One parameter change. `value` is the catalogue-normalised value once loaded."""

    model_config = _MODEL_CONFIG

    path: str
    value: Any
    reason: str
    confidence: Confidence
    allow_out_of_range: bool = False
    out_of_range_reason: str | None = None

    @field_validator("reason")
    @classmethod
    def _reason_given(cls, reason: str) -> str:
        return _not_blank(reason, "reason")

    @model_validator(mode="after")
    def _out_of_range_explained(self) -> Self:
        explained = bool(self.out_of_range_reason and self.out_of_range_reason.strip())
        if self.allow_out_of_range and not explained:
            raise ValueError(
                f"'{self.path}' sets allow_out_of_range, so it needs an out_of_range_reason"
            )
        if self.out_of_range_reason is not None and not self.allow_out_of_range:
            raise ValueError(f"'{self.path}' gives out_of_range_reason without allow_out_of_range")
        return self


class Effects(BaseModel):
    """Expected effect relative to running without the recipe."""

    model_config = _MODEL_CONFIG

    time: Effect
    vram: Effect
    noise: Effect
    notes: str | None = None


class Conflict(BaseModel):
    model_config = _MODEL_CONFIG

    recipe: str
    reason: str

    @field_validator("reason")
    @classmethod
    def _reason_given(cls, reason: str) -> str:
        return _not_blank(reason, "conflict reason")


class Recipe(BaseModel):
    model_config = _MODEL_CONFIG

    id: str
    version: PositiveInt
    title: str
    summary: str
    targets: tuple[str, ...] = ()
    conditions: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    engine_versions: tuple[str, ...] = Field(min_length=1)
    # A recipe may change nothing and only declare what it requires (e.g. an Object Frame).
    changes: tuple[Change, ...] = ()
    effects: Effects
    conflicts: tuple[Conflict, ...] = ()

    @field_validator("id")
    @classmethod
    def _kebab_id(cls, recipe_id: str) -> str:
        if not _KEBAB.match(recipe_id):
            raise ValueError(f"id {recipe_id!r} must be kebab-case, e.g. 'low-vram'")
        return recipe_id

    @field_validator("title", "summary")
    @classmethod
    def _text_given(cls, text: str) -> str:
        return _not_blank(text, "title and summary")

    @field_validator("targets")
    @classmethod
    def _known_traits(cls, targets: tuple[str, ...]) -> tuple[str, ...]:
        for trait in targets:
            trait_description(trait)
        return targets

    @field_validator("conditions")
    @classmethod
    def _known_conditions(cls, conditions: tuple[str, ...]) -> tuple[str, ...]:
        _from_vocabulary(conditions, RECIPE_CONDITIONS, "condition")
        return conditions

    @field_validator("requires")
    @classmethod
    def _known_requirements(cls, requires: tuple[str, ...]) -> tuple[str, ...]:
        _from_vocabulary(requires, RECIPE_REQUIREMENTS, "requirement")
        return requires

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.targets and not self.conditions:
            raise ValueError("a recipe needs at least one target trait or condition")
        for label, values in (
            ("targets", self.targets),
            ("conditions", self.conditions),
            ("requires", self.requires),
            ("engine_versions", self.engine_versions),
        ):
            repeated = sorted(v for v, n in Counter(values).items() if n > 1)
            if repeated:
                raise ValueError(f"{label} repeats {repeated}")
        for path, n in Counter(c.path for c in self.changes).items():
            if n > 1:
                raise ValueError(f"'{path}' is set more than once")
        for conflict in self.conflicts:
            if conflict.recipe == self.id:
                raise ValueError(f"recipe '{self.id}' conflicts with itself")
        return self


class RecipeRef(BaseModel):
    model_config = _MODEL_CONFIG

    id: str
    version: PositiveInt


class ChangeSource(BaseModel):
    """Which recipe (and version) asked for an effective change, and why."""

    model_config = _MODEL_CONFIG

    recipe: str
    version: PositiveInt
    reason: str
    confidence: Confidence
    out_of_range_reason: str | None = None


class EffectiveChange(BaseModel):
    model_config = _MODEL_CONFIG

    path: str
    value: Any
    allow_out_of_range: bool
    # More than one source when several recipes set the same path to the same value.
    sources: tuple[ChangeSource, ...]


class ComposedRecipes(BaseModel):
    model_config = _MODEL_CONFIG

    # The library's engine version: the catalogue the changes were validated against.
    engine_version: str
    recipes: tuple[RecipeRef, ...]
    changes: tuple[EffectiveChange, ...]
    requires: tuple[str, ...]

    def change(self, path: str) -> EffectiveChange:
        for change in self.changes:
            if change.path == path:
                return change
        raise RecipeError(f"No composed recipe sets '{path}'.")

    def as_overrides(self) -> dict[str, Any]:
        return {c.path: c.value for c in self.changes}


def _near(name: str, options: Iterable[str]) -> str:
    near = difflib.get_close_matches(name, list(options), _CLOSE_MATCHES, 0.5)
    return f" Did you mean: {', '.join(f"'{n}'" for n in near)}?" if near else ""


def _frozen(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


def _same_value(a: Any, b: Any) -> bool:
    # Tuples only come from non-exclusive choices, whose order carries no meaning.
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and set(a) == set(b)
    return a == b


def _sentence(text: str) -> str:
    return text.strip().rstrip(".")


class RecipeLibrary:
    """The recipes that support one engine version, validated against its catalogue."""

    def __init__(
        self,
        engine_version: str,
        recipes: Mapping[str, Recipe],
        unsupported: Mapping[str, str],
    ) -> None:
        self.engine_version = engine_version
        self._recipes = dict(sorted(recipes.items()))
        self.unsupported: Mapping[str, str] = MappingProxyType(dict(sorted(unsupported.items())))

    def all(self) -> tuple[Recipe, ...]:
        return tuple(self._recipes.values())

    def get(self, recipe_id: str) -> Recipe:
        recipe = self._recipes.get(recipe_id)
        if recipe is not None:
            return recipe
        raise RecipeError(self._missing(recipe_id))

    def _missing(self, recipe_id: str) -> str:
        if recipe_id in self.unsupported:
            return f"Recipe '{recipe_id}' {self.unsupported[recipe_id]}."
        return (
            f"Unknown recipe '{recipe_id}'.{_near(recipe_id, self._recipes)} "
            f"Available: {', '.join(self._recipes)}."
        )

    def for_traits(self, traits: Iterable[str]) -> tuple[Recipe, ...]:
        """Recipes targeting any of `traits`: candidates for the agent, not a decision."""
        wanted = set(traits)
        for trait in wanted:
            try:
                trait_description(trait)
            except ValueError as err:
                raise RecipeError(str(err)) from None
        return tuple(r for r in self._recipes.values() if wanted.intersection(r.targets))

    def compose(self, recipe_ids: Sequence[str]) -> ComposedRecipes:
        """The effective changes of `recipe_ids` in order, or RecipeError naming every clash.

        Declared conflicts (in either direction) are rejected, as are two recipes setting one
        path to different values; the same value from several recipes is kept once, citing each.
        """
        repeated = sorted(i for i, n in Counter(recipe_ids).items() if n > 1)
        if repeated:
            raise RecipeError(f"Recipes given more than once: {', '.join(repeated)}.")
        missing = [self._missing(i) for i in recipe_ids if i not in self._recipes]
        if missing:
            raise RecipeError(" ".join(missing))
        recipes = [self._recipes[i] for i in recipe_ids]
        problems = self._declared_conflicts(recipes)
        merged: dict[str, EffectiveChange] = {}
        owner: dict[str, str] = {}
        for recipe in recipes:
            for change in recipe.changes:
                source = ChangeSource(
                    recipe=recipe.id,
                    version=recipe.version,
                    reason=change.reason,
                    confidence=change.confidence,
                    out_of_range_reason=change.out_of_range_reason,
                )
                current = merged.get(change.path)
                if current is None:
                    owner[change.path] = recipe.id
                    merged[change.path] = EffectiveChange(
                        path=change.path,
                        value=change.value,
                        allow_out_of_range=change.allow_out_of_range,
                        sources=(source,),
                    )
                elif _same_value(current.value, change.value):
                    merged[change.path] = current.model_copy(
                        update={
                            "allow_out_of_range": current.allow_out_of_range
                            or change.allow_out_of_range,
                            "sources": (*current.sources, source),
                        }
                    )
                else:
                    problems.append(
                        f"recipes '{owner[change.path]}' and '{recipe.id}' both set "
                        f"'{change.path}': '{owner[change.path]}' to {current.value!r}, "
                        f"'{recipe.id}' to {change.value!r}"
                    )
        if problems:
            raise RecipeError("Cannot compose: " + "; ".join(problems) + ".")
        requires = dict.fromkeys(r for recipe in recipes for r in recipe.requires)
        return ComposedRecipes(
            engine_version=self.engine_version,
            recipes=tuple(RecipeRef(id=r.id, version=r.version) for r in recipes),
            changes=tuple(merged.values()),
            requires=tuple(requires),
        )

    @staticmethod
    def _declared_conflicts(recipes: Sequence[Recipe]) -> list[str]:
        problems = []
        for i, first in enumerate(recipes):
            for second in recipes[i + 1 :]:
                for declarer, other in ((first, second), (second, first)):
                    for conflict in declarer.conflicts:
                        if conflict.recipe == other.id:
                            problems.append(
                                f"recipe '{declarer.id}' declares a conflict with "
                                f"'{other.id}': {_sentence(conflict.reason)}"
                            )
        return problems


def _format_validation(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        msg = e["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def _parse(entry: Traversable) -> Recipe:
    try:
        data = yaml.safe_load(entry.read_text(encoding="utf-8"))
    except yaml.YAMLError as err:
        raise RecipeError(f"not valid YAML ({err})") from None
    if not isinstance(data, dict):
        raise RecipeError("must be a YAML mapping of recipe fields")
    try:
        recipe = Recipe.model_validate(data)
    except ValidationError as err:
        raise RecipeError(_format_validation(err)) from None
    stem = entry.name.removesuffix(".yaml")
    if recipe.id != stem:
        raise RecipeError(f"id '{recipe.id}' must match the filename '{stem}'")
    return recipe


def _with_catalogue_values(recipe: Recipe, catalogue: Catalogue) -> Recipe:
    changes = []
    errors = []
    for change in recipe.changes:
        try:
            value = catalogue.validate(
                change.path, change.value, allow_out_of_range=change.allow_out_of_range
            )
        except CatalogueError as err:
            errors.append(_sentence(str(err)) + ".")
            continue
        changes.append(change.model_copy(update={"value": _frozen(value)}))
    if errors:
        raise RecipeError(" ".join(errors))
    return recipe.model_copy(update={"changes": tuple(changes)})


def _shipped() -> Traversable:
    return resources.files(__package__).joinpath("recipe_data")


def load_recipe_library(
    engine_version: str = DEFAULT_VERSION, path: str | Path | None = None
) -> RecipeLibrary:
    """The recipes in `path` (default: the shipped ones) for `engine_version`.

    Raises RecipeError listing every invalid recipe file at once.
    """
    try:
        catalogue = load_catalogue(engine_version)
    except CatalogueError as err:
        raise RecipeError(str(err)) from None
    directory: Traversable = _shipped() if path is None else Path(path)
    if not directory.is_dir():
        raise RecipeError(f"Recipe directory {directory} does not exist.")
    entries = sorted(
        (e for e in directory.iterdir() if e.name.endswith(".yaml")), key=lambda e: e.name
    )
    if not entries:
        raise RecipeError(f"Found no recipes (*.yaml) in {directory}.")
    recipes: dict[str, Recipe] = {}
    unsupported: dict[str, str] = {}
    files: dict[str, str] = {}
    errors: list[str] = []
    for entry in entries:
        try:
            recipe = _parse(entry)
            if engine_version not in recipe.engine_versions:
                unsupported[recipe.id] = (
                    f"supports engine versions {list(recipe.engine_versions)}, not the pinned "
                    f"engine {engine_version}"
                )
            else:
                recipes[recipe.id] = _with_catalogue_values(recipe, catalogue)
            files[recipe.id] = entry.name
        except RecipeError as err:
            errors.append(f"{entry.name}: {_sentence(str(err))}")
    known = set(recipes) | set(unsupported)
    for recipe_id, recipe in recipes.items():
        for conflict in recipe.conflicts:
            if conflict.recipe not in known:
                errors.append(
                    f"{files[recipe_id]}: conflicts names unknown recipe "
                    f"'{conflict.recipe}'.{_near(conflict.recipe, known)}"
                )
    if errors:
        raise RecipeError("Invalid recipes: " + " | ".join(errors))
    return RecipeLibrary(engine_version, recipes, unsupported)
