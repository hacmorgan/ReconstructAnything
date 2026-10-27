"""The Engine Catalogue: the pinned engine's node types and parameters, read from its dump.

No pipeline configuration may reference a parameter the catalogue does not know, so every
override goes through `Catalogue.validate`. Error and search text is written for an LLM agent:
paths appear exactly as they must be typed.
"""

from __future__ import annotations

import difflib
import json
import math
import numbers
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_VERSION = "2025.1.0"
_GROUP = "GroupAttribute"
_LIST = "ListAttribute"
_STRING_KINDS = {"StringParam", "File", "ColorParam"}


class CatalogueError(ValueError):
    """A node, parameter or value the catalogue does not accept."""


@dataclass(frozen=True)
class NodeInfo:
    type: str
    category: str
    documentation: str
    version: str
    cpu: str
    gpu: str
    ram: str


@dataclass(frozen=True)
class ParamInfo:
    path: str
    kind: str
    label: str
    description: str
    default: Any
    min: float | None
    max: float | None
    choices: tuple[Any, ...] | None
    exclusive: bool
    advanced: bool
    # None only for groups and lists, which carry no invalidate flag of their own.
    invalidates: bool | None
    enabled_dynamic: bool
    is_output: bool
    is_internal: bool

    @property
    def leaf(self) -> str:
        return self.path.rsplit(".", 1)[-1]

    @property
    def node(self) -> str:
        return self.path.split(".", 1)[0]


@dataclass(frozen=True)
class SearchResult:
    kind: str  # "node" or "parameter"
    path: str
    param_kind: str | None
    default: Any
    min: float | None
    max: float | None
    choices: tuple[Any, ...] | None
    description: str
    advanced: bool
    enabled_dynamic: bool


def _first_line(text: str) -> str:
    return text.strip().split("\n", 1)[0].strip()


def _words(text: str) -> list[str]:
    """Lower-case words, splitting camelCase and punctuation."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return re.findall(r"[a-z0-9]+", spaced.lower())


def _fmt(value: Any) -> str:
    return json.dumps(value, default=repr)


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool | np.bool_)


class Catalogue:
    def __init__(self, data: dict[str, Any]) -> None:
        self.engine: str = data["engine"]
        self.version: str = data["version"]
        self.alicevision_version: str = data["alicevision_version"]
        self._nodes: dict[str, NodeInfo] = {}
        self._params: dict[str, dict[str, ParamInfo]] = {}
        self._lists: dict[str, set[str]] = {}
        for name, raw in sorted(data["nodes"].items()):
            self._nodes[name] = NodeInfo(
                type=name,
                category=raw["category"],
                documentation=raw["documentation"],
                version=raw["version"],
                cpu=raw["cpu"],
                gpu=raw["gpu"],
                ram=raw["ram"],
            )
            params: dict[str, ParamInfo] = {}
            for section, output, internal in (
                ("inputs", False, False),
                ("internal_inputs", False, True),
                ("outputs", True, False),
            ):
                for raw_param in raw[section]:
                    self._index(params, name, raw_param, output, internal)
            self._params[name] = params
            self._lists[name] = {p.path for p in params.values() if p.kind == _LIST}

    @classmethod
    def from_file(cls, path: str | Path) -> Catalogue:
        return cls(json.loads(Path(path).read_text()))

    def _index(
        self,
        out: dict[str, ParamInfo],
        prefix: str,
        raw: dict[str, Any],
        output: bool,
        internal: bool,
    ) -> None:
        path = f"{prefix}.{raw['name']}"
        rng = raw.get("range") or {}
        values = raw.get("values")
        invalidate = raw.get("invalidate")
        if raw["kind"] in (_GROUP, _LIST):
            invalidate = invalidate if isinstance(invalidate, bool) else None
        elif not isinstance(invalidate, bool):
            raise CatalogueError(f"'{path}' has invalidate={invalidate!r}; expected true or false.")
        out[path] = ParamInfo(
            path=path,
            kind=raw["kind"],
            label=raw["label"],
            description=raw["description"],
            default=raw.get("default"),
            min=rng.get("min"),
            max=rng.get("max"),
            choices=tuple(values) if values is not None else None,
            exclusive=raw.get("exclusive", True),
            advanced=raw["advanced"],
            invalidates=invalidate,
            enabled_dynamic=raw["enabled"] == "dynamic",
            is_output=output or bool(raw.get("output")),
            is_internal=internal,
        )
        for child in raw.get("children", []):
            self._index(out, path, child, output, internal)

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    def node_types(self) -> list[str]:
        return list(self._nodes)

    def parameters(self, node: str | None = None) -> Iterator[ParamInfo]:
        """Every known parameter (groups and lists included), in catalogue order."""
        for name in [node] if node is not None else self._nodes:
            yield from self._params[self._require_node(name)].values()

    def node(self, node_type: str) -> NodeInfo:
        return self._nodes[self._require_node(node_type)]

    def parameter(self, path: str) -> ParamInfo:
        if path.endswith("."):
            raise CatalogueError(f"'{path}' has a trailing '.'; did you mean '{path.rstrip('.')}'?")
        node, rest = self._split(path)
        info = self._params[node].get(f"{node}.{rest}")
        if info is None:
            raise self._unknown_parameter(node, rest, path)
        return info

    def _split(self, path: str) -> tuple[str, str]:
        node, _, rest = path.partition(".")
        self._require_node(node, path)
        if not rest:
            raise CatalogueError(
                f"'{path}' names a node; give a parameter path such as "
                f"'{next(iter(self._params[node]))}'."
            )
        return node, rest

    def _require_node(self, node: str, path: str | None = None) -> str:
        if node in self._nodes:
            return node
        near = self._near_nodes(node)
        suggestions = []
        if path is not None and "." in path:
            rest = path.partition(".")[2]
            suggestions = [f"{n}.{rest}" if f"{n}.{rest}" in self._params[n] else n for n in near]
        else:
            suggestions = near
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise CatalogueError(f"Unknown node '{node}'.{hint}")

    def _near_nodes(self, name: str) -> list[str]:
        lowered = {n.lower(): n for n in self._nodes}
        low = name.lower()
        found = [lowered[m] for m in difflib.get_close_matches(low, list(lowered), 3, 0.6)]
        found += [
            n
            for k, n in lowered.items()
            if len(k) >= 4 and (k in low or low in k) and n not in found
        ]
        return found[:3]

    def _unknown_parameter(self, node: str, rest: str, path: str) -> CatalogueError:
        parts = rest.split(".")
        # A path that descends through a list attribute addresses one element.
        for i in range(1, len(parts)):
            prefix = f"{node}.{'.'.join(parts[:i])}"
            if prefix in self._lists[node]:
                return CatalogueError(
                    f"'{path}' is inside the list '{prefix}'; list elements cannot be set "
                    "individually."
                )
        suggestions = self._near_params(node, rest)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        return CatalogueError(f"Unknown parameter '{path}'.{hint}")

    def _near_params(self, node: str, rest: str) -> list[str]:
        leaf = rest.rsplit(".", 1)[-1].lower()
        params = self._params[node]
        by_leaf: dict[str, list[str]] = {}
        for p in params.values():
            if p.kind != _GROUP:
                by_leaf.setdefault(p.leaf.lower(), []).append(p.path)
        rest_low = rest.lower()
        found: list[str] = sorted(by_leaf.get(leaf, []))
        if len(leaf) >= 3:
            partial = sorted(
                path
                for key, paths in by_leaf.items()
                if key != leaf and leaf in key
                for path in paths
            )
            found += [p for p in partial if p not in found]
        for key in difflib.get_close_matches(leaf, list(by_leaf), 5, 0.7):
            found += [p for p in sorted(by_leaf[key]) if p not in found]
        if not found:
            low_paths = {p.path.lower(): p.path for p in params.values() if p.kind != _GROUP}
            close = difflib.get_close_matches(f"{node}.{rest_low}", list(low_paths), 3, 0.85)
            found = [low_paths[k] for k in close]
        if not found:
            tokens = _words(rest.rsplit(".", 1)[-1])
            scored = []
            for p in params.values():
                if p.kind == _GROUP:
                    continue
                score, _ = _score("", tokens, p.leaf, f"{p.path} {p.label}", p.description)
                if score >= 6:
                    scored.append((-score, p.path))
            found = [path for _, path in sorted(scored)]
        return found[:5]

    def validate(self, path: str, value: Any, *, allow_out_of_range: bool = False) -> Any:
        """The value normalised to the parameter's type, or CatalogueError saying why not.

        Ranges are the engine's UI ranges: a number outside one is rejected unless it equals the
        parameter's default or `allow_out_of_range` is set.
        """
        info = self.parameter(path)
        if info.is_output:
            raise CatalogueError(f"'{path}' is an output and cannot be set.")
        if info.kind == _GROUP:
            children = [
                p.path for p in self._params[info.node].values() if p.path.startswith(path + ".")
            ]
            raise CatalogueError(
                f"'{path}' is a group and cannot be set; set a child such as "
                f"{', '.join(f"'{c}'" for c in children[:4])}."
            )
        if info.kind == _LIST:
            raise CatalogueError(f"'{path}' is a list and cannot be set in this version.")
        match info.kind:
            case "BoolParam":
                if not _is_bool(value):
                    raise CatalogueError(f"'{path}' expects a boolean, got {_fmt(value)}.")
                return bool(value)
            case "IntParam":
                number: Any = self._int(path, value)
            case "FloatParam":
                number = self._float(path, value)
            case "ChoiceParam":
                return self._choice(info, value)
            case kind if kind in _STRING_KINDS:
                if not isinstance(value, str):
                    raise CatalogueError(f"'{path}' expects a string, got {_fmt(value)}.")
                return value
            case _:
                raise CatalogueError(f"'{path}' has unsupported kind {info.kind}.")
        if not allow_out_of_range:
            self._check_range(info, number)
        return number

    @staticmethod
    def _int(path: str, value: Any) -> int:
        if _is_bool(value) or not isinstance(value, numbers.Real):
            raise CatalogueError(f"'{path}' expects an integer, got {_fmt(value)}.")
        if isinstance(value, numbers.Integral):
            return int(value)
        if not (math.isfinite(value) and float(value).is_integer()):
            raise CatalogueError(f"'{path}' expects an integer, got {_fmt(value)}.")
        return int(value)

    @staticmethod
    def _float(path: str, value: Any) -> float:
        if _is_bool(value) or not isinstance(value, numbers.Real):
            raise CatalogueError(f"'{path}' expects a number, got {_fmt(value)}.")
        if not math.isfinite(value):
            raise CatalogueError(f"'{path}' expects a finite number, got {_fmt(value)}.")
        return float(value)

    @staticmethod
    def _check_range(info: ParamInfo, number: float) -> None:
        low, high = info.min, info.max
        outside = (low is not None and number < low) or (high is not None and number > high)
        if outside and number != info.default:
            raise CatalogueError(
                f"'{info.path}' value {number} is outside the engine's UI range {low}..{high} "
                f"(default {_fmt(info.default)}); pass allow_out_of_range=True to use it anyway."
            )

    @staticmethod
    def _match_choice(choices: tuple[Any, ...], value: Any) -> tuple[bool, Any]:
        """The catalogue's own choice equal to `value` (so 4.0 becomes 4), if there is one."""
        for c in choices:
            if _is_bool(value) == _is_bool(c) and value == c:
                return True, c
        return False, None

    def _choice(self, info: ParamInfo, value: Any) -> Any:
        choices = info.choices or ()
        if info.exclusive:
            found, choice = self._match_choice(choices, value)
            if not found:
                raise CatalogueError(
                    f"'{info.path}' value {_fmt(value)} is not valid; one of {_fmt(choices)}."
                )
            return choice
        if not isinstance(value, list | tuple):
            raise CatalogueError(
                f"'{info.path}' takes a list of choices from {_fmt(choices)}, got {_fmt(value)}."
            )
        matched: list[Any] = []
        bad: list[Any] = []
        for item in value:
            found, choice = self._match_choice(choices, item)
            if not found:
                bad.append(item)
            elif choice not in matched:
                matched.append(choice)
        if bad:
            raise CatalogueError(
                f"'{info.path}' value {_fmt(bad)} is not valid; choose from {_fmt(choices)}."
            )
        if not matched:
            raise CatalogueError(f"'{info.path}' needs at least one choice from {_fmt(choices)}.")
        return matched

    def search(
        self,
        query: str,
        node: str | None = None,
        include_advanced: bool = True,
        limit: int = 20,
        include_internal: bool = False,
    ) -> list[SearchResult]:
        """Nodes and settable parameters matching `query`: exact names first, then by keyword.

        Internal inputs (comment, label, colour, invalidation) and lists are left out unless
        `include_internal` is set.
        """
        if node is not None:
            self._require_node(node)
        tokens = _words(query)
        if not tokens:
            return []
        scored = self._score_all(
            query.strip().lower(), tokens, node, include_advanced, include_internal
        )
        needed = [r for r in scored if r[0] and r[1] == len(tokens)]
        ranked = needed or [r for r in scored if r[0]]
        ranked.sort(key=lambda r: (-r[1], -r[0], r[2].path))
        return [r[2] for r in ranked[:limit]]

    def _score_all(
        self,
        query: str,
        tokens: list[str],
        node: str | None,
        include_advanced: bool,
        include_internal: bool,
    ) -> list[tuple[int, int, SearchResult]]:
        out: list[tuple[int, int, SearchResult]] = []
        if node is None:
            for info in self._nodes.values():
                score, matched = _score(query, tokens, info.type, info.type, info.documentation)
                out.append(
                    (
                        score,
                        matched,
                        SearchResult(
                            "node",
                            info.type,
                            None,
                            None,
                            None,
                            None,
                            None,
                            _first_line(info.documentation),
                            False,
                            False,
                        ),
                    )
                )
        for p in self.parameters(node):
            if p.kind == _GROUP or p.is_output or (p.advanced and not include_advanced):
                continue
            if not include_internal and (p.is_internal or p.kind == _LIST):
                continue
            score, matched = _score(query, tokens, p.leaf, f"{p.path} {p.label}", p.description)
            out.append(
                (
                    score,
                    matched,
                    SearchResult(
                        "parameter",
                        p.path,
                        p.kind,
                        p.default,
                        p.min,
                        p.max,
                        p.choices,
                        _first_line(p.description),
                        p.advanced,
                        p.enabled_dynamic,
                    ),
                )
            )
        return out


def _score(
    query: str, tokens: list[str], name: str, labelled: str, description: str
) -> tuple[int, int]:
    """(score, number of query tokens found) for one candidate."""
    score = 0
    matched = 0
    name_words = _words(name)
    name, labelled, description = name.lower(), labelled.lower(), description.lower()
    if query in (name, labelled.split(" ", 1)[0]):
        score += 1000
    for t in tokens:
        points = 0
        if t in name_words:
            points = 20 + (5 if name_words[0] == t else 0) - len(name_words)
        elif t in name:
            points = 12
        elif t in labelled:
            points = 6
        elif t in description:
            points = 2
        score += points
        matched += bool(points)
    return score, matched


@cache
def load_catalogue(version: str = DEFAULT_VERSION) -> Catalogue:
    """The catalogue shipped for engine `version`."""
    resource = resources.files(__package__).joinpath("catalogues", f"{version}.json")
    if not resource.is_file():
        shipped = sorted(
            p.name.removesuffix(".json")
            for p in resources.files(__package__).joinpath("catalogues").iterdir()
        )
        raise CatalogueError(f"No catalogue for engine version '{version}'; shipped: {shipped}.")
    return Catalogue(json.loads(resource.read_text()))
