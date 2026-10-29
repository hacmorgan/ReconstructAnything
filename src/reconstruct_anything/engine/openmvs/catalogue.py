"""The OpenMVS catalogue: each tool's options, read from the pinned build's `--help` (Task 32).

Shipped as package data (`catalogues/<version>.json`, written by
`scripts/openmvs/dump_catalogue.py` from the Docker image), like the Meshroom catalogue, so no
option is ever taken from documentation or memory. Paths are `<Tool>.<option>`, e.g.
`DensifyPointCloud.resolution-level`; values are checked against the option's type, which is
read from its `--help` default (an option without a default takes a string).

Options the driver sets itself (input and output files, the working folder, the export type,
logging) are listed but not settable; options that would reach outside the node's folder or
leave the SfM frame are refused with a reason (`FORBIDDEN_OPTIONS`), and no string option may
hold an absolute path or `..`; `max-threads` and `cuda-device` only choose resources, so
they are settable but left out of node fingerprints (`RESOURCE_OPTIONS`).
"""

from __future__ import annotations

import difflib
import json
import math
import re
from functools import cache
from importlib import resources
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from ..catalogue import CatalogueError

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

DEFAULT_VERSION = "2.4.0-cpu"
OptionKind = Literal["int", "float", "string", "flag"]

# Set by the driver for every run: never by recipes or overrides.
FIXED_OPTIONS = frozenset(
    {
        "help",
        "working-folder",
        "config-file",
        "archive-type",
        "process-priority",
        "verbosity",
        "input-file",
        "output-file",
        "export-type",
        "image-folder",
        "mesh-file",
        "pointcloud-file",
        "log-file",
        "dense-config-file",
        "input-type",
    }
)
RESOURCE_OPTIONS = frozenset({"max-threads", "cuda-device"})
# Options that would read or write outside the node's folder (the container has the whole job
# cache mounted read-write) or move outputs out of the SfM frame, with why they are refused.
FORBIDDEN_OPTIONS = {
    "mask-path": "it reads masks from an arbitrary folder; give a mask set, which feeds "
    "PrepareDenseScene",
    "view-neighbors-file": "it reads a file outside the node's folder",
    "output-view-neighbors-file": "it writes a file outside the node's folder",
    "normalize-coordinates": "it moves the outputs out of the SfM frame, which every reader "
    "relies on",
    "fusion-mode": "its non-default modes export depth or disparity maps and fuse no cloud for "
    "the next steps",
}


class OpenMVSOption(BaseModel):
    model_config = _MODEL_CONFIG

    tool: str
    name: str
    kind: OptionKind
    default: Any = None
    description: str = ""
    # The `--help` section it is listed under ("Generic options", "Densify options", ...).
    group: str = ""

    @property
    def path(self) -> str:
        return f"{self.tool}.{self.name}"

    @property
    def settable(self) -> bool:
        return self.name not in FIXED_OPTIONS and self.name not in FORBIDDEN_OPTIONS

    @property
    def resource(self) -> bool:
        return self.name in RESOURCE_OPTIONS


class OpenMVSBuild(BaseModel):
    """Which build the catalogue was read from; part of every OpenMVS node fingerprint."""

    model_config = _MODEL_CONFIG

    tag: str
    commit: str
    cuda: bool
    # As the Dockerfile's label states it, also for a CPU build (where it means nothing).
    cuda_architectures: str = ""
    image: str
    # The image's content id when the catalogue was dumped (`docker image inspect .Id`).
    image_id: str

    @property
    def label(self) -> str:
        """The `org.reconstruct-anything.openmvs` label the Dockerfile writes."""
        cuda = "ON" if self.cuda else "OFF"
        return f"{self.tag} {self.commit} cuda={cuda} arch={self.cuda_architectures}"


class OpenMVSCatalogue(BaseModel):
    model_config = _MODEL_CONFIG

    version: str
    build: OpenMVSBuild
    tools: tuple[str, ...]
    options: tuple[OpenMVSOption, ...]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        paths = [o.path for o in self.options]
        if len(set(paths)) != len(paths):
            raise ValueError("the catalogue lists an option more than once")
        unknown = {o.tool for o in self.options} - set(self.tools)
        if unknown:
            raise ValueError(f"options for unlisted tools: {sorted(unknown)}")
        return self

    def tool_options(self, tool: str) -> tuple[OpenMVSOption, ...]:
        return tuple(o for o in self.options if o.tool == tool)

    def option(self, path: str) -> OpenMVSOption:
        tool, _, name = path.partition(".")
        if tool not in self.tools:
            near = difflib.get_close_matches(tool, self.tools, n=3)
            hint = f"; did you mean {', '.join(near)}?" if near else ""
            raise CatalogueError(
                f"'{path}': {tool!r} is not an OpenMVS tool of build {self.version} (tools: "
                f"{', '.join(self.tools)}){hint}"
            )
        for option in self.tool_options(tool):
            if option.name == name:
                return option
        names = [o.name for o in self.tool_options(tool)]
        near = difflib.get_close_matches(name, names, n=3, cutoff=0.5)
        hint = f"; did you mean {', '.join(f'{tool}.{n}' for n in near)}?" if near else ""
        raise CatalogueError(f"'{path}': {tool} has no option {name!r}{hint}")

    def validate(self, path: str, value: Any) -> Any:
        """The value normalised to the option's type, or CatalogueError."""
        option = self.option(path)
        if option.name in FORBIDDEN_OPTIONS:
            raise CatalogueError(f"'{path}' cannot be set: {FORBIDDEN_OPTIONS[option.name]}")
        if not option.settable:
            raise CatalogueError(f"'{path}' is set by the OpenMVS driver and cannot be changed")
        if option.kind == "flag":
            if not isinstance(value, bool):
                raise CatalogueError(f"'{path}' is a switch: give true or false, not {value!r}")
            return value
        if option.kind == "int":
            if isinstance(value, bool) or not isinstance(value, int):
                if isinstance(value, float) and value.is_integer():
                    return int(value)
                raise CatalogueError(f"'{path}' takes an integer, not {value!r}")
            return value
        if option.kind == "float":
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise CatalogueError(f"'{path}' takes a number, not {value!r}")
            if not math.isfinite(value):
                raise CatalogueError(f"'{path}' must be finite, not {value!r}")
            return float(value)
        if not isinstance(value, str) or any(c in value for c in "\n\0"):
            raise CatalogueError(f"'{path}' takes a single-line string, not {value!r}")
        # A backstop for path-like options not listed above: nothing outside the node's folder.
        if value.startswith("/") or ".." in value.replace("\\", "/").split("/"):
            raise CatalogueError(
                f"'{path}' = {value!r} names a path outside the node's folder; absolute paths "
                "and '..' are refused"
            )
        return value

    def search(self, keyword: str) -> tuple[OpenMVSOption, ...]:
        word = keyword.lower()
        return tuple(
            o
            for o in self.options
            if o.settable and (word in o.path.lower() or word in o.description.lower())
        )


@cache
def load_openmvs_catalogue(version: str = DEFAULT_VERSION) -> OpenMVSCatalogue:
    try:
        text = (
            resources.files(__package__)
            .joinpath("catalogues", f"{version}.json")
            .read_text(encoding="utf-8")
        )
    except FileNotFoundError:
        raise CatalogueError(f"no OpenMVS catalogue for build {version!r}") from None
    return OpenMVSCatalogue.model_validate(json.loads(text))


# --- reading `--help` -----------------------------------------------------------------------

_SECTION = re.compile(r"^(\S.*):\s*$")
# OpenMVS logs to the same stream as the help text, sometimes mid-line.
_LOG = re.compile(r"\d\d:\d\d:\d\d \[\w+\s*\].*$")
# "  -w [ --working-folder ] arg (=x)   description" or "  --resolution-level arg (=1)  ..."
_OPTION = re.compile(
    r"^  (?:-\w \[ )?--(?P<name>[\w-]+)(?: \])?(?P<arg> arg)?(?: \(=(?P<default>[^)]*)\))?"
    r"(?:\s{2,}(?P<description>.*))?$"
)


# An integral default hides a fraction for options described like these ("decimation factor in
# range [0..1]", "scalar multiplier"), unless they count something.
_FRACTION = re.compile(r"factor|multiplier|ratio|weight|threshold|length|percentage|range", re.I)
_COUNT = re.compile(r"how many|number of|iterations|\bflag", re.I)


def _kind_and_default(arg: bool, default: str | None, description: str) -> tuple[OptionKind, Any]:
    if not arg:
        return "flag", False
    if default is None:
        return "string", None
    try:
        value = int(default)
    except ValueError:
        pass
    else:
        if _FRACTION.search(description) and not _COUNT.search(description):
            return "float", float(value)
        return "int", value
    try:
        return "float", float(default)
    except ValueError:
        return "string", default


def parse_help(tool: str, text: str) -> tuple[OpenMVSOption, ...]:
    """The options a Boost.Program_options `--help` lists, with continuation lines joined."""
    options: list[dict[str, Any]] = []
    group = ""
    for raw in text.splitlines():
        line = _LOG.sub("", raw).rstrip()
        if not line.strip() or _LOG.match(raw):
            continue
        if section := _SECTION.match(line):
            group = section.group(1).strip()
            continue
        if match := _OPTION.match(line):
            options.append(
                {
                    "tool": tool,
                    "name": match["name"],
                    "arg": bool(match["arg"]),
                    "raw_default": match["default"],
                    "description": (match["description"] or "").strip(),
                    "group": group,
                }
            )
        elif options and line.startswith(" " * 10):
            joined = f"{options[-1]['description']} {line.strip()}".strip()
            options[-1]["description"] = joined
    seen: dict[str, OpenMVSOption] = {}
    for option in options:
        arg, raw = option.pop("arg"), option.pop("raw_default")
        kind, default = _kind_and_default(arg, raw, option["description"])
        seen.setdefault(option["name"], OpenMVSOption(**option, kind=kind, default=default))
    return tuple(seen.values())
