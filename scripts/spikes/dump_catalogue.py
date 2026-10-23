"""Dump the pinned Meshroom engine's node catalogue to JSON.

The installed node definitions (`aliceVision/share/meshroom/*/*.py`, plugin node dirs) are
imported and walked. They need `meshroom.core.desc`, which the frozen bundle ships only as
Python 3.11 bytecode, so the pure-Python `meshroom` package from the matching Meshroom source tag
is put on `sys.path` instead (see docs/devtools/spikes/2026-10-spike1-catalogue.md).

Standard library only. Nothing is executed beyond importing node modules.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import traceback
import types
from enum import Enum
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path.home() / "opt" / "meshroom-2025.1.0"
DEFAULT_DESC_SOURCE = Path.home() / "opt" / "meshroom-src-2025.1.0"
DEFAULT_ALICEVISION_VERSION = "3.3.0"


def install_py312_shims() -> None:
    """Stand in for modules the Meshroom source imports but Python 3.12 lacks or we do not need."""
    try:
        import psutil  # noqa: F401
    except ImportError:
        sys.modules["psutil"] = types.ModuleType("psutil")
    try:
        import distutils.util  # noqa: F401
    except ImportError:
        distutils = types.ModuleType("distutils")
        util = types.ModuleType("distutils.util")

        def strtobool(value: str) -> int:
            return 1 if str(value).lower() in ("1", "true", "t", "y", "yes", "on") else 0

        util.strtobool = strtobool  # type: ignore[attr-defined]
        dir_util = types.ModuleType("distutils.dir_util")
        distutils.util = util  # type: ignore[attr-defined]
        distutils.dir_util = dir_util  # type: ignore[attr-defined]
        sys.modules["distutils"] = distutils
        sys.modules["distutils.util"] = util
        sys.modules["distutils.dir_util"] = dir_util


def jsonable(value: Any) -> Any:
    """Convert a descriptor value into stable JSON; dynamic (callable) values become a marker."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, Enum):
        return value.name
    if callable(value):
        return {"__dynamic__": getattr(value, "__qualname__", repr(value))}
    return repr(value)


def flag(value: Any) -> Any:
    """Booleans pass through; callables (evaluated per node instance) become "dynamic"."""
    if isinstance(value, bool):
        return value
    return "dynamic" if callable(value) else jsonable(value)


def describe_attribute(attr: Any, *, output: bool) -> dict[str, Any]:
    kind = type(attr).__name__
    value = attr._value
    entry: dict[str, Any] = {
        "name": attr._name,
        "label": attr._label,
        "kind": kind,
        "description": attr._description,
        "advanced": bool(attr._advanced),
        "group": attr._group,
        "enabled": flag(attr._enabled),
        "visible": flag(attr._visible),
        "exposed": bool(attr._exposed),
        "semantic": attr._semantic,
    }
    if output:
        entry["output"] = True
    if kind not in ("PushButtonParam", "GroupAttribute"):  # a group's is its children's, as a list
        entry["invalidate"] = flag(attr.invalidate)
    if attr._uidIgnoreValue is not None:
        entry["uid_ignore_value"] = jsonable(attr._uidIgnoreValue)

    if kind in ("ListAttribute", "GroupAttribute"):
        if kind == "ListAttribute":
            entry["join_char"] = attr._joinChar
            entry["element"] = describe_attribute(attr._elementDesc, output=False)
        else:
            entry["join_char"] = attr._joinChar
            entry["brackets"] = attr._brackets
            entry["children"] = [describe_attribute(c, output=False) for c in attr._groupDesc]
        return entry

    entry["default"] = jsonable(value)
    entry["default_dynamic"] = value is None or callable(value)
    if kind in ("IntParam", "FloatParam") and attr._range is not None:
        low, high, *rest = attr._range
        step = rest[0] if rest else None
        entry["range"] = {"min": jsonable(low), "max": jsonable(high), "step": jsonable(step)}
    if kind == "ChoiceParam":
        entry["values"] = jsonable(attr._values)
        entry["exclusive"] = bool(attr._exclusive)
        entry["join_char"] = attr._joinChar
    return entry


def describe_size(size: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"type": type(size).__name__}
    for key in ("_size", "_param", "_params"):
        if hasattr(size, key):
            out[key.lstrip("_")] = jsonable(getattr(size, key))
    return out


def describe_node(cls: type, module: types.ModuleType, source_file: Path) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "category": cls.category,
        "documentation": (cls.documentation or "").strip(),
        "version": getattr(module, "__version__", None),
        "base": cls.__mro__[1].__name__,
        "source_file": str(source_file),
        "cpu": jsonable(cls.cpu),
        "gpu": jsonable(cls.gpu),
        "ram": jsonable(cls.ram),
        "size": describe_size(cls.size),
        "parallelization": None,
        "command_line": getattr(cls, "commandLine", None),
        "command_line_range": getattr(cls, "commandLineRange", None) or None,
        "inputs": [describe_attribute(a, output=False) for a in cls.inputs],
        "outputs": [describe_attribute(a, output=True) for a in cls.outputs],
        "internal_inputs": [describe_attribute(a, output=False) for a in cls.internalInputs],
    }
    if cls.parallelization is not None:
        entry["parallelization"] = {
            "block_size": cls.parallelization.blockSize,
            "static_nb_blocks": cls.parallelization.staticNbBlocks,
        }
    return entry


def node_files(root: Path, desc_source: Path) -> list[tuple[str, Path]]:
    """(package label, file) pairs: installed share nodes, plugin nodes, Publish from source."""
    found: list[tuple[str, Path]] = []
    share = root / "aliceVision" / "share" / "meshroom"
    package_dirs = [p for p in sorted(share.iterdir()) if (p / "__init__.py").is_file()]
    package_dirs += sorted(root.glob("plugins/*/meshroom/*/__init__.py"))
    package_dirs = [p.parent if p.name == "__init__.py" else p for p in package_dirs]
    for package in package_dirs:
        for path in sorted(package.glob("*.py")):
            if path.name != "__init__.py":
                found.append((package.name, path))
    # The installed bundle ships Publish only as 3.11 bytecode; take its source from the tag.
    for path in sorted((desc_source / "meshroom" / "nodes" / "general").glob("*.py")):
        if path.name != "__init__.py":
            found.append(("general", path))
    return found


def load_module(package: str, path: Path) -> types.ModuleType:
    name = f"catalogue_nodes.{package}.{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def build_catalogue(root: Path, desc_source: Path, alicevision_version: str) -> dict[str, Any]:
    install_py312_shims()
    sys.path.insert(0, str(desc_source))
    import meshroom
    from meshroom.core import desc

    nodes: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for package, path in node_files(root, desc_source):
        label = f"{package}/{path.name}"
        try:
            module = load_module(package, path)
            classes = [
                c
                for c in vars(module).values()
                if isinstance(c, type)
                and issubclass(c, desc.BaseNode)
                and c.__module__ == module.__name__
            ]
            for cls in classes:
                nodes[cls.__name__] = describe_node(cls, module, path)
                nodes[cls.__name__]["package"] = package
            if not classes:
                failures[label] = "no node class found"
        except Exception as exc:  # noqa: BLE001 - record every import failure and continue
            trace = traceback.format_exc(limit=3)
            failures[label] = f"{type(exc).__name__}: {exc}\n{trace}".strip()

    return {
        "engine": "meshroom",
        "version": meshroom.__version__,
        "alicevision_version": alicevision_version,
        "source": (
            f"installed node .py files under {root} imported against meshroom.core.desc "
            f"from the Meshroom source tag at {desc_source} (Python {sys.version.split()[0]}); "
            "Publish taken from the same source tag"
        ),
        "node_count": len(nodes),
        "import_failures": failures,
        "nodes": nodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="JSON file to write")
    parser.add_argument("--meshroom-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--desc-source", type=Path, default=DEFAULT_DESC_SOURCE)
    parser.add_argument("--alicevision-version", default=DEFAULT_ALICEVISION_VERSION)
    args = parser.parse_args()

    catalogue = build_catalogue(
        args.meshroom_root.expanduser(),
        args.desc_source.expanduser(),
        args.alicevision_version,
    )
    # Paths differ between hosts; keep the committed JSON diffable.
    root = str(args.meshroom_root.expanduser())
    for node in catalogue["nodes"].values():
        node["source_file"] = node["source_file"].replace(root, "<meshroom-root>")
        node["source_file"] = node["source_file"].replace(
            str(args.desc_source.expanduser()), "<meshroom-src>"
        )
    catalogue["source"] = (
        "installed node .py files (<meshroom-root>) imported against meshroom.core.desc from "
        "the Meshroom v2025.1.0 source tag (<meshroom-src>); Publish taken from the same tag"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jsonable(catalogue), indent=2, sort_keys=True) + "\n")
    print(
        f"{catalogue['node_count']} nodes, {len(catalogue['import_failures'])} import failures "
        f"-> {args.out}"
    )


if __name__ == "__main__":
    main()
