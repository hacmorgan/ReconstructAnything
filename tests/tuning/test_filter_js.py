"""The browser's keep rule (static/filter.js) against the Python rules, run under Node."""

import itertools
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from reconstruct_anything.tuning.depth_filter import filter_keeps
from reconstruct_anything.tuning.knobs import KNOBS, knob
from reconstruct_anything.tuning.package import KnobInfo, Manifest, PackageArray
from reconstruct_anything.tuning.session import STATIC_DIR

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

FILTER_JS = Path(str(STATIC_DIR.joinpath("filter.js")))
N = 2000

_RUNNER = """
import { readFileSync } from "node:fs";
const [filterUrl, manifestPath, binPath, gridPath] = process.argv.slice(2);
const { viewArrays, keepMask } = await import(filterUrl);
const manifest = JSON.parse(readFileSync(manifestPath, "utf8"));
const bin = readFileSync(binPath);
const buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const arrays = viewArrays(manifest, buffer);
const grid = JSON.parse(readFileSync(gridPath, "utf8"));
const masks = grid.map((values) => Array.from(keepMask(manifest, arrays, values)).join(""));
process.stdout.write(JSON.stringify(masks));
"""


def _write_package(
    tmp_path: Path,
    *,
    engine: str,
    stopping_point: str,
    kind: str,
    stocks: dict[str, float | None],
    arrays: dict[str, np.ndarray],
) -> tuple[Path, Path]:
    entries, parts, offset = [], [], 0
    for name, array in arrays.items():
        data = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<")).tobytes()
        entries.append(
            PackageArray(
                name=name,
                dtype=array.dtype.name,
                offset=offset,
                count=len(array),
                width=array.shape[1] if array.ndim == 2 else 1,
            )
        )
        padding = -len(data) % 8
        parts.extend((data, bytes(padding)))
        offset += len(data) + padding
    items = len(arrays["index"]) if kind == "mesh" else len(arrays["position"])
    manifest = Manifest(
        digest="0123456789abcdef",
        experiment=1,
        engine=engine,
        stopping_point=stopping_point,
        kind=kind,
        items_full=items,
        items_shown=items,
        thinned=False,
        notes=(),
        knobs=tuple(
            KnobInfo(
                knob=k, stock=s, minimum=knob(k).minimum, maximum=knob(k).maximum, histogram=()
            )
            for k, s in stocks.items()
        ),
        arrays=tuple(entries),
    )
    manifest_file = tmp_path / "package.json"
    manifest_file.write_text(manifest.model_dump_json())
    bin_file = tmp_path / "package.bin"
    bin_file.write_bytes(b"".join(parts))
    return manifest_file, bin_file


def _node(tmp_path: Path, script: str, *args: str) -> object:
    runner = tmp_path / "runner.mjs"
    runner.write_text(script)
    # Node before 22 reads a bare .js file as CommonJS and rejects filter.js's `export`.
    module = tmp_path / "filter.mjs"
    module.write_bytes(FILTER_JS.read_bytes())
    done = subprocess.run(
        ["node", str(runner), module.as_uri(), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def _js_masks(
    tmp_path: Path, manifest_file: Path, bin_file: Path, grid: list[dict]
) -> list[np.ndarray]:
    grid_file = tmp_path / "grid.json"
    grid_file.write_text(json.dumps(grid))
    masks = _node(tmp_path, _RUNNER, str(manifest_file), str(bin_file), str(grid_file))
    return [np.frombuffer(m.encode(), dtype=np.uint8) == ord("1") for m in masks]


def _positions(n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.normal(size=(n, 3)).astype(np.float32)


def _scores(rng: np.random.Generator, low: float, high: float, n: int = N) -> np.ndarray:
    values = rng.uniform(low, high, n).astype(np.float32)
    # Values a threshold can tie with, and one not exact in float32.
    values[:4] = np.float32([1.0, -1.0, 0.0, 0.1])
    return values


def _python_keeps(
    arrays: dict[str, np.ndarray], stocks: dict[str, float | None], values: dict
) -> np.ndarray:
    """The Python rules, written out as the packages and commits apply them."""
    chosen = {k: values.get(k, s) for k, s in stocks.items()}
    items = len(arrays["index"]) if "index" in arrays else len(arrays["position"])
    keep = np.ones(items, dtype=bool)
    if "min-consistent-cams" in chosen:
        keep &= filter_keeps(
            arrays["sim"],
            arrays["nmod"],
            int(chosen["min-consistent-cams"] or 0),
            int(chosen["min-consistent-cams-low-sim"] or 0),
        )
    for k, value in chosen.items():
        if value is None or k.startswith("min-consistent-cams"):
            continue
        score = arrays[knob(k).score].astype(np.float64)
        rule = knob(k).keep
        if rule == "at-most":
            keep &= score <= value
        elif rule == "at-least":
            keep &= score >= value
        elif value > 0:
            keep &= score < value
    return keep


def _check(tmp_path, *, engine, stopping_point, kind, stocks, arrays, grid):
    manifest_file, bin_file = _write_package(
        tmp_path,
        engine=engine,
        stopping_point=stopping_point,
        kind=kind,
        stocks=stocks,
        arrays=arrays,
    )
    masks = _js_masks(tmp_path, manifest_file, bin_file, grid)
    assert len(masks) == len(grid)
    for values, mask in zip(grid, masks, strict=True):
        expected = _python_keeps(arrays, stocks, values)
        assert mask.shape == expected.shape, values
        assert np.array_equal(mask, expected), (values, int((mask != expected).sum()))
    # The grid must exercise the rules, not keep everything.
    assert any(not m.all() for m in masks) and any(m.any() for m in masks)


def _grid(**axes: list) -> list[dict]:
    """Every combination; a value of None leaves the knob out (its stock applies)."""
    names = list(axes)
    return [
        {n: v for n, v in zip(names, combo, strict=True) if v is not None}
        for combo in itertools.product(*axes.values())
    ]


def test_meshroom_cloud_matches_python(tmp_path):
    rng = np.random.default_rng(1)
    sim = _scores(rng, -1.5, 3.5)
    arrays = {
        "position": _positions(N, rng),
        "color": rng.integers(0, 256, (N, 3), dtype=np.uint8),
        "nmod": rng.integers(0, 7, N, dtype=np.uint8),
        "sim": sim,
    }
    stocks = {"min-consistent-cams": 3.0, "min-consistent-cams-low-sim": 4.0, "max-sim": None}
    grid = _grid(
        **{
            "min-consistent-cams": [None, 0, 1, 2, 5, 10],
            "min-consistent-cams-low-sim": [None, 0, 2, 4, 10],
            "max-sim": [None, 0.1, 1.0, float(sim[7]), -1.0],
        }
    )
    _check(
        tmp_path,
        engine="meshroom",
        stopping_point="dense-cloud",
        kind="points",
        stocks=stocks,
        arrays=arrays,
        grid=grid,
    )


def test_openmvs_cloud_matches_python(tmp_path):
    rng = np.random.default_rng(2)
    arrays = {
        "position": _positions(N, rng),
        "color": rng.integers(0, 256, (N, 3), dtype=np.uint8),
        "views": rng.integers(0, 12, N, dtype=np.uint8),
    }
    _check(
        tmp_path,
        engine="openmvs",
        stopping_point="dense-cloud",
        kind="points",
        stocks={"min-views": 2.0},
        arrays=arrays,
        grid=_grid(**{"min-views": [None, *range(1, 11)]}),
    )


def _mesh_arrays(rng: np.random.Generator) -> dict[str, np.ndarray]:
    vertices = 300
    return {
        "position": _positions(vertices, rng),
        "color": np.full((vertices, 3), 180, dtype=np.uint8),
        "index": rng.integers(0, vertices, (N, 3), dtype=np.uint32),
    }


def test_meshroom_mesh_matches_python(tmp_path):
    rng = np.random.default_rng(3)
    edge = _scores(rng, 0.0, 6.0)
    distance = _scores(rng, 0.0, 0.05)
    arrays = {**_mesh_arrays(rng), "edge_ratio": edge, "cloud_distance": distance}
    grid = _grid(
        **{
            "large-triangles": [None, 0, 0.1, 1.0, 2.5, float(edge[9]), 100],
            "cloud-distance": [None, 0.0, 0.01, float(distance[11]), 1.0],
        }
    )
    _check(
        tmp_path,
        engine="meshroom",
        stopping_point="mesh",
        kind="mesh",
        stocks={"large-triangles": 2.0, "cloud-distance": None},
        arrays=arrays,
        grid=grid,
    )


def test_openmvs_mesh_matches_python(tmp_path):
    rng = np.random.default_rng(4)
    distance = _scores(rng, 0.0, 0.05)
    arrays = {**_mesh_arrays(rng), "cloud_distance": distance}
    _check(
        tmp_path,
        engine="openmvs",
        stopping_point="mesh",
        kind="mesh",
        stocks={"cloud-distance": None},
        arrays=arrays,
        grid=_grid(**{"cloud-distance": [None, 0.0, 0.01, 0.1, float(distance[5])]}),
    )


def test_knob_table_matches_python(tmp_path):
    script = (
        "const { KNOBS } = await import(process.argv[2]);\n"
        "process.stdout.write(JSON.stringify(KNOBS));\n"
    )
    table = _node(tmp_path, script)
    fields = ("label", "kind", "keep", "score", "target", "translation", "integer", "step")
    assert table == {k.id: {f: getattr(k, f) for f in fields} for k in KNOBS}
