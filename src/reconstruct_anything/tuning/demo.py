"""A tuning session on a synthetic package, to try the viewer page by hand.

    uv run python -m reconstruct_anything.tuning.demo [--mesh]

It builds a throwaway job and package in a temporary directory, prints the session's URL and
serves it until Ctrl-C. The points are a sphere with floaters and a floor; the mesh is a
sphere with bridging junk triangles. Not used by the server.
"""

import argparse
import signal
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh

from ..job import Job
from .depth_filter import filter_keeps
from .knobs import knob
from .package import KnobInfo, Manifest, PackageArray
from .scores import cloud_distance, edge_ratio
from .session import TuningSession

_STEPS = 200


def _sphere_points(rng: np.random.Generator, n: int) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _points(rng: np.random.Generator) -> tuple[dict[str, np.ndarray], tuple[KnobInfo, ...]]:
    surface, floaters, floor = 150_000, 30_000, 20_000
    position = np.concatenate(
        [
            _sphere_points(rng, surface) + rng.normal(0, 0.005, (surface, 3)),
            rng.uniform(-2, 2, (floaters, 3)),
            np.column_stack(
                [rng.uniform(-2, 2, floor), np.full(floor, 1.3), rng.uniform(-2, 2, floor)]
            ),
        ]
    ).astype(np.float32)
    color = np.concatenate(
        [
            np.repeat(rng.integers(170, 220, (surface, 1)), 3, axis=1),
            rng.integers(0, 256, (floaters, 3)),
            np.tile([120, 90, 60], (floor, 1)),
        ]
    ).astype(np.uint8)
    nmod = np.concatenate(
        [rng.integers(2, 9, surface), rng.integers(0, 3, floaters), rng.integers(1, 6, floor)]
    ).astype(np.uint8)
    sim = np.concatenate(
        [
            rng.uniform(-1, 1.2, surface),
            rng.uniform(0.3, 3, floaters),
            rng.uniform(-0.5, 1.5, floor),
        ]
    ).astype(np.float32)
    cams, low = 3, 4
    full = len(sim)
    ordered = np.sort(sim.astype(np.float64))
    thresholds = np.unique(np.linspace(ordered[0], ordered[-1], _STEPS))
    removed = full - np.searchsorted(ordered, thresholds, side="right")
    knobs = (
        KnobInfo(
            knob="min-consistent-cams",
            stock=cams,
            minimum=0,
            maximum=10,
            histogram=tuple(
                (t, full - int(filter_keeps(sim, nmod, t, low).sum())) for t in range(11)
            ),
        ),
        KnobInfo(
            knob="min-consistent-cams-low-sim",
            stock=low,
            minimum=0,
            maximum=10,
            histogram=tuple(
                (t, full - int(filter_keeps(sim, nmod, cams, t).sum())) for t in range(11)
            ),
        ),
        KnobInfo(
            knob="max-sim",
            stock=None,
            minimum=float(ordered[0]),
            maximum=float(ordered[-1]),
            histogram=tuple(zip(thresholds.tolist(), removed.tolist(), strict=True)),
        ),
    )
    arrays = {"position": position, "color": color, "nmod": nmod, "sim": sim}
    return arrays, knobs


def _mesh(rng: np.random.Generator) -> tuple[dict[str, np.ndarray], tuple[KnobInfo, ...]]:
    sphere = trimesh.creation.icosphere(subdivisions=5)
    vertices = np.asarray(sphere.vertices)
    # An open bowl, so the junk bridging its rim shows from the front.
    bowl = sphere.faces[vertices[sphere.faces].mean(axis=1)[:, 2] > -0.3]
    junk = rng.integers(0, len(vertices), (60, 3))
    faces = np.concatenate([bowl, junk])
    cloud = _sphere_points(rng, 100_000)
    scores = {
        "edge_ratio": edge_ratio(vertices, faces).astype(np.float32),
        "cloud_distance": cloud_distance(vertices, faces, cloud).astype(np.float32),
    }
    knobs = []
    for knob_id, stock in (("large-triangles", 60.0), ("cloud-distance", None)):
        ordered = np.sort(scores[knob(knob_id).score].astype(np.float64))
        top = float(np.percentile(ordered, 99.9))
        thresholds = np.linspace(0.0, top, _STEPS)
        if knob_id == "large-triangles":
            removed = len(ordered) - np.searchsorted(ordered, thresholds, side="left")
            removed[thresholds <= 0] = 0
            low, high = knob(knob_id).minimum, knob(knob_id).maximum
        else:
            removed = len(ordered) - np.searchsorted(ordered, thresholds, side="right")
            low, high = 0.0, top
        knobs.append(
            KnobInfo(
                knob=knob_id,
                stock=stock,
                minimum=low,
                maximum=high,
                histogram=tuple(zip(thresholds.tolist(), removed.tolist(), strict=True)),
            )
        )
    arrays = {
        "position": vertices.astype(np.float32),
        "color": np.full((len(vertices), 3), 128, dtype=np.uint8),
        "index": faces.astype(np.uint32),
        **scores,
    }
    return arrays, tuple(knobs)


def write_demo_package(directory: Path, *, mesh: bool) -> Path:
    """The manifest path of a synthetic Meshroom package in `directory`."""
    rng = np.random.default_rng(0)
    arrays, knobs = _mesh(rng) if mesh else _points(rng)
    entries, parts, offset = [], [], 0
    for name, array in arrays.items():
        data = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<")).tobytes()
        width = array.shape[1] if array.ndim == 2 else 1
        entries.append(
            PackageArray(
                name=name, dtype=array.dtype.name, offset=offset, count=len(array), width=width
            )
        )
        padding = -len(data) % 8
        parts.extend((data, bytes(padding)))
        offset += len(data) + padding
    items = len(arrays["index"] if mesh else arrays["position"])
    stopping_point = "mesh" if mesh else "dense-cloud"
    manifest = Manifest(
        digest="demo000000000000",
        experiment=1,
        engine="meshroom",
        stopping_point=stopping_point,
        kind="mesh" if mesh else "points",
        items_full=items,
        items_shown=items,
        thinned=False,
        notes=("A synthetic package for trying the viewer; its numbers mean nothing.",),
        knobs=knobs,
        arrays=tuple(entries),
    )
    path = directory / f"{stopping_point}-{manifest.digest}.json"
    path.with_suffix(".bin").write_bytes(b"".join(parts))
    path.write_text(manifest.model_dump_json(indent=1))
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mesh", action="store_true", help="a mesh package, not a cloud")
    args = parser.parse_args()
    # A kill stops it as Ctrl-C does, so the temporary directory goes too.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with tempfile.TemporaryDirectory(prefix="tuning-demo-") as scratch:
        root = Path(scratch)
        job = Job.create(root / "jobs", prompt="Try the tuning viewer", data_path=root)
        manifest = write_demo_package(root, mesh=args.mesh)
        session = TuningSession.start(job.paths.root, manifest, ssh_host="localhost")
        info = session.info()
        print(f"Open {info.url}", flush=True)
        print(f"From another machine: {info.ssh_command}", flush=True)
        try:
            info = session.wait(timeout=10**9)
            print(f"The session is {info.state}: {info.commit or info.reason}", flush=True)
            print("Serving the ended page until Ctrl-C.", flush=True)
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            session.stop("the demo stopped")


if __name__ == "__main__":
    main()
