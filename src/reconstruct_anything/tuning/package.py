"""Tuning packages: one experiment's geometry at a stopping point, with the scores its knobs
threshold, written once for the browser viewer.

**Format.** Two files under `<run_dir>/evaluation/tuning/`, named `<stopping-point>-<digest>`:
a JSON manifest (`Manifest`) and a `.bin` of little-endian arrays, each starting on an 8-byte
boundary so the browser can view it as a typed array in place. The digest is the first 16 hex
of the sha256 of the identity (scheme, stopping point, engine, source node folders, budgets
and, for a Meshroom package, the experiment's committed max_sim), so a package is reused while
its sources and that setting are. A Meshroom dense-cloud package shows the committed max_sim
as max-sim's stock; a Meshroom mesh package measures cloud distance to the fused cloud with it.

**Thinning.** Above the budget, a uniform random subset of the items is kept, seeded by the
digest, so a rebuild keeps the same items. Each knob's histogram counts every item before
thinning, so its removed counts are the full-resolution ones.

**Sources.** A package is read from the experiment's own node folders (its run plan), which
must all be SUCCESS and complete: a pruned or unfinished folder holds a partial set of maps, and
a package of those must never be built. Building writes only the package files and the tuning
lock file, and holds that lock shared while it reads the cache, so pruning waits. It never
writes a fused cloud: a Meshroom mesh package reads the one `fuse_run` made, or fuses in memory.

**Builders.** `package_clouds` builds the dense-cloud packages and `package_meshes` the mesh
packages; this module dispatches to them.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from .._files import write_atomic
from ..engine.catalogue import load_catalogue
from ..engine.pipeline_config import PipelineConfiguration
from ..engine.stages import NODES, DenseEngine
from ..evaluation.outputs import run_folders
from ..experiments.experiment import Experiment, ExperimentState, get_experiment
from ..experiments.node_status import SUCCESS, node_status
from ..job import Job
from .commit import committed_max_sim
from .knobs import Knob, StoppingPoint, knobs_for, stock_value

SCHEME = 1
PACKAGE_DIR = Path("evaluation") / "tuning"
_ALIGN = 8
_TUNABLE = (ExperimentState.SUCCEEDED, ExperimentState.EVALUATED)
_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")


class PackageError(ValueError):
    """A package cannot be built; the message says why and what to do."""


class PackageArray(BaseModel):
    model_config = _MODEL_CONFIG

    name: str
    dtype: Literal["float32", "uint8", "uint32", "int32"]
    offset: int
    count: int
    width: int


class KnobInfo(BaseModel):
    model_config = _MODEL_CONFIG

    knob: str
    stock: float | None
    minimum: float
    maximum: float
    # (threshold, items the knob alone removes at it), counted over every item before thinning.
    histogram: tuple[tuple[float, int], ...]


class Manifest(BaseModel):
    model_config = _MODEL_CONFIG

    scheme: int = SCHEME
    digest: str
    experiment: int
    engine: DenseEngine
    stopping_point: StoppingPoint
    kind: Literal["points", "mesh"]
    items_full: int
    items_shown: int
    thinned: bool
    notes: tuple[str, ...]
    knobs: tuple[KnobInfo, ...]
    arrays: tuple[PackageArray, ...]


@contextmanager
def tuning_build_lock(job: Job) -> Iterator[None]:
    """Hold the job's tuning lock shared; prune refuses while anyone holds it.

    PackageError if a prune holds it: the folders it is deleting are what a build reads.
    """
    try:
        f = job.paths.tuning_lock_file.open("a")
    except OSError as err:
        raise PackageError(f"cannot open the job's tuning lock file: {err}") from err
    with f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PackageError(
                "a prune of this job is running; build the tuning package once it is done"
            ) from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def read_manifest(path: Path) -> Manifest:
    return Manifest.model_validate_json(path.read_bytes())


def package_paths(manifest_path: Path) -> tuple[Path, Path]:
    """The manifest and its arrays file."""
    return manifest_path, manifest_path.with_suffix(".bin")


def manifest_path(job: Job, manifest: Manifest) -> Path:
    run_dir = _run_dir(get_experiment(job, manifest.experiment))
    return run_dir / PACKAGE_DIR / f"{manifest.stopping_point}-{manifest.digest}.json"


# --- building -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Context:
    experiment: int
    stopping_point: StoppingPoint
    configuration: PipelineConfiguration
    run_dir: Path
    folders: dict[str, Path]
    knobs: tuple[Knob, ...]
    digest: str
    budget: int
    # Each knob's stock value, by knob id.
    stocks: dict[str, float | None]
    # The experiment's committed highest similarity cost (`committed_max_sim`), if any.
    max_sim: float | None

    def missing(self, what: str) -> PackageError:
        return PackageError(
            f"cannot build the {self.stopping_point} package of experiment {self.experiment}: "
            f"{what}. Its cache was pruned or never finished; rerun the experiment from its "
            "record (rerun_from_record) and build again"
        )


@dataclass(frozen=True)
class _Built:
    kind: Literal["points", "mesh"]
    items_full: int
    # Points, or faces of a mesh.
    items_shown: int
    arrays: tuple[tuple[str, np.ndarray], ...]
    knobs: tuple[KnobInfo, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class _Builder:
    # The node folders the package is read from, in the identity and checked SUCCESS.
    nodes: tuple[str, ...]
    budget: Literal["max_points", "max_faces"]
    build: Callable[[_Context], _Built]
    # Whether a committed max_sim changes the package; with one, `max_sim_nodes` are sources too.
    uses_max_sim: bool = False
    max_sim_nodes: tuple[str, ...] = ()


def build_package(
    job: Job,
    experiment: int,
    stopping_point: StoppingPoint,
    *,
    max_points: int = 3_000_000,
    max_faces: int = 2_000_000,
) -> Manifest:
    """The experiment's package at the stopping point, built once (see the module docstring)."""
    try:
        found = get_experiment(job, experiment)
    except KeyError:
        raise PackageError(f"there is no experiment {experiment}") from None
    if found.state not in _TUNABLE:
        raise PackageError(
            f"experiment {experiment} is {found.state}; only an experiment that has succeeded "
            "can be tuned"
        )
    configuration = found.record.configuration
    engine = configuration.dense_engine
    builder = _builder(engine, stopping_point)
    if builder is None:
        raise PackageError(f"there is no {stopping_point} package for a {engine} experiment")
    run_dir = _run_dir(found)
    try:
        folders = run_folders(run_dir)
    except FileNotFoundError as err:
        raise PackageError(f"experiment {experiment}'s outputs cannot be found: {err}") from None
    max_sim = committed_max_sim(job, experiment) if builder.uses_max_sim else None
    nodes = builder.nodes + (builder.max_sim_nodes if max_sim is not None else ())
    absent = [n for n in nodes if n not in folders]
    if absent:
        raise PackageError(
            f"experiment {experiment} ran {configuration.stage}, which stops before the "
            f"{stopping_point} stopping point (its run has no {', '.join(absent)})"
        )
    budgets = {"max_points": max_points, "max_faces": max_faces}
    identity: dict[str, object] = {
        "scheme": SCHEME,
        "stopping_point": stopping_point,
        "engine": engine,
        "folders": {n: str(folders[n]) for n in nodes},
        "budgets": {builder.budget: budgets[builder.budget]},
    }
    # Added only when set, as the fused cloud's identity does.
    if max_sim is not None:
        identity["max_sim"] = max_sim
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    knobs = knobs_for(engine, stopping_point)
    catalogue = load_catalogue(configuration.engine_version)
    stocks = {k.id: stock_value(k, configuration, catalogue) for k in knobs}
    if "max-sim" in stocks:
        stocks["max-sim"] = max_sim
    context = _Context(
        experiment=experiment,
        stopping_point=stopping_point,
        configuration=configuration,
        run_dir=run_dir,
        folders=folders,
        knobs=knobs,
        digest=digest,
        budget=budgets[builder.budget],
        stocks=stocks,
        max_sim=max_sim,
    )
    path = run_dir / PACKAGE_DIR / f"{stopping_point}-{digest}.json"
    # Held before the folders are checked, so a prune cannot start between check and read.
    with tuning_build_lock(job):
        existing = _reusable(path, digest)
        if existing is not None:
            return existing
        problems = [
            f"{n} is {state}"
            for n in nodes
            if (state := node_status(n, NODES[n].type, folders[n]).state) != SUCCESS
        ]
        if problems:
            raise context.missing("; ".join(problems))
        built = builder.build(context)
        return _write(path, context, engine, built)


def _builder(engine: DenseEngine, stopping_point: StoppingPoint) -> _Builder | None:
    # Imported here because the builder modules import this one's format and helpers.
    from .package_clouds import CLOUD_BUILDERS
    from .package_meshes import MESH_BUILDERS

    return {**CLOUD_BUILDERS, **MESH_BUILDERS}.get((engine, stopping_point))


def _run_dir(found: Experiment) -> Path:
    if found.run is None:
        raise PackageError(f"experiment {found.id} never ran, so it has no outputs")
    return Path(found.run.run_dir)


def _arrays_end(manifest: Manifest) -> int:
    """The size the arrays file must have at least."""
    return max(
        (a.offset + a.count * a.width * np.dtype(a.dtype).itemsize for a in manifest.arrays),
        default=0,
    )


def open_package(manifest_path: Path) -> Manifest:
    """The package's manifest, once its arrays file is checked complete; PackageError naming
    the file otherwise."""
    manifest_file, data_file = package_paths(manifest_path)
    try:
        manifest = read_manifest(manifest_file)
    except (OSError, ValueError) as err:
        raise PackageError(f"the package's manifest {manifest_file} cannot be read: {err}") from err
    try:
        size = data_file.stat().st_size
    except OSError as err:
        raise PackageError(f"the package's arrays file {data_file} is missing: {err}") from err
    end = _arrays_end(manifest)
    if size < end:
        raise PackageError(
            f"the package's arrays file {data_file} is truncated: it holds {size:,} bytes of "
            f"the {end:,} bytes its manifest needs; build the package again"
        )
    return manifest


def _reusable(path: Path, digest: str) -> Manifest | None:
    manifest_file, data_file = package_paths(path)
    try:
        manifest = read_manifest(manifest_file)
        size = data_file.stat().st_size
    except (OSError, ValueError, ValidationError):
        return None
    return manifest if manifest.digest == digest and size >= _arrays_end(manifest) else None


def _write(path: Path, context: _Context, engine: DenseEngine, built: _Built) -> Manifest:
    parts: list[bytes] = []
    entries = []
    offset = 0
    for name, array in built.arrays:
        array = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        entries.append(
            PackageArray(
                name=name,
                dtype=array.dtype.name,  # type: ignore[arg-type]
                offset=offset,
                count=len(array),
                width=array.shape[1] if array.ndim == 2 else 1,
            )
        )
        data = array.tobytes()
        padding = -len(data) % _ALIGN
        parts.extend((data, bytes(padding)))
        offset += len(data) + padding
    manifest = Manifest(
        digest=context.digest,
        experiment=context.experiment,
        engine=engine,
        stopping_point=context.stopping_point,
        kind=built.kind,
        items_full=built.items_full,
        items_shown=built.items_shown,
        thinned=built.items_shown < built.items_full,
        notes=built.notes,
        knobs=built.knobs,
        arrays=tuple(entries),
    )
    manifest_file, data_file = package_paths(path)
    # The manifest goes last: a package is only reused once both files are complete.
    try:
        write_atomic(data_file, b"".join(parts))
        write_atomic(manifest_file, manifest.model_dump_json(indent=1).encode())
    except OSError as err:
        raise PackageError(f"cannot write the package {manifest_file}: {err}") from err
    return manifest


def _thin(count: int, budget: int, digest: str) -> np.ndarray | None:
    """Sorted indices of a uniform random subset of `budget` items, or None to keep all."""
    if count <= budget:
        return None
    rng = np.random.default_rng(int(digest, 16))
    return np.sort(rng.choice(count, size=budget, replace=False))


def _thinning_note(shown: int, full: int, noun: str) -> tuple[str, ...]:
    if shown == full:
        return ()
    return (
        f"Shows {shown:,} of {full:,} {noun}, a uniform random sample. Each knob's counts are "
        f"over all {full:,}; the count for all knobs together is a share of those shown.",
    )


def _integer_thresholds(knob: Knob) -> range:
    return range(int(knob.minimum), int(knob.maximum) + 1)


def _info(
    context: _Context,
    knob: Knob,
    histogram: Sequence[tuple[float, int]],
    data_range: tuple[float, float] | None = None,
) -> KnobInfo:
    """The knob as the viewer offers it: its static range, or `data_range` where the data
    sets it."""
    minimum, maximum = (knob.minimum, knob.maximum) if data_range is None else data_range
    return KnobInfo(
        knob=knob.id,
        stock=context.stocks[knob.id],
        minimum=minimum,
        maximum=maximum,
        histogram=tuple((float(t), int(n)) for t, n in histogram),
    )
