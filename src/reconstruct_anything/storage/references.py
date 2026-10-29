"""Which engine cache folders an experiment uses: the reference lists pruning counts over.

A folder is `cache/<NodeType>/<uid>`, named here by its job-relative path. An experiment that
ran lists its folders in the run plan its launch wrote (`experiments/<id>/run.json`, every node
of its graph, reused ones included); a queued one has no plan yet, so only the engine can say
(`ResolveQueued`). None means "cannot be known", and callers must then treat every folder as
possibly in use.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from pydantic import ValidationError

from ..experiments.experiment import Experiment, ExperimentState
from ..experiments.supervisor import PLAN_FILE, RunPlan
from ..job import Job

ResolveQueued = Callable[[Job, Experiment], Iterable[Path]]
"""The cache folders a queued experiment's run will use, as the engine resolves them."""


def run_plan_folders(job: Job, experiment_id: int) -> frozenset[str] | None:
    """The job-relative cache folders an experiment's launch planned to use; None if its run
    plan is missing or unreadable."""
    path = job.paths.experiments_dir / str(experiment_id) / PLAN_FILE
    try:
        plan = RunPlan.model_validate_json(path.read_bytes())
    except (OSError, ValidationError):
        return None
    folders = set()
    for node in plan.nodes:
        # Relative to the plan's own cache dir, so a job moved to another hot root still reads.
        key = _key(job, Path(node.folder), Path(plan.cache_dir))
        if key is None or Path(key).parts[-2] != node.node_type:
            return None
        folders.add(key)
    return frozenset(folders)


def _key(job: Job, folder: Path, cache_dir: Path) -> str | None:
    """`folder`'s key if it is `<cache_dir>/<type>/<uid>`, else None."""
    try:
        parts = folder.relative_to(cache_dir).parts
    except ValueError:
        return None
    if len(parts) != 2 or any(p in (".", "..") for p in parts):
        return None
    cache = job.paths.cache_dir.relative_to(job.paths.root)
    return (cache / Path(*parts)).as_posix()


def _queued_folders(
    job: Job, experiment: Experiment, resolve: ResolveQueued
) -> frozenset[str] | None:
    folders = set()
    for folder in resolve(job, experiment):
        key = _key(job, Path(folder), job.paths.cache_dir)
        if key is None:
            return None
        folders.add(key)
    return frozenset(folders)


def experiment_folders(
    job: Job, experiment: Experiment, resolve_queued: ResolveQueued | None = None
) -> frozenset[str] | None:
    """The cache folders an experiment uses or will use; None when that cannot be known."""
    if experiment.state == ExperimentState.QUEUED:
        return None if resolve_queued is None else _queued_folders(job, experiment, resolve_queued)
    if experiment.ran:
        return run_plan_folders(job, experiment.id)
    return frozenset()


def folder_path(job: Job, key: str) -> Path:
    """The folder a key names, only if it really is `<cache>/<type>/<uid>`."""
    path = job.paths.root / key
    if path.parent.parent != job.paths.cache_dir or ".." in Path(key).parts:
        raise ValueError(f"{key} is not a cache node folder of job {job.id}")
    return path
