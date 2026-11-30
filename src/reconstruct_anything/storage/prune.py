"""Pruning experiments to evidence-only, with reference counting over the engine cache (spec 3.6).

**References.** The engine keeps one folder per node, `cache/<NodeType>/<uid>`, and a child
experiment reuses its parent's folders for every node it does not change, so a folder is shared
by every experiment whose graph has that node with the same uid. Which folders an experiment
uses is read from the run plan its launch wrote (`experiments/<id>/run.json`, every node of its
graph, reused ones included). A queued experiment has no plan yet; its folders can only be
resolved with the engine (`resolve_queued`, e.g. the service's `prepare`), and without that the
prune is refused rather than guessed.

**What goes.** The selected experiments are marked pruned, and a cache folder is deleted only
when every experiment that uses it is pruned or being pruned: a folder used by any other
experiment that ran, or is queued or running, is kept (and listed as kept, with whom for). Folders
no experiment's plan names are never touched. If any experiment that would protect folders has a
plan that cannot be read, nothing is deleted.

**Selection.** By default, runs that failed or were cancelled; once the Job has ended, also
every other run but the best and the pinned ones (superseded). Ending a Job prunes that
selection automatically (`end_job`); any other prune happens only on request, and `plan_prune`
is the dry run: what would go, its size, and what is kept.

**Live runs.** A prune holds the job lock and the job's run lock for its whole length, so no run
starts while it deletes; it is refused while an experiment is running, while a run (or an
orphaned launch) holds the run lock, while a segmenter holds the machine's GPU lock, and while
a tuning package is being built from the cache. It holds the tuning lock exclusively too, so no
package build starts while it deletes. The dry run reports the same refusals without taking any
lock or creating any file.

**Deleting.** The prune is ledgered first, then each folder is renamed into `.trash` and deleted
from there, so the engine never sees a half-deleted folder and a crash leaves only trash (swept
next time) and pruned experiments whose remaining folders the next prune deletes. A cache that
is a symlink or on another filesystem is refused up front: the rename would fail only after
the ledger entry.
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import os
import shutil
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from ..experiments._procs import try_exclusive_lock
from ..experiments.experiment import IN_FLIGHT, Experiment, ExperimentState, list_experiments
from ..experiments.node_status import folder_bytes
from ..job import Actor, Job
from .policy import format_bytes
from .references import ResolveQueued, experiment_folders, folder_path
from .retention import JOB_ENDED, PRUNED, Retention, StopReason, check_best, retention

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
AUTO_PRUNE_REFUSED = "storage.auto-prune-refused"
TUNING_BUILD_REFUSAL = "a tuning package is being built; prune once it is done"
logger = logging.getLogger(__name__)


class PruneRefusedError(RuntimeError):
    """Pruning cannot go ahead now; the message says why and what to do."""


class PruneItem(BaseModel):
    """A cache folder (job-relative) and the experiments that use it."""

    model_config = _MODEL_CONFIG

    folder: str
    bytes: NonNegativeInt
    experiments: tuple[PositiveInt, ...]


class PrunePlan(BaseModel):
    """What a prune would do. `items` go; `kept` are folders the pruned experiments use that
    other experiments still need (`experiments` there names those)."""

    model_config = _MODEL_CONFIG

    job: str
    ended: bool
    best: PositiveInt | None
    pinned: tuple[PositiveInt, ...]
    experiments: tuple[PositiveInt, ...]
    items: tuple[PruneItem, ...] = ()
    kept: tuple[PruneItem, ...] = ()
    notes: tuple[str, ...] = ()
    refused: str | None = None

    @property
    def bytes(self) -> int:
        return sum(i.bytes for i in self.items)

    def describe(self) -> str:
        lines = [f"job {self.job}: {'ended' if self.ended else 'not ended'}"]
        if self.best is not None:
            lines.append(f"best: experiment {self.best}")
        if self.pinned:
            lines.append(f"pinned: {', '.join(map(str, self.pinned))}")
        pruned = ", ".join(map(str, self.experiments)) or "none"
        lines.append(f"experiments to prune to evidence-only: {pruned}")
        lines.append(f"cache folders to delete: {len(self.items)} ({format_bytes(self.bytes)})")
        for item in self.items:
            users = ", ".join(map(str, item.experiments))
            lines.append(f"  {format_bytes(item.bytes):>10}  {item.folder}  (experiments {users})")
        if self.kept:
            lines.append(f"kept, still used by other experiments: {len(self.kept)}")
            for item in self.kept:
                users = ", ".join(map(str, item.experiments))
                lines.append(f"  {format_bytes(item.bytes):>10}  {item.folder}  (for {users})")
        lines.extend(f"note: {n}" for n in self.notes)
        if self.refused:
            lines.append(f"refused now: {self.refused}")
        return "\n".join(lines)


class PruneResult(BaseModel):
    model_config = _MODEL_CONFIG

    plan: PrunePlan
    freed_bytes: NonNegativeInt
    problems: tuple[str, ...] = ()


class EndedJob(BaseModel):
    """A Job's end and its auto-prune; `prune_refused` says why the prune did not run, in
    which case `prune` (by request, or the command line) finishes it later."""

    model_config = _MODEL_CONFIG

    best: PositiveInt | None
    prune: PruneResult | None = None
    prune_refused: str | None = None


# --- selection and the plan -----------------------------------------------------------------


def _default_selection(experiments: Sequence[Experiment], state: Retention) -> list[int]:
    chosen = []
    for e in experiments:
        if not e.ran or e.id in state.pruned or e.id in state.kept:
            continue
        failed = e.failure is not None or e.state == ExperimentState.CANCELLED
        superseded = state.ended is not None and e.state in (
            ExperimentState.SUCCEEDED,
            ExperimentState.EVALUATED,
        )
        if failed or superseded:
            chosen.append(e.id)
    return chosen


def _explicit_selection(
    experiments: Sequence[Experiment], state: Retention, requested: Sequence[int]
) -> list[int]:
    by_id = {e.id: e for e in experiments}
    problems = []
    for experiment_id in requested:
        e = by_id.get(experiment_id)
        if e is None:
            problems.append(f"there is no experiment {experiment_id}")
        elif experiment_id == state.best:
            problems.append(f"experiment {experiment_id} is the Job's best: it is kept")
        elif experiment_id in state.pinned:
            problems.append(f"experiment {experiment_id} is pinned; unpin it first")
        elif e.state in (ExperimentState.QUEUED, ExperimentState.RUNNING):
            problems.append(f"experiment {experiment_id} is {e.state}")
        elif not e.ran:
            problems.append(f"experiment {experiment_id} never ran, so it has no outputs")
    if problems:
        raise ValueError("cannot prune as asked: " + "; ".join(problems))
    return [i for i in dict.fromkeys(requested) if i not in state.pruned]


def _probe_held(path: Path, *, exclusive: bool) -> bool:
    """Whether a lock on `path` is held against us, without creating the file."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def _live_reasons(
    job: Job, experiments: Sequence[Experiment], *, probe_job_locks: bool
) -> list[str]:
    reasons = [
        f"experiment {e.id} is running; wait for it or cancel it, then prune"
        for e in experiments
        if e.state == ExperimentState.RUNNING
    ]
    if probe_job_locks and _probe_held(job.paths.run_lock_file, exclusive=True):
        reasons.append(
            "an engine run holds the job's run lock (an orphaned launch, if none is running)"
        )
    # Builders hold it shared; any holder blocks an exclusive probe.
    if probe_job_locks and _probe_held(job.paths.tuning_lock_file, exclusive=True):
        reasons.append(TUNING_BUILD_REFUSAL)
    # Shared: engine starts hold it shared, a segmenter exclusively.
    if _probe_held(job.paths.gpu_lock_file, exclusive=False):
        reasons.append("a segmenter holds the GPU lock; prune once the mask set is made")
    return reasons


def _plan(
    job: Job,
    requested: Sequence[int] | None,
    resolve_queued: ResolveQueued | None,
    *,
    probe_job_locks: bool,
) -> PrunePlan:
    experiments = list_experiments(job)
    state = retention(job)
    if requested is None:
        selected = _default_selection(experiments, state)
    else:
        selected = _explicit_selection(experiments, state, requested)
    notes: list[str] = []
    refusals = _live_reasons(job, experiments, probe_job_locks=probe_job_locks)
    if (trash := trash_problem(job)) is not None:
        refusals.append(trash)

    marked: list[int] = []
    doomed_by: dict[str, list[int]] = {}
    kept_for: dict[str, list[int]] = {}
    selected_folders: set[str] = set()
    for e in experiments:
        if e.state == ExperimentState.RUNNING:
            continue
        losing = e.id in selected or e.id in state.pruned
        folders = experiment_folders(job, e, resolve_queued)
        if folders is None:
            if e.id in state.pruned:
                continue
            if e.id in selected:
                notes.append(
                    f"experiment {e.id}: its run plan is missing or unreadable, so the cache "
                    "folders it used are unknown; it is left as it is"
                )
            elif e.state == ExperimentState.QUEUED:
                refusals.append(
                    f"experiment {e.id} is queued and its cache folders cannot be resolved "
                    "here; start or cancel it first"
                )
            else:
                refusals.append(
                    f"experiment {e.id}: its run plan is missing or unreadable, so the cache "
                    "folders it needs are unknown"
                )
            continue
        if e.id in selected:
            marked.append(e.id)
            selected_folders.update(folders)
        target = doomed_by if losing else kept_for
        for folder in folders:
            target.setdefault(folder, []).append(e.id)

    items, kept = [], []
    for folder in sorted(doomed_by):
        protected = folder in kept_for
        path = folder_path(job, folder)
        if (protected and folder not in selected_folders) or not path.is_dir() or path.is_symlink():
            continue
        if path.parent.is_symlink():
            notes.append(f"{folder} is under a symlinked node-type folder; it is left as it is")
            continue
        users = tuple(kept_for[folder] if protected else doomed_by[folder])
        item = PruneItem(folder=folder, bytes=folder_bytes(path), experiments=users)
        (kept if protected else items).append(item)
    return PrunePlan(
        job=job.id,
        ended=state.ended is not None,
        best=state.best,
        pinned=state.pinned,
        experiments=tuple(marked),
        items=tuple(items),
        kept=tuple(kept),
        notes=tuple(notes),
        refused="; ".join(refusals) or None,
    )


def plan_prune(
    job: Job,
    *,
    experiments: Sequence[int] | None = None,
    resolve_queued: ResolveQueued | None = None,
) -> PrunePlan:
    """The dry run: what `prune` would delete now, and why it would be refused, if it would.

    Takes no lock and writes nothing.
    """
    return _plan(job, experiments, resolve_queued, probe_job_locks=True)


# --- pruning --------------------------------------------------------------------------------


def prune(
    job: Job,
    *,
    experiments: Sequence[int] | None = None,
    actor: Actor = "user",
    reason: str,
    resolve_queued: ResolveQueued | None = None,
) -> PruneResult:
    """Prune the selection (see the module docstring); PruneRefusedError if it cannot now.

    With the default selection on an ended Job this also finishes an auto-prune that could not
    run when the Job ended.
    """
    with job.locked():
        job.check_current()
        return _prune_locked(job, experiments, actor, reason, resolve_queued, auto=False)


def _prune_locked(
    job: Job,
    experiments: Sequence[int] | None,
    actor: Actor,
    reason: str,
    resolve_queued: ResolveQueued | None,
    *,
    auto: bool,
) -> PruneResult:
    job.require_lock("pruning")
    # Each lock is released however the rest fails, taking the next lock included.
    with contextlib.ExitStack() as held:
        run_lock = try_exclusive_lock(job.paths.run_lock_file)
        if run_lock is None:
            raise PruneRefusedError(
                "an engine run holds the job's run lock; wait for it to end (or stop an "
                "orphaned launch), then prune"
            )
        held.callback(os.close, run_lock)
        # Held exclusive to the end, so no tuning package starts reading folders this deletes.
        tuning_lock = try_exclusive_lock(job.paths.tuning_lock_file)
        if tuning_lock is None:
            raise PruneRefusedError(TUNING_BUILD_REFUSAL)
        held.callback(os.close, tuning_lock)
        plan = _plan(job, experiments, resolve_queued, probe_job_locks=False)
        if plan.refused:
            raise PruneRefusedError(plan.refused)
        if not plan.experiments and not plan.items:
            return PruneResult(plan=plan, freed_bytes=0)
        job.log_event(
            actor,
            PRUNED,
            reason,
            {
                "experiments": list(plan.experiments),
                "folders": [i.folder for i in plan.items],
                "bytes": plan.bytes,
                "auto": auto,
            },
        )
        problems = remove_folders(job, [i.folder for i in plan.items])
    freed = sum(i.bytes for i in plan.items if not (job.paths.root / i.folder).exists())
    return PruneResult(plan=plan, freed_bytes=freed, problems=tuple(problems))


def trash_problem(job: Job) -> str | None:
    """Why folders cannot be moved from the cache into `.trash` with a rename, if they cannot.

    A rename across filesystems fails (EXDEV), and it would fail only after the deletion was
    ledgered, so a cache on another filesystem is refused up front.
    """
    cache = job.paths.cache_dir
    if cache.is_symlink():
        return f"{cache} is a symlink; the cache must be a folder inside the job"
    try:
        if cache.is_dir() and cache.stat().st_dev != job.paths.root.stat().st_dev:
            return f"{cache} is on another filesystem than the job"
    except OSError as err:
        return f"{cache} cannot be read: {err}"
    return None


def remove_folders(job: Job, folders: Iterable[str]) -> list[str]:
    """Delete cache folders through `.trash`; the caller holds the job and run locks."""
    job.require_lock("removing cache folders")
    trash = job.paths.trash_dir
    problems = _empty_trash(trash)
    trash.mkdir(exist_ok=True)
    for folder in folders:
        path = folder_path(job, folder)
        if path.is_symlink() or path.parent.is_symlink() or not path.is_dir():
            continue
        try:
            path.rename(trash / f"{path.parent.name}-{path.name}-{uuid.uuid4().hex[:8]}")
        except OSError as err:
            problems.append(f"{folder} could not be moved out of the cache: {err}")
    problems += _empty_trash(trash)
    return problems


def _empty_trash(trash: Path) -> list[str]:
    if not trash.is_dir():
        return []
    errors: list[str] = []

    def failed(_function: object, path: str, err: BaseException) -> None:
        errors.append(f"could not delete {path}: {err}")

    for entry in trash.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry, onexc=failed)
        else:
            try:
                entry.unlink()
            except OSError as err:
                failed(None, str(entry), err)
    return errors


def end_job(
    job: Job,
    *,
    best: int | None,
    outcome: StopReason,
    actor: Actor = "agent",
    reason: str,
    resolve_queued: ResolveQueued | None = None,
) -> EndedJob:
    """End the Job, naming its best experiment, and auto-prune (spec 3.6, test 12).

    Refused while an experiment is queued or running. The end and the auto-prune run under one
    hold of the job lock. The end is ledgered whatever the prune does: a prune that is refused
    or fails is reported in `prune_refused`, not raised, and a later `prune` with the default
    selection finishes it.
    """
    with job.locked():
        job.check_current()
        if retention(job).ended is not None:
            raise ValueError(f"job {job.id} has already ended")
        in_flight = [e.id for e in list_experiments(job) if e.state in IN_FLIGHT]
        if in_flight:
            raise ValueError(
                f"experiments {', '.join(map(str, in_flight))} are queued or running; wait for "
                "them or cancel them before ending the job"
            )
        if best is not None:
            check_best(job, best)
        job.log_event(actor, JOB_ENDED, reason, {"best": best, "outcome": outcome})
        try:
            result = _prune_locked(
                job,
                None,
                "server",
                "auto-prune at job end: failed and superseded experiments",
                resolve_queued,
                auto=True,
            )
        except Exception as err:  # the end stands; a later default prune finishes the job
            refused = f"{type(err).__name__}: {err}"
            try:
                job.log_event("server", AUTO_PRUNE_REFUSED, refused)
            except Exception:  # a stale or failing ledger; the refusal is still returned
                logger.warning("could not ledger the refused auto-prune", exc_info=True)
            return EndedJob(best=best, prune_refused=refused)
    return EndedJob(best=best, prune=result)
