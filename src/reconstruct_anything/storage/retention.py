"""Retention classes and the ledger facts they are folded from (spec 3.6).

- **Kept**: the best experiment, named when the Job ends, and every pinned one. Full outputs,
  moved to the archive root once cold (`archive.py`).
- **Evidence-only**: a pruned experiment. Its record, evidence bundles, run files
  (`experiments/<id>/`, small: graphs, logs and `run.json`, which lists the cache folders it used)
  and the job's images and mask sets all stay; only cache folders that no other experiment
  still needs are deleted (`prune.py`). It stays reproducible from its record
  (`rerun_from_record`).
- **Active**: anything else; before the Job ends, nothing is pruned without a request.

Nothing here is stored outside the ledger: pins, the Job's end, prunes, archives and restores
are each one entry, and `retention` folds them, as experiment states are folded.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, PositiveInt

from ..engine.pipeline_config import PipelineConfiguration
from ..experiments.experiment import (
    IN_FLIGHT,
    ExperimentRecord,
    ExperimentState,
    Hypothesis,
    _image_identity,
    get_experiment,
    propose_experiment,
)
from ..job import Actor, Job

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

JOB_ENDED = "job.ended"
PINNED = "experiment.pinned"
UNPINNED = "experiment.unpinned"
PRUNED = "storage.pruned"
ARCHIVED = "storage.archived"
ARCHIVE_DEFERRED = "storage.archive-deferred"
RESTORED = "storage.restored"

# Spec 4.4's stopping reasons.
StopReason = Literal["satisfied", "budget-exhausted", "plateau", "capture-limited"]
RetentionClass = Literal["kept", "evidence-only", "active"]


class JobEnd(BaseModel):
    model_config = _MODEL_CONFIG

    best: PositiveInt | None
    outcome: StopReason
    at: datetime


class Retention(BaseModel):
    """Retention as the ledger stands. `removed` maps each job-relative cache folder that was
    deleted (pruned, or archived and not restored since) to why, for evidence checks."""

    model_config = _MODEL_CONFIG

    ended: JobEnd | None = None
    pinned: tuple[PositiveInt, ...] = ()
    pruned: tuple[PositiveInt, ...] = ()
    # Experiments whose outputs are in an archive and not restored since.
    archived: tuple[PositiveInt, ...] = ()
    removed: tuple[tuple[str, str], ...] = ()

    @property
    def best(self) -> int | None:
        return self.ended.best if self.ended else None

    @property
    def kept(self) -> frozenset[int]:
        return frozenset(self.pinned) | ({self.best} if self.best is not None else set())

    def class_of(self, experiment: int) -> RetentionClass:
        if experiment in self.kept:
            return "kept"
        if experiment in self.pruned:
            return "evidence-only"
        return "active"

    def removed_note(self, path: str) -> str | None:
        """Why the job-relative `path` (a folder or a file in one) was deleted, if it was."""
        for folder, note in self.removed:
            if path == folder or path.startswith(folder + "/"):
                return note
        return None


def retention(job: Job) -> Retention:
    ended: JobEnd | None = None
    pinned: dict[int, None] = {}
    pruned: dict[int, None] = {}
    archived: dict[int, None] = {}
    removed: dict[str, str] = {}
    for entry in job.ledger.entries():
        details = entry.details
        if entry.action == JOB_ENDED:
            ended = JobEnd(best=details.get("best"), outcome=details["outcome"], at=entry.timestamp)
        elif entry.action == PINNED:
            pinned[details["experiment"]] = None
        elif entry.action == UNPINNED:
            pinned.pop(details["experiment"], None)
        elif entry.action == PRUNED:
            pruned.update(dict.fromkeys(details["experiments"]))
            for folder in details["folders"]:
                removed[folder] = (
                    f"pruned on {entry.timestamp:%Y-%m-%d} (ledger entry {entry.seq}); re-run "
                    "the experiment from its record to remake it"
                )
        elif entry.action == ARCHIVED:
            archived.update(dict.fromkeys(details["experiments"]))
            for folder in details["folders"]:
                removed[folder] = (
                    f"archived to {details['archive']} (ledger entry {entry.seq}); restore the "
                    "job's archive to bring it back"
                )
        elif entry.action == RESTORED:
            archived.clear()
            for folder in details["folders"]:
                removed.pop(folder, None)
    return Retention(
        ended=ended,
        pinned=tuple(pinned),
        pruned=tuple(pruned),
        archived=tuple(archived),
        removed=tuple(sorted(removed.items())),
    )


def pin_experiment(job: Job, experiment_id: int, *, actor: Actor = "user", reason: str) -> None:
    """Keep an experiment's full outputs: no prune deletes a cache folder it uses."""
    with job.locked():
        job.check_current()
        get_experiment(job, experiment_id)
        state = retention(job)
        if experiment_id in state.pruned:
            raise ValueError(
                f"experiment {experiment_id} was pruned to evidence-only; re-run it from its "
                "record (rerun_from_record) and pin the re-run"
            )
        if experiment_id in state.pinned:
            raise ValueError(f"experiment {experiment_id} is already pinned")
        job.log_event(actor, PINNED, reason, {"experiment": experiment_id})


def unpin_experiment(job: Job, experiment_id: int, *, actor: Actor = "user", reason: str) -> None:
    with job.locked():
        job.check_current()
        pinned = retention(job).pinned
        if experiment_id not in pinned:
            listed = ", ".join(map(str, pinned)) or "none"
            raise ValueError(f"experiment {experiment_id} is not pinned; pinned: {listed}")
        job.log_event(actor, UNPINNED, reason, {"experiment": experiment_id})


def rerun_from_record(
    job: Job, experiment_id: int, *, actor: Actor = "agent", reason: str
) -> ExperimentRecord:
    """Propose a new experiment with the recorded configuration of `experiment_id`.

    For a pruned experiment: the same configuration over the same images has the same
    fingerprint and engine cache folders, so running it remakes the outputs (any node still
    cached is reused). Starting it is a repeat, so the start needs a rerun reason (`rules.py`).
    Refused if the working copies are no longer the images the record was made with.
    """
    original = get_experiment(job, experiment_id)
    if original.state in IN_FLIGHT:
        raise ValueError(f"experiment {experiment_id} is {original.state}; it has not ended yet")
    record = original.record

    def configure() -> PipelineConfiguration:
        configuration = record.configuration
        configuration.verify()
        if _image_identity(job, configuration) != record.image_sha256:
            raise ValueError(
                f"the job's working copies are not the images experiment {experiment_id} was "
                "recorded with, so it cannot be reproduced; propose a new experiment instead"
            )
        return configuration

    return propose_experiment(
        job,
        configure,
        hypothesis=Hypothesis(
            change=f"re-run of experiment {experiment_id}: {record.hypothesis.change}",
            expectation=record.hypothesis.expectation,
        ),
        parent=record.parent,
        estimate=record.estimate,
        actor=actor,
        reason=reason,
    )


def check_best(job: Job, best: int) -> None:
    """A best experiment must be one whose run succeeded and was not pruned."""
    experiment = get_experiment(job, best)
    if experiment.state not in (ExperimentState.SUCCEEDED, ExperimentState.EVALUATED) or (
        experiment.failure is not None
    ):
        raise ValueError(
            f"experiment {best} is {experiment.state}"
            f"{' (failed)' if experiment.failure else ''}; the best experiment must be one whose "
            "run succeeded"
        )
    if best in retention(job).pruned:
        raise ValueError(f"experiment {best} was pruned; re-run it from its record first")
