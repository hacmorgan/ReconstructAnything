"""A user's tuning commit: validated against the manifest they saw, then ledgered.

`record_commit` writes the only ledger entry of the tuning viewer (`tuning.committed`). The
entry holds everything `commits` needs to rebuild the `Commit`, so nothing else is stored.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from reconstruct_anything.engine.pipeline_config import Override
from reconstruct_anything.job import Job

from .knobs import Kind, StoppingPoint, Target, knob

if TYPE_CHECKING:
    # Imported lazily: experiments import this module, and the package module imports them.
    from .package import Manifest

TUNING_COMMITTED = "tuning.committed"
_REASON = "chosen in the tuning viewer"

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")


class CommitError(ValueError):
    pass


class CommittedValue(BaseModel):
    model_config = _MODEL_CONFIG

    knob: str
    value: float
    stock: float | None
    kind: Kind
    target: Target
    path: str | None
    translation: str | None


class Commit(BaseModel):
    model_config = _MODEL_CONFIG

    seq: int
    experiment: int
    stopping_point: StoppingPoint
    package: str
    values: tuple[CommittedValue, ...]
    comment: str | None
    at: datetime


class FollowUps(BaseModel):
    model_config = _MODEL_CONFIG

    overrides: tuple[Override, ...]
    fused_cloud: dict[str, float]
    cut: dict[str, float]
    notes: tuple[str, ...]


def _validated(manifest: Manifest, values: Mapping[str, float]) -> tuple[CommittedValue, ...]:
    if not values:
        raise CommitError("a commit needs at least one value")
    shown = {info.knob: info for info in manifest.knobs}
    chosen: list[CommittedValue] = []
    for knob_id, value in values.items():
        info = shown.get(knob_id)
        if info is None:
            raise CommitError(
                f"{knob_id!r} is not a knob of this package; its knobs are {', '.join(shown)}"
            )
        spec = knob(knob_id)
        # bool is an int, and NaN or inf fail int() with a library error, not a refusal.
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise CommitError(f"{knob_id} needs a number, not {value!r}")
        if not math.isfinite(value):
            raise CommitError(f"{knob_id} needs a finite number, not {value}")
        if spec.integer and float(value) != int(value):
            raise CommitError(f"{knob_id} needs a whole number, not {value}")
        if not info.minimum <= value <= info.maximum:
            raise CommitError(
                f"{knob_id} must be between {info.minimum:g} and {info.maximum:g}, not {value}"
            )
        chosen.append(
            CommittedValue(
                knob=knob_id,
                value=value,
                stock=info.stock,
                kind=spec.kind,
                target=spec.target,
                path=spec.path,
                translation=spec.translation,
            )
        )
    return tuple(chosen)


def _commit_of(seq: int, at: datetime, details: Mapping[str, object]) -> Commit:
    # The ledger adds its own keys (such as `changes`) to details.
    own = {k: details[k] for k in Commit.model_fields if k in details}
    return Commit.model_validate({**own, "seq": seq, "at": at})


def record_commit(
    job: Job, manifest: Manifest, values: Mapping[str, float], comment: str | None
) -> Commit:
    chosen = _validated(manifest, values)
    details = {
        "experiment": manifest.experiment,
        "stopping_point": manifest.stopping_point,
        "package": manifest.digest,
        "values": [v.model_dump(mode="json") for v in chosen],
        "comment": comment,
    }
    reason = f"{_REASON}: {comment}" if comment else _REASON
    with job.locked():
        entry = job.log_event("user", TUNING_COMMITTED, reason, details)
    return _commit_of(entry.seq, entry.timestamp, details)


def follow_ups(commit: Commit) -> FollowUps:
    reason = f"tuning commit #{commit.seq}: {_REASON}"
    overrides: list[Override] = []
    fused_cloud: dict[str, float] = {}
    cut: dict[str, float] = {}
    notes: list[str] = []
    for v in commit.values:
        if v.target == "engine-override" and v.path is not None:
            overrides.append(Override(path=v.path, value=v.value, reason=reason))
        elif v.target == "fused-cloud":
            fused_cloud["max_sim"] = v.value
        elif v.target == "cut":
            cut["max_cloud_distance"] = v.value
        if v.translation:
            notes.append(f"{v.knob} is a translation: {v.translation}.")
        if v.kind == "estimate":
            notes.append(f"{v.knob} is an estimate: the engine may not give the same result.")
    if overrides and fused_cloud:
        notes.append(
            "The viewer showed the engine settings and max-sim together. The max-sim filter "
            "applies to the tuned experiment's fused cloud now, without the new settings; the "
            "child proposed with this commit fuses with it too, so the child's fused cloud, once "
            "it has run, is the one that shows the combined preview."
        )
    return FollowUps(
        overrides=tuple(overrides), fused_cloud=fused_cloud, cut=cut, notes=tuple(notes)
    )


def commits(job: Job, experiment: int | None = None) -> tuple[Commit, ...]:
    found = (
        _commit_of(e.seq, e.timestamp, e.details)
        for e in job.ledger.entries()
        if e.action == TUNING_COMMITTED
    )
    return tuple(c for c in found if experiment is None or c.experiment == experiment)


_LATEST_SHOWN = 5


def commit_by_seq(job: Job, seq: int) -> Commit:
    """The commit recorded at ledger sequence number `seq`; CommitError naming the latest
    commits when `seq` is not a `tuning.committed` entry of this job."""
    found = commits(job)
    for commit in found:
        if commit.seq == seq:
            return commit
    if not found:
        raise CommitError(f"tuning commit #{seq} is not in this job: it has no tuning commits")
    latest = ", ".join(f"#{c.seq}" for c in reversed(found[-_LATEST_SHOWN:]))
    raise CommitError(
        f"tuning commit #{seq} is not a tuning commit of this job; its latest are {latest}"
    )


def _latest_max_sim(found: tuple[Commit, ...]) -> float | None:
    for commit in reversed(found):
        for v in commit.values:
            if v.knob == "max-sim":
                return v.value
    return None


def committed_max_sim(job: Job, experiment: int) -> float | None:
    """The highest similarity cost the experiment's fused cloud applies: its own latest
    max-sim commit, else the max-sim of the tuning commit its record names (a child proposed
    from a commit that mixed engine overrides with max-sim), else None."""
    own = _latest_max_sim(commits(job, experiment))
    if own is not None:
        return own
    # Imported here: the experiments package imports this module.
    from reconstruct_anything.experiments.experiment import get_experiment

    try:
        named = get_experiment(job, experiment).record.tuning_commit
    except KeyError:
        return None
    if named is None:
        return None
    try:
        return _latest_max_sim((commit_by_seq(job, named),))
    except CommitError:
        return None
