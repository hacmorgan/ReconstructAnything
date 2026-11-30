"""A user's tuning commit: validated against the manifest they saw, then ledgered.

`record_commit` writes the only ledger entry of the tuning viewer (`tuning.committed`). The
entry holds everything `commits` needs to rebuild the `Commit`, so nothing else is stored.
"""

from collections.abc import Mapping
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from reconstruct_anything.engine.pipeline_config import Override
from reconstruct_anything.job import Job

from .knobs import Kind, StoppingPoint, Target, knob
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


def committed_max_sim(job: Job, experiment: int) -> float | None:
    for commit in reversed(commits(job, experiment)):
        for v in commit.values:
            if v.knob == "max-sim":
                return v.value
    return None
