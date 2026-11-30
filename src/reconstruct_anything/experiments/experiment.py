"""Experiments: a Pipeline Configuration plus a hypothesis, in a lineage tree (spec 3.4, 4.2).

An experiment is two things on disk:

- its **record** (`ExperimentRecord`): configuration, the content identity of its images,
  hypothesis, parent and the estimate it was proposed with. It is a recorded document
  (`job.documents`): written once, ledgered with its sha256, re-hashed on every load. It never
  changes, so a run experiment is reproducible from it.
- its **progress**: one ledger entry per step through the state machine below, each holding what
  that step adds (the start's checks, the run's identity, its result and failure class, the
  evaluation's headline metrics). The state is never stored; it is folded from the ledger, so a
  crash leaves either the whole step or none of it. This module is the only writer of steps.

States and transitions (spec 4.2; `TRANSITIONS`):

    proposed ──► awaiting-approval ──► queued ──► running ──► succeeded ──► evaluated
       │  └──────────────────────────►┘ │            │
       │               │ (declined)      │            ├──► failed ──► evaluated
       └───────────────┴──► withdrawn    │            └──► cancelled
                                         └──► cancelled

Leaving `running` happens only through `finish_run`, which carries the run's result and charges
it to the budget. Starting (into `queued`) is guarded by the hard rules in `rules.py`. Writers
take the job lock and check the handle is current; call them outside `job.locked()`, except
`queue_experiment`, whose caller holds the lock across its rule checks.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from ..capture.curation import load_working_copies, working_copy_changed, working_copy_path
from ..engine.pipeline_config import PipelineConfiguration
from ..engine.stages import Stage
from ..job import (
    Actor,
    Approval,
    Budget,
    BudgetUsage,
    DocumentStore,
    Job,
    LedgerEntry,
    NotRecordedError,
)
from ..job.ledger import LedgerCorruptError

_MODEL_CONFIG = ConfigDict(
    frozen=True, extra="forbid", ser_json_timedelta="float", revalidate_instances="always"
)

TRANSITIONED = "experiment.transitioned"
APPROVAL_REQUESTED = "experiment.approval-requested"
APPROVAL_RECORDED = "approval.recorded"  # `Job.record_approval`'s action

# The budget limits the server enforces; tokens and images are advisory (spec 3.1).
HARD_USAGE_FIELDS = tuple(line.name for line in Budget().summary() if line.hard)


class ExperimentState(StrEnum):
    PROPOSED = "proposed"
    AWAITING_APPROVAL = "awaiting-approval"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EVALUATED = "evaluated"
    WITHDRAWN = "withdrawn"


TRANSITIONS: Mapping[ExperimentState, frozenset[ExperimentState]] = MappingProxyType(
    {
        ExperimentState.PROPOSED: frozenset(
            {ExperimentState.AWAITING_APPROVAL, ExperimentState.QUEUED, ExperimentState.WITHDRAWN}
        ),
        ExperimentState.AWAITING_APPROVAL: frozenset(
            {ExperimentState.QUEUED, ExperimentState.WITHDRAWN}
        ),
        # Not in the spec diagram: a queued run that is cancelled never starts.
        ExperimentState.QUEUED: frozenset({ExperimentState.RUNNING, ExperimentState.CANCELLED}),
        ExperimentState.RUNNING: frozenset(
            {ExperimentState.SUCCEEDED, ExperimentState.FAILED, ExperimentState.CANCELLED}
        ),
        ExperimentState.SUCCEEDED: frozenset({ExperimentState.EVALUATED}),
        ExperimentState.FAILED: frozenset({ExperimentState.EVALUATED}),
        ExperimentState.CANCELLED: frozenset(),
        ExperimentState.EVALUATED: frozenset(),
        ExperimentState.WITHDRAWN: frozenset(),
    }
)
# States reachable only through a start: every one of them carries a `StartRecord`.
STARTED = frozenset(
    {
        ExperimentState.QUEUED,
        ExperimentState.RUNNING,
        ExperimentState.SUCCEEDED,
        ExperimentState.FAILED,
        ExperimentState.CANCELLED,
        ExperimentState.EVALUATED,
    }
)
# Started and not finished: their estimates are still committed against budget and disk.
IN_FLIGHT = frozenset({ExperimentState.QUEUED, ExperimentState.RUNNING})

# Failure classes from spec 4.2 and 3.6; the runner (Task 18) classifies.
FailureClass = Literal[
    "out-of-gpu-memory",
    "sfm-not-converged",
    "too-few-cameras",
    "empty-dense-cloud",
    "out-of-disk",
    "other",
]
HypothesisHeld = Literal["yes", "no", "unclear"]


class InvalidTransitionError(ValueError):
    """The experiment's state does not allow this step; the message names the allowed ones."""


def _not_blank(value: str, what: str) -> str:
    if not value.strip():
        raise ValueError(f"{what} must not be blank")
    return value


def _pairs(value: Any) -> Any:
    """A mapping as `(key, value)` pairs sorted by key, so the field stays immutable."""
    if isinstance(value, Mapping):
        return tuple(sorted(value.items()))
    return value


def _unique_keys(pairs: tuple[tuple[str, Any], ...], what: str) -> None:
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{what} names a key more than once: {keys}")


def add_usage(*usages: BudgetUsage) -> BudgetUsage:
    return BudgetUsage(
        iterations=sum(u.iterations for u in usages),
        wall_clock=sum((u.wall_clock for u in usages), timedelta(0)),
        gpu_hours=sum(u.gpu_hours for u in usages),
        tokens=sum(u.tokens for u in usages),
        images=sum(u.images for u in usages),
    )


def within_hard_limits(usage: BudgetUsage, allowed: BudgetUsage) -> bool:
    return all(getattr(usage, f) <= getattr(allowed, f) for f in HARD_USAGE_FIELDS)


# --- estimates ------------------------------------------------------------------------------


class Bound(BaseModel):
    """An estimated quantity: the expected value and an upper bound; rules use the bound."""

    model_config = _MODEL_CONFIG

    expected: NonNegativeFloat
    upper: NonNegativeFloat

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not (math.isfinite(self.expected) and math.isfinite(self.upper)):
            raise ValueError("estimates must be finite")
        if self.upper < self.expected:
            raise ValueError(f"upper bound {self.upper} is below expected {self.expected}")
        return self


class CostEstimate(BaseModel):
    """What a run is expected to cost; the Cost Model (Task 17) produces these.

    Only the stages the configuration re-runs are covered (spec 4.1), so a child that reuses its
    parent's outputs is cheaper than the same configuration run from scratch.
    """

    model_config = _MODEL_CONFIG

    time_seconds: Bound
    peak_vram_bytes: Bound
    disk_bytes: Bound
    stages: tuple[Stage, ...] = ()
    basis: str = ""

    def spend(self) -> BudgetUsage:
        """The budget a run of this estimate may use, at its upper bound.

        The whole run counts as GPU time: v1 has one GPU slot, held for the whole run.
        """
        seconds = self.time_seconds.upper
        return BudgetUsage(
            iterations=1, wall_clock=timedelta(seconds=seconds), gpu_hours=seconds / 3600
        )

    @property
    def disk_upper_bytes(self) -> int:
        return math.ceil(self.disk_bytes.upper)


# --- the record -----------------------------------------------------------------------------


class Hypothesis(BaseModel):
    """What the experiment changes and what the agent expects to see as a result."""

    model_config = _MODEL_CONFIG

    change: str
    expectation: str

    @field_validator("change", "expectation")
    @classmethod
    def _given(cls, value: str) -> str:
        return _not_blank(value, "a hypothesis's change and expectation")


class ExperimentRecord(BaseModel):
    """The immutable part of an experiment; see the module docstring."""

    model_config = _MODEL_CONFIG

    schema_version: int = 1
    id: PositiveInt
    created_at: datetime
    parent: PositiveInt | None = None
    hypothesis: Hypothesis
    configuration: PipelineConfiguration
    # `(image path, content sha256)` in the configuration's image order. The engine hashes
    # image paths only, so content identity is what shows a re-curated image at the same path.
    image_sha256: tuple[tuple[str, str], ...]
    estimate: CostEstimate | None = None
    # The `tuning.committed` ledger entry this experiment follows.
    tuning_commit: PositiveInt | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        # Parents are recorded first, so the lineage can never hold a cycle.
        if self.parent is not None and self.parent >= self.id:
            raise ValueError(f"parent {self.parent} must be an earlier experiment than {self.id}")
        if tuple(p for p, _ in self.image_sha256) != self.configuration.images:
            raise ValueError("image_sha256 must list the configuration's images, in order")
        return self

    @property
    def stage(self) -> Stage:
        return self.configuration.stage

    @property
    def fingerprint(self) -> str:
        return self.configuration.fingerprint


EXPERIMENTS = DocumentStore(
    kind="experiment",
    model=ExperimentRecord,
    folder=lambda paths: paths.experiment_records_dir,
    action="experiment.proposed",
    key_field="id",
    key_pattern=re.compile(r"[1-9][0-9]*"),
    key_type=int,
)


# --- what progress adds ---------------------------------------------------------------------


class ApprovalRequest(BaseModel):
    """What the user is asked to approve: this estimate, bringing the job to `projected`."""

    model_config = _MODEL_CONFIG

    estimate: CostEstimate
    projected: BudgetUsage


class StartRecord(BaseModel):
    """What a start was checked against, kept with the step that queued the run."""

    model_config = _MODEL_CONFIG

    estimate: CostEstimate
    spend: BudgetUsage
    # The job's usage, runs in flight and this run's spend, as the budget rule saw them.
    projected: BudgetUsage
    # Index into `JobRecord.approvals` of the approval that covered an over-budget start.
    approval: NonNegativeInt | None = None
    preview: PositiveInt | None = None
    override_reason: str | None = None
    # Why each S2 ancestor did not count, kept when an override reason let the run start.
    preview_rejections: tuple[str, ...] = ()
    rerun_reason: str | None = None
    repeats: tuple[PositiveInt, ...] = ()
    free_after_bytes: int
    # Why a start went ahead despite admission problems (free VRAM), and those problems.
    admission_override_reason: str | None = None
    admission_overridden: tuple[str, ...] = ()


class RunIdentity(BaseModel):
    """Which engine process a running experiment is, so a reopened job can reattach (spec 9).

    Before launching, the runner (Task 18) rehashes the working copies and must compare them
    with the experiment's `record.image_sha256`, not only with the manifest.
    """

    model_config = _MODEL_CONFIG

    host: str
    pid: PositiveInt
    process_group: PositiveInt
    run_dir: str
    started_at: datetime

    @field_validator("run_dir")
    @classmethod
    def _absolute(cls, run_dir: str) -> str:
        if not Path(run_dir).is_absolute():
            raise ValueError(f"run_dir {run_dir} must be absolute")
        return run_dir


class RunResult(BaseModel):
    """What a run actually used and how far it got; reported by the runner.

    The per-node figures are what the Cost Model (Task 17) learns from, when the runner has them.
    """

    model_config = _MODEL_CONFIG

    stage_reached: Stage | None = None
    wall_clock: timedelta = Field(ge=timedelta(0))
    # Required, never defaulted: an unreported figure would let max_gpu_hours stop binding.
    gpu_hours: NonNegativeFloat
    peak_vram_bytes: NonNegativeInt | None = None
    disk_bytes: NonNegativeInt | None = None
    node_seconds: tuple[tuple[str, NonNegativeFloat], ...] = ()
    node_peak_vram_bytes: tuple[tuple[str, NonNegativeInt], ...] = ()
    # Nodes this run finished computing, and those it reused from the cache (SUCCESS at launch);
    # the per-node figures above cover computed nodes only.
    computed_nodes: tuple[str, ...] = ()
    reused_nodes: tuple[str, ...] = ()
    # Free GPU memory measured just before launch, when it could be measured.
    vram_free_at_start_bytes: NonNegativeInt | None = None
    # GPU memory a node's log says it needs (DepthMap's first-tile requirement), even on OOM.
    vram_requirement_bytes: tuple[tuple[str, NonNegativeInt], ...] = ()
    # What evaluation should look at that is not a failure (a low share of views registered).
    warnings: tuple[str, ...] = ()

    @field_validator(
        "node_seconds", "node_peak_vram_bytes", "vram_requirement_bytes", mode="before"
    )
    @classmethod
    def _as_pairs(cls, value: Any) -> Any:
        return _pairs(value)

    @model_validator(mode="after")
    def _one_figure_per_node(self) -> Self:
        _unique_keys(self.node_seconds, "node_seconds")
        _unique_keys(self.node_peak_vram_bytes, "node_peak_vram_bytes")
        _unique_keys(self.vram_requirement_bytes, "vram_requirement_bytes")
        return self


class Failure(BaseModel):
    """A classified failure with *suggested* remedies; the server never retries on its own."""

    model_config = _MODEL_CONFIG

    failure_class: FailureClass
    message: str
    node: str | None = None
    remedies: tuple[str, ...] = ()


class Evaluation(BaseModel):
    model_config = _MODEL_CONFIG

    # Headline metrics (Task 20 names them) as sorted `(name, value)` pairs; a dict is accepted.
    metrics: tuple[tuple[str, float], ...] = ()
    hypothesis_held: HypothesisHeld | None = None

    @field_validator("metrics", mode="before")
    @classmethod
    def _as_pairs(cls, value: Any) -> Any:
        return _pairs(value)

    @field_validator("metrics")
    @classmethod
    def _finite(cls, metrics: tuple[tuple[str, float], ...]) -> tuple[tuple[str, float], ...]:
        _unique_keys(metrics, "metrics")
        bad = sorted(k for k, v in metrics if not math.isfinite(v))
        if bad:
            raise ValueError(f"metrics must be finite: {bad}")
        return metrics


class Step(BaseModel):
    """One ledgered step of an experiment's progress."""

    model_config = _MODEL_CONFIG

    seq: int
    timestamp: datetime
    actor: Actor
    action: str
    previous: ExperimentState
    state: ExperimentState
    reason: str = ""


class Experiment(BaseModel):
    """An experiment as it stands: its record plus everything its ledgered steps added."""

    model_config = _MODEL_CONFIG

    record: ExperimentRecord
    state: ExperimentState = ExperimentState.PROPOSED
    steps: tuple[Step, ...] = ()
    # Every approval request, oldest first; the last is the pending one.
    requests: tuple[ApprovalRequest, ...] = ()
    start: StartRecord | None = None
    run: RunIdentity | None = None
    result: RunResult | None = None
    failure: Failure | None = None
    evaluation: Evaluation | None = None

    @model_validator(mode="after")
    def _started_has_a_start(self) -> Self:
        if (self.state in STARTED) != (self.start is not None):
            raise ValueError(
                f"a {self.state} experiment must have a start record exactly when started"
            )
        return self

    @property
    def id(self) -> int:
        return self.record.id

    @property
    def parent(self) -> int | None:
        return self.record.parent

    @property
    def request(self) -> ApprovalRequest | None:
        return self.requests[-1] if self.requests else None

    @property
    def ran(self) -> bool:
        """Whether the engine was launched for it (it reached running)."""
        return any(s.state == ExperimentState.RUNNING for s in self.steps)


# --- reading --------------------------------------------------------------------------------


def _step(entry: LedgerEntry, previous: ExperimentState, state: ExperimentState) -> Step:
    return Step(
        seq=entry.seq,
        timestamp=entry.timestamp,
        actor=entry.actor,
        action=entry.action,
        previous=previous,
        state=state,
        reason=entry.reason,
    )


def _advance(experiment: Experiment, entry: LedgerEntry) -> Experiment:
    details = entry.details
    update: dict[str, Any] = {}
    if entry.action == APPROVAL_RECORDED:
        if (
            details.get("decision") != "declined"
            or experiment.state != ExperimentState.AWAITING_APPROVAL
        ):
            return experiment
        # A decline withdraws the experiment in the same ledger entry that records it.
        target = ExperimentState.WITHDRAWN
    elif entry.action == APPROVAL_REQUESTED:
        if experiment.state not in (ExperimentState.PROPOSED, ExperimentState.AWAITING_APPROVAL):
            raise ValueError(f"approval requested while {experiment.state}")
        target = ExperimentState.AWAITING_APPROVAL
        request = ApprovalRequest.model_validate(details["request"])
        update["requests"] = (*experiment.requests, request)
    else:
        previous, target = ExperimentState(details["from"]), ExperimentState(details["to"])
        if previous != experiment.state or target not in TRANSITIONS[previous]:
            raise ValueError(f"transition {previous} -> {target} while {experiment.state}")
        if target == ExperimentState.QUEUED:
            update["start"] = StartRecord.model_validate(details["start"])
        if target == ExperimentState.RUNNING:
            update["run"] = RunIdentity.model_validate(details["run"])
        if previous == ExperimentState.RUNNING:
            update["result"] = RunResult.model_validate(details["result"])
            if details.get("failure") is not None:
                update["failure"] = Failure.model_validate(details["failure"])
        if target == ExperimentState.EVALUATED:
            update["evaluation"] = Evaluation.model_validate(details["evaluation"])
    step = _step(entry, experiment.state, target)
    return Experiment.model_validate(
        {**dict(experiment), **update, "state": target, "steps": (*experiment.steps, step)}
    )


def _fold(job: Job, only: int | None = None) -> dict[int, Experiment]:
    listing = EXPERIMENTS.list(job)
    problems = listing.problems
    if only is not None:
        problems = {k: v for k, v in problems.items() if k == only}
    if problems:
        raise ValueError(
            "experiment records cannot be trusted: "
            + "; ".join(f"{k}: {v}" for k, v in problems.items())
        )
    experiments = {
        r.id: Experiment(record=r) for r in listing.documents if only is None or r.id == only
    }
    if only is not None and only not in experiments:
        known = ", ".join(str(r.id) for r in listing.documents) or "none"
        raise NotRecordedError(f"no experiment {only!r}; recorded experiments: {known}")
    for entry in job.ledger.entries():
        if entry.action not in (TRANSITIONED, APPROVAL_REQUESTED, APPROVAL_RECORDED):
            continue
        experiment_id = entry.details.get("experiment")
        if only is not None and experiment_id != only:
            continue
        if entry.action == APPROVAL_RECORDED and experiment_id not in experiments:
            continue
        if experiment_id not in experiments:
            raise LedgerCorruptError(
                f"ledger entry {entry.seq}: {entry.action} for unknown experiment {experiment_id!r}"
            )
        try:
            experiments[experiment_id] = _advance(experiments[experiment_id], entry)
        except (KeyError, ValueError, ValidationError) as err:
            raise LedgerCorruptError(
                f"ledger entry {entry.seq}: experiment {experiment_id}: {err}"
            ) from err
    return experiments


def list_experiments(job: Job) -> tuple[Experiment, ...]:
    """Every recorded experiment as it stands, by id.

    Strict: raises ValueError if any record no longer loads (edited since it was recorded), and
    LedgerCorruptError if the ledger holds a step the state machine does not allow. Starts and
    the rules use this, so they are never checked against experiments that cannot be trusted.
    """
    experiments = _fold(job)
    return tuple(experiments[k] for k in sorted(experiments))


def get_experiment(job: Job, experiment_id: int) -> Experiment:
    """One experiment as it stands, folded from its own record and steps only.

    Every record is still read and hashed, but problems with other experiments' records are
    ignored, so a run can be finished or cancelled when an unrelated record is damaged.
    """
    return _fold(job, only=experiment_id)[experiment_id]


def find_experiment(experiments: Iterable[Experiment], experiment_id: int) -> Experiment:
    by_id = {e.id: e for e in experiments}
    if experiment_id not in by_id:
        known = ", ".join(str(i) for i in by_id) or "none"
        raise NotRecordedError(f"no experiment {experiment_id!r}; recorded experiments: {known}")
    return by_id[experiment_id]


def ancestors(experiments: Iterable[Experiment], experiment: Experiment) -> tuple[Experiment, ...]:
    """The parent chain, nearest first."""
    by_id = {e.id: e for e in experiments}
    chain: list[Experiment] = []
    parent = experiment.parent
    while parent is not None:
        chain.append(by_id[parent])
        parent = by_id[parent].parent
    return tuple(chain)


def committed_starts(
    experiments: Iterable[Experiment], excluding: int | None = None
) -> tuple[StartRecord, ...]:
    """Start records of the runs queued or running, whose estimates are not yet charged."""
    return tuple(e.start for e in experiments if e.state in IN_FLIGHT and e.id != excluding)


def projected_usage(
    job: Job, experiments: Iterable[Experiment], experiment: Experiment, spend: BudgetUsage
) -> BudgetUsage:
    """The job's usage so far, plus the runs in flight and `spend`, each at its upper bound."""
    in_flight = committed_starts(experiments, excluding=experiment.id)
    return add_usage(job.record.budget.usage, *(s.spend for s in in_flight), spend)


# --- writing --------------------------------------------------------------------------------


def _image_identity(job: Job, configuration: PipelineConfiguration) -> tuple[tuple[str, str], ...]:
    """Each image's content sha256 from the working-copy manifest.

    An experiment runs on this job's working copies only: an image elsewhere, or one whose
    working copy is missing or changed since the manifest recorded it, is refused.
    """
    copies = {
        str(working_copy_path(job, c.image)): c for c in load_working_copies(job).copies.values()
    }
    unknown = [i for i in configuration.images if i not in copies]
    if unknown:
        raise ValueError(
            f"images that are not working copies of this job: {unknown}; configure the "
            "experiment with configure_for_job"
        )
    changed = [i for i in configuration.images if working_copy_changed(job, copies[i])]
    if changed:
        raise ValueError(f"working copies missing or changed since they were made: {changed}")
    return tuple((i, copies[i].working_sha256) for i in configuration.images)


def propose_experiment(
    job: Job,
    configure: Callable[[], PipelineConfiguration],
    *,
    hypothesis: Hypothesis,
    parent: int | None = None,
    estimate: CostEstimate | None = None,
    tuning_commit: int | None = None,
    actor: Actor = "agent",
    reason: str,
) -> ExperimentRecord:
    """Record a new experiment in state proposed. Never runs anything (spec 6).

    `configure` is called while the job lock is held, as `configure_for_job` requires, e.g.
    `lambda: configure_for_job(job, stage, composed, selection="all")`. A `tuning_commit` must
    be the sequence number of a `tuning.committed` entry (CommitError otherwise).
    """
    with job.locked():
        job.check_current()
        if parent is not None:
            get_experiment(job, parent)
        if tuning_commit is not None:
            # Imported here: the tuning package reads experiments.
            from ..tuning.commit import commit_by_seq

            commit_by_seq(job, tuning_commit)
        configuration = configure()
        images = _image_identity(job, configuration)
        created_at = job.clock()

        def build(number: int) -> ExperimentRecord:
            return ExperimentRecord(
                id=number,
                created_at=created_at,
                parent=parent,
                hypothesis=hypothesis,
                configuration=configuration,
                image_sha256=images,
                estimate=estimate,
                tuning_commit=tuning_commit,
            )

        details: dict[str, Any] = {"parent": parent, "fingerprint": configuration.fingerprint}
        if tuning_commit is not None:
            details["tuning_commit"] = tuning_commit
        return EXPERIMENTS.record_next(job, build, actor=actor, reason=reason, details=details)


def check_transition(experiment: Experiment, target: ExperimentState) -> None:
    """Raise InvalidTransitionError unless `experiment` may become `target`."""
    if target not in TRANSITIONS[experiment.state]:
        allowed = ", ".join(sorted(TRANSITIONS[experiment.state])) or "none (it is final)"
        raise InvalidTransitionError(
            f"experiment {experiment.id} is {experiment.state}; it cannot become {target}. "
            f"From {experiment.state} it can become: {allowed}."
        )


def _details(experiment: Experiment, target: ExperimentState, **extra: Any) -> dict[str, Any]:
    return {"experiment": experiment.id, "from": str(experiment.state), "to": str(target), **extra}


Check = Callable[[Job, Experiment], None]


def _transition(
    job: Job,
    experiment_id: int,
    target: ExperimentState,
    *,
    actor: Actor,
    reason: str,
    check: Check | None = None,
    **extra: Any,
) -> Experiment:
    """One step that is not a start or a run's end; `check` runs under the same lock hold."""
    with job.locked():
        job.check_current()
        experiment = get_experiment(job, experiment_id)
        if experiment.state == ExperimentState.RUNNING:
            raise InvalidTransitionError(
                f"experiment {experiment_id} is running; a run ends only through the runner "
                "(finish_run), which records its result"
            )
        check_transition(experiment, target)
        if check is not None:
            check(job, experiment)
        job.log_event(actor, TRANSITIONED, reason, _details(experiment, target, **extra))
    return get_experiment(job, experiment_id)


def request_approval(
    job: Job, experiment_id: int, estimate: CostEstimate, *, actor: Actor = "agent", reason: str
) -> Experiment:
    """Move a proposed experiment to awaiting-approval, or re-ask with a new estimate.

    The request records the job's usage this start is projected to reach, with the runs now in
    flight; an approval of it covers no start projected to reach more.
    """
    with job.locked():
        job.check_current()
        experiments = list_experiments(job)
        experiment = find_experiment(experiments, experiment_id)
        if experiment.state not in (ExperimentState.PROPOSED, ExperimentState.AWAITING_APPROVAL):
            raise InvalidTransitionError(
                f"experiment {experiment_id} is {experiment.state}; approval can be requested "
                "only while it is proposed or awaiting-approval"
            )
        request = ApprovalRequest(
            estimate=estimate,
            projected=projected_usage(job, experiments, experiment, estimate.spend()),
        )
        job.log_event(
            actor,
            APPROVAL_REQUESTED,
            reason,
            {"experiment": experiment_id, "request": request.model_dump(mode="json")},
        )
    return get_experiment(job, experiment_id)


def start_approval(
    experiment: Experiment,
    *,
    decision: Literal["approved", "declined"],
    source: Literal["user (elicited)", "relayed by agent"],
    timestamp: datetime,
    user_answer: str | None = None,
    evidence: tuple[str, ...] = (),
) -> Approval:
    """The user's answer to `experiment`'s pending approval request."""
    if experiment.request is None or experiment.state != ExperimentState.AWAITING_APPROVAL:
        raise InvalidTransitionError(
            f"experiment {experiment.id} is {experiment.state} with no pending approval request; "
            "request approval first"
        )
    return Approval(
        subject=f"start experiment {experiment.id}",
        decision=decision,
        source=source,
        timestamp=timestamp,
        user_answer=user_answer,
        evidence=evidence,
        experiment=experiment.id,
        projected=experiment.request.projected,
    )


def record_approval_decision(job: Job, approval: Approval, *, reason: str) -> Experiment:
    """Record the user's answer to an approval request; a decline withdraws the experiment.

    The decision and the withdrawal are one ledger entry (`Job.record_approval`'s). The answer
    must be to the latest request, so it approves what the user was actually shown.
    """
    if approval.experiment is None:
        raise ValueError("an approval decision must name the experiment it is for")
    with job.locked():
        job.check_current()
        experiment = get_experiment(job, approval.experiment)
        if experiment.state != ExperimentState.AWAITING_APPROVAL or experiment.request is None:
            raise InvalidTransitionError(
                f"experiment {experiment.id} is {experiment.state}, not awaiting-approval; "
                "request approval first"
            )
        if approval.projected != experiment.request.projected:
            raise ValueError(
                f"the approval is for a projection other than experiment {experiment.id}'s "
                "latest request; answer the latest request"
            )
        job._record_experiment_approval(approval, reason=reason)
    return get_experiment(job, approval.experiment)


def covering_approval(job: Job, experiment: Experiment, projected: BudgetUsage) -> int | None:
    """Index of the approval that covers starting `experiment` at `projected`, if any.

    Only the experiment's latest decision counts, so a later decline revokes an approval. It
    must approve the projection of one of the experiment's ledgered requests, and covers the
    start only if the job's projected usage is no larger in any hard limit than that: an
    approval for a smaller run, or one given before other runs started, does not cover more.
    """
    requested = {r.projected for r in experiment.requests}
    approvals = job.record.approvals
    for index in range(len(approvals) - 1, -1, -1):
        approval = approvals[index]
        if approval.experiment != experiment.id:
            continue
        if (
            approval.decision != "approved"
            or approval.projected is None
            or approval.projected not in requested
        ):
            return None
        return index if within_hard_limits(projected, approval.projected) else None
    return None


def queue_experiment(
    job: Job, experiment: Experiment, start: StartRecord, *, actor: Actor, reason: str
) -> None:
    """Ledger the start of `experiment`. Only `rules.start_experiment` should call this.

    The caller holds `job.locked()` across its rule checks and this write, and `experiment` is
    as it stood under that same lock hold.
    """
    job.require_lock("queue_experiment")
    check_transition(experiment, ExperimentState.QUEUED)
    job.log_event(
        actor,
        TRANSITIONED,
        reason,
        _details(experiment, ExperimentState.QUEUED, start=start.model_dump(mode="json")),
    )


def withdraw_experiment(
    job: Job, experiment_id: int, *, actor: Actor = "agent", reason: str
) -> Experiment:
    return _transition(job, experiment_id, ExperimentState.WITHDRAWN, actor=actor, reason=reason)


def _queued(job: Job, experiment: Experiment) -> None:
    if experiment.state != ExperimentState.QUEUED:
        raise InvalidTransitionError(
            f"experiment {experiment.id} is {experiment.state}; only a queued experiment is "
            "cancelled here (a running one is cancelled through the runner)"
        )


def cancel_queued(
    job: Job, experiment_id: int, *, actor: Actor = "agent", reason: str
) -> Experiment:
    """Cancel a run that has not started; a running one is cancelled through the runner."""
    return _transition(
        job, experiment_id, ExperimentState.CANCELLED, actor=actor, reason=reason, check=_queued
    )


def _one_running(job: Job, experiment: Experiment) -> None:
    running = [e.id for e in list_experiments(job) if e.state == ExperimentState.RUNNING]
    if running:
        raise InvalidTransitionError(
            f"experiment {running[0]} is running; v1 has one GPU slot, so experiment "
            f"{experiment.id} stays queued until it ends"
        )


def mark_running(job: Job, experiment_id: int, run: RunIdentity, *, reason: str = "") -> Experiment:
    """Record that the engine was launched for a queued experiment, and which process it is."""
    return _transition(
        job,
        experiment_id,
        ExperimentState.RUNNING,
        actor="server",
        reason=reason,
        check=_one_running,
        run=run.model_dump(mode="json"),
    )


def finish_run(
    job: Job,
    experiment_id: int,
    outcome: Literal["succeeded", "failed", "cancelled"],
    result: RunResult,
    *,
    failure: Failure | None = None,
    reason: str = "",
) -> Experiment:
    """Record how a run ended and charge what it used to the budget, in one ledger entry.

    Reported by the server (the runner), never the agent. A failed run needs a classified
    failure; a cancelled one may carry one (out of disk, spec 3.6); a successful one has none.
    """
    target = ExperimentState(outcome)
    if target == ExperimentState.FAILED and failure is None:
        raise ValueError("a failed run needs a classified failure")
    if target == ExperimentState.SUCCEEDED and failure is not None:
        raise ValueError("a successful run has no failure")
    with job.locked():
        job.check_current()
        experiment = get_experiment(job, experiment_id)
        if experiment.state != ExperimentState.RUNNING:
            raise InvalidTransitionError(
                f"experiment {experiment_id} is {experiment.state}, not running; only a run "
                "can finish"
            )
        details = _details(
            experiment,
            target,
            result=result.model_dump(mode="json"),
            failure=failure.model_dump(mode="json") if failure else None,
        )
        job.record_usage(
            iterations=1,
            wall_clock=result.wall_clock,
            gpu_hours=result.gpu_hours,
            reason=reason,
            details=details,
            action=TRANSITIONED,
        )
    return get_experiment(job, experiment_id)


def record_evaluation(
    job: Job,
    experiment_id: int,
    evaluation: Evaluation,
    *,
    actor: Actor = "agent",
    reason: str,
) -> Experiment:
    return _transition(
        job,
        experiment_id,
        ExperimentState.EVALUATED,
        actor=actor,
        reason=reason,
        evaluation=evaluation.model_dump(mode="json"),
    )


# --- lineage --------------------------------------------------------------------------------


class LineageNode(BaseModel):
    """One experiment in the lineage tree, with what the agent needs to read it at a glance."""

    model_config = _MODEL_CONFIG

    id: PositiveInt
    stage: Stage
    state: ExperimentState
    hypothesis: Hypothesis
    hypothesis_held: HypothesisHeld | None = None
    metrics: tuple[tuple[str, float], ...] = ()
    failure_class: FailureClass | None = None
    fingerprint: str
    children: tuple[LineageNode, ...] = ()


def lineage(job: Job) -> tuple[LineageNode, ...]:
    """The lineage forest: root experiments with their descendants, by id."""
    experiments = list_experiments(job)
    children: dict[int | None, list[Experiment]] = {}
    for experiment in experiments:
        children.setdefault(experiment.parent, []).append(experiment)

    def node(experiment: Experiment) -> LineageNode:
        evaluation = experiment.evaluation
        return LineageNode(
            id=experiment.id,
            stage=experiment.record.stage,
            state=experiment.state,
            hypothesis=experiment.record.hypothesis,
            hypothesis_held=evaluation.hypothesis_held if evaluation else None,
            metrics=evaluation.metrics if evaluation else (),
            failure_class=experiment.failure.failure_class if experiment.failure else None,
            fingerprint=experiment.record.fingerprint,
            children=tuple(node(c) for c in children.get(experiment.id, ())),
        )

    return tuple(node(e) for e in children.get(None, ()))
