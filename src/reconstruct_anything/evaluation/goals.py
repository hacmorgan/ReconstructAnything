"""Goal checks: the user's goals as structured criteria, and verdicts on evidence (spec 5.5).

Goals exist only when the user states them; the agent records them as a versioned goal set on
the Job (`set_goals`), keeping the user's words. Each goal evaluates, per experiment, to pass,
fail or cannot-evaluate, citing items of a recorded Evidence bundle (`record_goal_verdict`).

- **Presence** ("legs and casters present"): the agent's verdict, from images. A pass or fail
  cites at least one image in the bundle (a render sheet, a reprojection sheet on the goal's
  target, a close-up).
- **Completeness** ("no holes in the keys"): region scores plus the agent's verdict. The server
  computes a `CompletenessCheck` from a scored reprojection against the goal's target alone and
  stores it with the verdict, naming the measure used:
  - refined masks: the mean `missing` over scored cameras, against the goal's `max_missing`
    when it has one (`refined-missing`);
  - projection masks: `missing` never approaches zero (the box's empty corners), so it is never
    thresholded; with a baseline experiment scored on the same mask set and target it is
    compared over the cameras both scored (`projection-missing-relative`), else it is reported
    without a suggestion (`projection-missing`).
  The check only suggests; the verdict is the agent's.
- **Dimensions**: scale is out of v1, so they evaluate to cannot-evaluate, always.
"""

from collections.abc import Sequence
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from ..capture.masking import Target
from ..job import NAME_PATTERN, Actor, DocumentStore, Job
from .evidence import Evidence, ReprojectionRecord, latest_evidence, load_evidence
from .reprojection import MaskSetRef

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

Verdict = Literal["pass", "fail", "cannot-evaluate"]
Measure = Literal[
    "refined-missing",
    "projection-missing-relative",
    "projection-missing",
    "agent-judgement",
    "not-evaluable",
]
GoalId = Annotated[str, Field(pattern=NAME_PATTERN.pattern)]

SCALE_OUT_OF_SCOPE = "dimensions need a scale reference, which is out of v1"
# Region metrics reported beside a completeness check; the mesh ones cover the whole mesh.
_REGION_METRICS = ("mesh_holes", "mesh_components", "mesh_largest_component_share")
_REGION_PREFIXES = ("dense_on_object_share", "sparse_on_object_share")
_WORST = 3


class GoalError(ValueError):
    """A goal or verdict cannot be recorded as given; the message says why."""


class PresenceGoal(BaseModel):
    model_config = _MODEL_CONFIG

    kind: Literal["presence"] = "presence"
    id: GoalId
    statement: str
    part: str
    target: Target = "object"


class CompletenessGoal(BaseModel):
    model_config = _MODEL_CONFIG

    kind: Literal["completeness"] = "completeness"
    id: GoalId
    statement: str
    part: str
    target: Target = "object"
    # Highest mean `missing` that passes, on refined masks only.
    max_missing: float | None = Field(default=None, ge=0, le=1)


class DimensionGoal(BaseModel):
    model_config = _MODEL_CONFIG

    kind: Literal["dimension"] = "dimension"
    id: GoalId
    statement: str
    quantity: str
    value: float | None = None
    unit: str | None = None


Goal = Annotated[PresenceGoal | CompletenessGoal | DimensionGoal, Field(discriminator="kind")]


class GoalSet(BaseModel):
    model_config = _MODEL_CONFIG

    version: PositiveInt
    goals: tuple[Goal, ...]
    # The user's own words the goals were made from.
    stated: str

    @model_validator(mode="after")
    def _unique(self) -> "GoalSet":
        ids = [g.id for g in self.goals]
        if len(set(ids)) != len(ids):
            raise ValueError(f"goal ids must be unique: {ids}")
        if not self.stated.strip():
            raise ValueError("record the user's words the goals came from")
        return self

    def goal(self, goal_id: str) -> Goal:
        for goal in self.goals:
            if goal.id == goal_id:
                return goal
        known = ", ".join(g.id for g in self.goals) or "none"
        raise GoalError(f"no goal {goal_id!r} in goal set {self.version}; goals: {known}")


GOAL_SETS = DocumentStore.versioned(
    kind="goal set",
    model=GoalSet,
    folder=lambda paths: paths.evidence_dir / "goals",
    action="goals.set",
)


def set_goals(
    job: Job, goals: Sequence[Goal], *, stated: str, actor: Actor = "agent", reason: str
) -> GoalSet:
    """Record the Job's goals, replacing any earlier set (kept as an older version)."""
    goals = tuple(goals)
    return GOAL_SETS.create_next(
        job,
        lambda v: GoalSet(version=v, goals=goals, stated=stated),
        actor=actor,
        reason=reason,
        details={"goals": [g.id for g in goals]},
    )


def current_goals(job: Job) -> GoalSet | None:
    return GOAL_SETS.latest(job)


# --- the completeness check -----------------------------------------------------------------


class CompletenessCheck(BaseModel):
    """What the server measured for a completeness goal; a suggestion, never the verdict."""

    model_config = _MODEL_CONFIG

    target: Target
    measure: Measure
    evidence: PositiveInt
    reprojection: str | None = None
    mask_set: MaskSetRef | None = None
    cameras: int = 0
    # Mean `missing` over the cameras compared.
    value: float | None = None
    worst: tuple[str, ...] = ()
    threshold: float | None = None
    baseline_experiment: PositiveInt | None = None
    baseline_evidence: PositiveInt | None = None
    baseline_reprojection: str | None = None
    baseline_value: float | None = None
    suggests: Literal["pass", "fail"] | None = None
    metrics: tuple[tuple[str, float], ...] = ()
    note: str


def _on_target(record: ReprojectionRecord, target: Target) -> bool:
    ref = record.report.mask_set
    return record.report.scored and ref is not None and ref.targets == (target,)


def _scored_on(evidence: Evidence, target: Target) -> list[ReprojectionRecord]:
    """Reprojections scored on this target alone, preferred first: refined, then latest."""
    records = [r for r in evidence.reprojections if _on_target(r, target)]
    records.reverse()
    records.sort(key=lambda r: r.report.mask_set.method != "refined")  # type: ignore[union-attr]
    return records


def _region_metrics(evidence: Evidence) -> tuple[tuple[str, float], ...]:
    return tuple(
        (name, value)
        for name, value in sorted(evidence.headline().items())
        if name in _REGION_METRICS or name.startswith(_REGION_PREFIXES)
    )


def _mean_missing(record: ReprojectionRecord, cameras: Sequence[str]) -> float | None:
    scores = record.report.scores
    return float(np.mean([scores[v].missing for v in cameras])) if cameras else None


def completeness_check(
    evidence: Evidence, goal: CompletenessGoal, baseline: Evidence | None = None
) -> CompletenessCheck:
    common = {
        "target": goal.target,
        "evidence": evidence.version,
        "metrics": _region_metrics(evidence),
    }
    candidates = _scored_on(evidence, goal.target)
    if not candidates:
        others = sorted(
            {str(r.report.mask_set.targets) for r in evidence.reprojections if r.report.mask_set}
        )
        why = f"only scored on targets {', '.join(others)}" if others else "no scored reprojection"
        return CompletenessCheck(
            **common,
            measure="not-evaluable",
            note=f"{why}; score a mask set on target {goal.target!r} alone to measure it",
        )
    record = candidates[0]
    ref = record.report.mask_set
    assert ref is not None
    scores = record.report.scores
    base = None
    if baseline is not None:
        base = next(
            (
                r
                for r in reversed(baseline.reprojections)
                if r.report.mask_set is not None
                and r.report.mask_set.digest == ref.digest
                and r.report.targets == record.report.targets
            ),
            None,
        )
    relative = ref.method == "projection" and base is not None
    shared = sorted(scores.keys() & base.report.scores.keys()) if base is not None else []
    # Only a relative comparison is restricted to the cameras both scored; an absolute threshold
    # uses every scored camera.
    cameras = shared if relative and shared else sorted(scores)
    worst = tuple(sorted(cameras, key=lambda v: -scores[v].missing)[:_WORST])
    found = {
        **common,
        "reprojection": record.id,
        "mask_set": ref,
        "cameras": len(cameras),
        "value": _mean_missing(record, cameras),
        "worst": worst,
    }
    if base is not None:
        assert baseline is not None
        found |= {
            "baseline_experiment": baseline.experiment,
            "baseline_evidence": baseline.version,
            "baseline_reprojection": base.id,
            "baseline_value": _mean_missing(base, shared),
        }
    if ref.method == "refined":
        if goal.max_missing is None:
            note = "refined masks; the goal sets no max_missing, so nothing is suggested"
            return CompletenessCheck(**found, measure="refined-missing", note=note)
        value = found["value"]
        assert value is not None
        return CompletenessCheck(
            **found,
            measure="refined-missing",
            threshold=goal.max_missing,
            suggests="pass" if value <= goal.max_missing else "fail",
            note=f"refined masks: mean missing {value:.3f} against max {goal.max_missing:.3f}",
        )
    ignored = "; max_missing is for refined masks and was not used" if goal.max_missing else ""
    floor = (
        "projection masks: missing has a floor from the box's empty corners and is only "
        "meaningful against another experiment on the same mask set"
    )
    if base is None:
        return CompletenessCheck(**found, measure="projection-missing", note=floor + ignored)
    if not shared:
        assert baseline is not None
        return CompletenessCheck(
            **found,
            measure="projection-missing",
            note=f"{floor}; experiment {baseline.experiment}'s reprojection on it has no scored "
            f"cameras in common, so nothing is compared{ignored}",
        )
    return CompletenessCheck(
        **found,
        measure="projection-missing-relative",
        note=f"projection masks: mean missing {found['value']:.3f} against "
        f"{found['baseline_value']:.3f} for experiment {baseline.experiment} (lower is more "
        f"complete; the level itself means nothing){ignored}",
    )


# --- checks before a verdict ----------------------------------------------------------------


class GoalCheck(BaseModel):
    """Where a goal stands for an experiment before the agent's verdict."""

    model_config = _MODEL_CONFIG

    goal: str
    kind: Literal["presence", "completeness", "dimension"]
    # Set only where the server can tell without the agent: dimensions.
    verdict: Verdict | None = None
    evidence: PositiveInt | None = None
    # Images in the bundle the agent can judge from.
    images: tuple[str, ...] = ()
    completeness: CompletenessCheck | None = None
    note: str


def _images_for(evidence: Evidence, target: Target) -> tuple[str, ...]:
    """Image items relevant to a target: reprojection sheets on other targets are left out."""
    off_target = {
        r.id
        for r in evidence.reprojections
        if r.report.mask_set is not None and target not in r.report.mask_set.targets
    }
    return tuple(s.item for s in evidence.sampled() if s.item not in off_target)


def goal_checks(job: Job, experiment: int, *, baseline: int | None = None) -> tuple[GoalCheck, ...]:
    """Every current goal against the experiment's latest evidence."""
    goals = current_goals(job)
    if goals is None:
        return ()
    evidence = latest_evidence(job, experiment)
    base = None if baseline is None else latest_evidence(job, baseline)
    if baseline is not None and base is None:
        raise GoalError(f"baseline experiment {baseline} has no evidence yet")
    checks = []
    for goal in goals.goals:
        if isinstance(goal, DimensionGoal):
            checks.append(
                GoalCheck(
                    goal=goal.id, kind=goal.kind, verdict="cannot-evaluate", note=SCALE_OUT_OF_SCOPE
                )
            )
            continue
        if evidence is None:
            checks.append(
                GoalCheck(goal=goal.id, kind=goal.kind, note="no evidence yet; collect it first")
            )
            continue
        images = _images_for(evidence, goal.target)
        completeness = None
        if isinstance(goal, CompletenessGoal):
            completeness = completeness_check(evidence, goal, base)
            note = completeness.note
        elif images:
            note = f"judge the presence of {goal.part} from {', '.join(images)}"
        else:
            note = "no images yet: request tier 2 (views) or 3 (reprojection, close-ups)"
        checks.append(
            GoalCheck(
                goal=goal.id,
                kind=goal.kind,
                evidence=evidence.version,
                images=images,
                completeness=completeness,
                note=note,
            )
        )
    return tuple(checks)


# --- verdicts -------------------------------------------------------------------------------


class GoalVerdict(BaseModel):
    model_config = _MODEL_CONFIG

    version: PositiveInt
    goal_set: PositiveInt
    goal: str
    kind: Literal["presence", "completeness", "dimension"]
    experiment: PositiveInt
    verdict: Verdict
    actor: Actor
    basis: str
    evidence: PositiveInt | None = None
    items: tuple[str, ...] = ()
    # The target the goal was evaluated on; None for a dimension.
    target: Target | None = None
    measure: Measure
    check: CompletenessCheck | None = None

    @model_validator(mode="after")
    def _cited(self) -> "GoalVerdict":
        if self.verdict != "cannot-evaluate" and (self.evidence is None or not self.items):
            raise ValueError("a pass or fail cites items of an evidence bundle")
        if self.kind == "dimension" and self.verdict != "cannot-evaluate":
            raise ValueError(SCALE_OUT_OF_SCOPE)
        return self


GOAL_VERDICTS = DocumentStore.versioned(
    kind="goal verdict",
    model=GoalVerdict,
    folder=lambda paths: paths.evidence_dir / "goal-verdicts",
    action="goal.verdict",
)


def _check_items(evidence: Evidence, goal: Goal, items: tuple[str, ...], verdict: Verdict) -> None:
    unknown = sorted(set(items) - evidence.items)
    if unknown:
        raise GoalError(
            f"evidence {evidence.version} has no items {unknown}; it has {sorted(evidence.items)}"
        )
    assert not isinstance(goal, DimensionGoal)
    for item in items:
        record = next((r for r in evidence.reprojections if r.id == item), None)
        ref = None if record is None else record.report.mask_set
        if ref is not None and goal.target not in ref.targets:
            raise GoalError(
                f"{item} was scored on targets {ref.targets}, not the goal's {goal.target!r}"
            )
    judged = verdict != "cannot-evaluate"
    if judged and isinstance(goal, PresenceGoal) and not set(items) & evidence.image_items:
        raise GoalError(
            "a presence verdict is judged from images: cite a render, reprojection sheet or "
            "close-up (request tier 2 or 3 first)"
        )


def record_goal_verdict(
    job: Job,
    goal_id: str,
    experiment: int,
    verdict: Verdict,
    *,
    basis: str,
    items: Sequence[str] = (),
    evidence: int | None = None,
    baseline: int | None = None,
    actor: Actor = "agent",
    reason: str = "",
) -> GoalVerdict:
    """Record a verdict on a current goal for an experiment.

    `evidence` defaults to the experiment's latest bundle; a completeness verdict stores the
    server's check on that bundle, against `baseline`'s bundle as it stood then (its newest no
    later than the cited one).
    """
    if not basis.strip():
        raise GoalError("say what the verdict rests on (basis)")
    with job.locked():
        job.check_current()
        return _record_verdict(
            job,
            goal_id,
            experiment,
            verdict,
            basis,
            tuple(items),
            evidence,
            baseline,
            actor,
            reason,
        )


def _record_verdict(
    job: Job,
    goal_id: str,
    experiment: int,
    verdict: Verdict,
    basis: str,
    items: tuple[str, ...],
    evidence: int | None,
    baseline: int | None,
    actor: Actor,
    reason: str,
) -> GoalVerdict:
    goals = current_goals(job)
    if goals is None:
        raise GoalError("the Job has no goals; record them with set_goals first")
    goal = goals.goal(goal_id)
    if isinstance(goal, DimensionGoal):
        if verdict != "cannot-evaluate":
            raise GoalError(f"goal {goal_id!r}: {SCALE_OUT_OF_SCOPE}; it is cannot-evaluate")
        document = {"target": None, "measure": "not-evaluable", "check": None, "evidence": None}
    else:
        if verdict != "cannot-evaluate" and not items:
            raise GoalError("a pass or fail cites the evidence items it rests on")
        bundle = load_evidence(job, evidence) if evidence else latest_evidence(job, experiment)
        if bundle is not None and bundle.experiment != experiment:
            raise GoalError(f"evidence {evidence} is of experiment {bundle.experiment}")
        if bundle is None and verdict != "cannot-evaluate":
            raise GoalError(f"experiment {experiment} has no evidence to judge goal {goal_id!r}")
        if bundle is not None:
            _check_items(bundle, goal, items, verdict)
        check = None
        measure: Measure = "agent-judgement"
        if isinstance(goal, CompletenessGoal) and bundle is not None:
            base = None
            if baseline is not None:
                base = latest_evidence(job, baseline, as_of=bundle.version)
                if base is None:
                    raise GoalError(
                        f"baseline experiment {baseline} had no evidence when bundle "
                        f"{bundle.version} was recorded"
                    )
            check = completeness_check(bundle, goal, base)
            if check.value is not None:
                measure = check.measure
        document = {
            "target": goal.target,
            "measure": measure,
            "check": check,
            "evidence": None if bundle is None else bundle.version,
        }
    return GOAL_VERDICTS.record_next(
        job,
        lambda v: GoalVerdict(
            version=v,
            goal_set=goals.version,
            goal=goal_id,
            kind=goal.kind,
            experiment=experiment,
            verdict=verdict,
            actor=actor,
            basis=basis,
            items=items,
            **document,
        ),
        actor=actor,
        reason=reason or f"goal {goal_id!r}: {verdict} for experiment {experiment}",
        details={
            "goal": goal_id,
            "goal_set": goals.version,
            "experiment": experiment,
            "verdict": verdict,
        },
    )


def goal_verdicts(job: Job, experiment: int) -> dict[str, GoalVerdict]:
    """The latest verdict per goal of the current goal set for an experiment.

    A latest verdict that no longer loads raises rather than giving way to an older one.
    """
    goals = current_goals(job)
    if goals is None:
        return {}
    recorded = GOAL_VERDICTS.recorded(job)
    latest: dict[str, int] = {}
    for entry in job.ledger.entries():
        details = entry.details
        version = details.get("version")
        if (
            entry.action == GOAL_VERDICTS.action
            and type(version) is int
            and version in recorded
            and details.get("experiment") == experiment
            and details.get("goal_set") == goals.version
        ):
            latest[details.get("goal")] = max(version, latest.get(details.get("goal"), 0))
    verdicts = {goal: GOAL_VERDICTS.load(job, v) for goal, v in latest.items()}
    for goal, verdict in verdicts.items():
        if (verdict.goal, verdict.experiment, verdict.goal_set) != (
            goal,
            experiment,
            goals.version,
        ):
            raise ValueError(f"goal verdict {verdict.version} disagrees with its ledger entry")
    return verdicts


__all__ = [
    "GOAL_SETS",
    "GOAL_VERDICTS",
    "SCALE_OUT_OF_SCOPE",
    "CompletenessCheck",
    "CompletenessGoal",
    "DimensionGoal",
    "Goal",
    "GoalCheck",
    "GoalError",
    "GoalSet",
    "GoalVerdict",
    "Measure",
    "PresenceGoal",
    "Verdict",
    "completeness_check",
    "current_goals",
    "goal_checks",
    "goal_verdicts",
    "record_goal_verdict",
    "set_goals",
]
