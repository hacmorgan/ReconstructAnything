from pathlib import Path

import pytest
from lineage import make_job, metrics, propose, sample
from pydantic import ValidationError

from reconstruct_anything.evaluation.evidence import (
    attach_image,
    attach_reprojection,
    collect_evidence,
    latest_evidence,
)
from reconstruct_anything.evaluation.goals import (
    GOAL_VERDICTS,
    SCALE_OUT_OF_SCOPE,
    CompletenessGoal,
    DimensionGoal,
    GoalError,
    PresenceGoal,
    completeness_check,
    current_goals,
    goal_checks,
    goal_verdicts,
    record_goal_verdict,
    set_goals,
)
from reconstruct_anything.evaluation.object_frame import SfmIdentity
from reconstruct_anything.evaluation.reprojection import (
    CameraScore,
    MaskSetRef,
    Reprojection,
    ReprojectionParams,
    SamplePick,
    SilhouetteScore,
)
from reconstruct_anything.job import Job

SFM = SfmIdentity(node=None, sha256="a" * 64)

LEGS = PresenceGoal(id="legs", statement="legs and casters present", part="legs")
KEYS = CompletenessGoal(id="keys", statement="no holes in the keys", part="keys", max_missing=0.1)
SIZE = DimensionGoal(id="length", statement="1.2 m long", quantity="length", value=1.2, unit="m")
NEIGHBOUR_KEYS = CompletenessGoal(
    id="xylophone-keys", statement="xylophone keys complete", part="keys", target=1
)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    job = make_job(tmp_path)
    set_goals(job, (LEGS, KEYS, SIZE, NEIGHBOUR_KEYS), stated="legs, keys, 1.2 m", reason="user")
    return job


def _reprojection(
    missing: dict[str, float],
    *,
    method: str = "refined",
    targets: tuple = ("object",),
    digest: str = "d" * 64,
    sampled: Job | None = None,
) -> Reprojection:
    report = Reprojection(
        sfm=SFM,
        mask_set=MaskSetRef(
            version=1,
            name="masks",
            digest=digest,
            method=method,
            frame_version=1,
            targets=targets,
        ),
        targets=tuple("object" if t == "object" else f"neighbour {t}" for t in targets),
        scored=True,
        note="scored",
        params=ReprojectionParams(),
        cameras=tuple(
            CameraScore(
                view_id=v,
                image=None,
                model_share=0.2,
                score=SilhouetteScore(
                    agreement=1 - m, missing=m, extra=0.0, mask_share=0.2, model_share=0.2
                ),
            )
            for v, m in missing.items()
        ),
        picks=(SamplePick(view_id=next(iter(missing)), reason="spread"),),
    )
    if sampled is not None:
        report = report.model_copy(update={"sample": sample(sampled, "reprojection")})
    return report


def _experiment(job: Job, parent: int | None = None, **kwargs) -> int:
    experiment = propose(job, parent=parent, **kwargs)
    collect_evidence(job, experiment, metrics=metrics(experiment), sfm=SFM, reason="numbers")
    return experiment


def test_goals_are_recorded_with_the_users_words_and_replaced_by_version(job: Job) -> None:
    goals = current_goals(job)

    assert goals is not None and goals.version == 1 and goals.stated == "legs, keys, 1.2 m"
    assert goals.goal("legs") == LEGS
    with pytest.raises(GoalError, match="no goal 'wheels'"):
        goals.goal("wheels")
    with pytest.raises(ValidationError, match="unique"):
        set_goals(job, (LEGS, LEGS), stated="x", reason="r")
    assert set_goals(job, (LEGS,), stated="only legs", reason="r").version == 2


def test_dimensions_are_cannot_evaluate_always(job: Job) -> None:
    experiment = _experiment(job)

    check = next(c for c in goal_checks(job, experiment) if c.goal == "length")
    verdict = record_goal_verdict(
        job, "length", experiment, "cannot-evaluate", basis="no scale in v1"
    )

    assert (check.verdict, check.note) == ("cannot-evaluate", SCALE_OUT_OF_SCOPE)
    assert (verdict.verdict, verdict.measure, verdict.target) == (
        "cannot-evaluate",
        "not-evaluable",
        None,
    )
    with pytest.raises(GoalError, match="scale reference"):
        record_goal_verdict(job, "length", experiment, "pass", basis="looks right")


def test_presence_is_judged_from_cited_images(job: Job) -> None:
    experiment = _experiment(job)

    (check,) = (c for c in goal_checks(job, experiment) if c.goal == "legs")
    assert check.verdict is None and check.images == () and "request tier 2" in check.note
    with pytest.raises(GoalError, match="judged from images"):
        record_goal_verdict(job, "legs", experiment, "pass", basis="metrics", items=("metrics",))
    with pytest.raises(GoalError, match="cites the evidence items"):
        record_goal_verdict(job, "legs", experiment, "fail", basis="no images")

    evidence = attach_image(
        job,
        experiment,
        sample(job),
        kind="close-up",
        selection="legs, from the front",
        reason="look at the legs",
    )
    (check,) = (c for c in goal_checks(job, experiment) if c.goal == "legs")
    verdict = record_goal_verdict(
        job, "legs", experiment, "pass", basis="all four legs visible", items=("image-1",)
    )

    assert check.images == ("image-1",)
    assert (verdict.evidence, verdict.items, verdict.target) == (
        evidence.version,
        ("image-1",),
        "object",
    )
    assert verdict.measure == "agent-judgement"
    assert goal_verdicts(job, experiment)["legs"] == verdict
    with pytest.raises(GoalError, match="no items"):
        record_goal_verdict(job, "legs", experiment, "pass", basis="b", items=("render-9",))


def test_refined_masks_give_a_thresholded_suggestion_and_the_measure_is_stored(job: Job) -> None:
    experiment = _experiment(job)
    attach_reprojection(job, experiment, _reprojection({"0": 0.05, "1": 0.25}), reason="r")

    (check,) = (c.completeness for c in goal_checks(job, experiment) if c.goal == "keys")
    verdict = record_goal_verdict(
        job, "keys", experiment, "fail", basis="keys 3-5 missing", items=("reprojection-1",)
    )

    assert check is not None and check.measure == "refined-missing"
    assert check.value == pytest.approx(0.15) and check.threshold == 0.1
    assert check.suggests == "fail" and check.worst == ("1", "0")
    assert ("mesh_holes", 3.0) in check.metrics
    assert verdict.measure == "refined-missing" and verdict.check == check
    assert verdict.target == "object"


def test_projection_missing_is_never_thresholded_only_compared(job: Job) -> None:
    root = _experiment(job)
    a = _experiment(job, parent=root, stage="S2", features=9)
    b = _experiment(job, parent=root, stage="S2", features=8)
    attach_reprojection(
        job, a, _reprojection({"0": 0.4, "1": 0.4, "2": 0.4}, method="projection"), reason="r"
    )
    attach_reprojection(
        job, b, _reprojection({"0": 0.3, "1": 0.35, "9": 0.0}, method="projection"), reason="r"
    )
    evidence_b = attach_image(job, b, sample(job), kind="close-up", selection="keys", reason="look")

    alone = completeness_check(evidence_b, KEYS)
    (relative,) = (c.completeness for c in goal_checks(job, b, baseline=a) if c.goal == "keys")
    verdict = record_goal_verdict(
        job,
        "keys",
        b,
        "pass",
        basis="fewer keys missing than a and none visible in the close-up",
        items=("reprojection-1", "image-1"),
        baseline=a,
    )

    assert alone.measure == "projection-missing" and alone.suggests is None
    assert alone.threshold is None and "not used" in alone.note
    assert relative is not None and relative.measure == "projection-missing-relative"
    assert relative.cameras == 2 and relative.suggests is None
    assert relative.value == pytest.approx(0.325) and relative.baseline_value == pytest.approx(0.4)
    assert relative.baseline_experiment == a
    assert verdict.measure == "projection-missing-relative"
    assert verdict.check is not None and verdict.check.baseline_experiment == a


def test_completeness_uses_only_reprojections_on_the_goals_target(job: Job) -> None:
    experiment = _experiment(job)
    attach_reprojection(
        job, experiment, _reprojection({"0": 0.1}, targets=("object", 1)), reason="both"
    )
    attach_reprojection(
        job,
        experiment,
        _reprojection({"0": 0.02}, targets=("object",), sampled=job),
        reason="object",
    )

    checks = {c.goal: c for c in goal_checks(job, experiment)}

    keys = checks["keys"].completeness
    assert keys is not None and keys.reprojection == "reprojection-2"
    assert keys.suggests == "pass"
    neighbour = checks["xylophone-keys"].completeness
    assert neighbour is not None and neighbour.measure == "not-evaluable"
    assert "only scored on targets" in neighbour.note
    # A sheet scored on the object alone is no image of the neighbour.
    assert checks["xylophone-keys"].images == ()
    with pytest.raises(GoalError, match="not the goal's 1"):
        record_goal_verdict(
            job, "xylophone-keys", experiment, "pass", basis="b", items=("reprojection-2",)
        )
    verdict = record_goal_verdict(
        job, "xylophone-keys", experiment, "cannot-evaluate", basis="no masks on the xylophone"
    )
    assert verdict.target == 1 and verdict.measure == "agent-judgement"


def test_verdicts_cite_a_stable_bundle_version(job: Job) -> None:
    experiment = _experiment(job)
    attach_reprojection(job, experiment, _reprojection({"0": 0.05}), reason="r")
    first = record_goal_verdict(
        job, "keys", experiment, "pass", basis="b", items=("reprojection-1",)
    )
    collect_evidence(job, experiment, metrics=metrics(experiment, holes=9), sfm=SFM, reason="r")

    second = record_goal_verdict(
        job,
        "keys",
        experiment,
        "pass",
        basis="b",
        items=("reprojection-1",),
        evidence=first.evidence,
    )

    assert second.evidence == first.evidence and second.check == first.check
    assert goal_verdicts(job, experiment)["keys"] == second
    other = _experiment(job, features=5)
    with pytest.raises(GoalError, match=f"is of experiment {experiment}"):
        record_goal_verdict(
            job, "keys", other, "pass", basis="b", items=("metrics",), evidence=first.evidence
        )


# --- review fixes ---------------------------------------------------------------------------


def test_a_baseline_with_no_shared_cameras_gives_no_relative_suggestion(job: Job) -> None:
    a, b = _experiment(job), _experiment(job, features=9)
    attach_reprojection(job, a, _reprojection({"7": 0.4}, method="projection"), reason="r")
    attach_reprojection(job, b, _reprojection({"0": 0.3}, method="projection"), reason="r")

    (check,) = (c.completeness for c in goal_checks(job, b, baseline=a) if c.goal == "keys")

    assert check is not None and check.measure == "projection-missing"
    assert check.value == pytest.approx(0.3) and check.suggests is None
    assert check.baseline_value is None and "no scored cameras" in check.note


def test_a_baseline_does_not_shrink_the_cameras_of_a_refined_threshold(job: Job) -> None:
    a, b = _experiment(job), _experiment(job, features=9)
    attach_reprojection(job, a, _reprojection({"0": 0.0}), reason="r")
    attach_reprojection(job, b, _reprojection({"0": 0.0, "1": 0.5}), reason="r")
    attach_reprojection(job, a, _reprojection({"9": 0.0}, digest="f" * 64), reason="other")

    (check,) = (c.completeness for c in goal_checks(job, b, baseline=a) if c.goal == "keys")
    alone = completeness_check(latest_evidence(job, b), KEYS, None)

    assert check is not None and check.cameras == 2
    assert check.value == pytest.approx(0.25) and check.suggests == "fail"
    assert check.value == alone.value
    # A baseline with no shared cameras on the mask set still leaves the threshold alone.
    disjoint = completeness_check(
        latest_evidence(job, b),
        KEYS,
        latest_evidence(job, a).model_copy(
            update={"reprojections": latest_evidence(job, a).reprojections[1:]}
        ),
    )
    assert disjoint.suggests == "fail"


def test_a_corrupt_newest_verdict_is_not_hidden_behind_an_older_one(job: Job) -> None:
    experiment = _experiment(job)
    attach_reprojection(job, experiment, _reprojection({"0": 0.05}), reason="r")
    record_goal_verdict(job, "keys", experiment, "pass", basis="b", items=("reprojection-1",))
    newest = record_goal_verdict(
        job, "keys", experiment, "fail", basis="b", items=("reprojection-1",)
    )
    GOAL_VERDICTS.file(job, newest.version).write_text("{}")

    with pytest.raises(ValueError, match="changed since it was recorded"):
        goal_verdicts(job, experiment)


def test_an_explicit_older_bundle_is_checked_against_the_baseline_as_it_was(job: Job) -> None:
    a, b = _experiment(job), _experiment(job, features=9)
    attach_reprojection(job, a, _reprojection({"0": 0.4}, method="projection"), reason="r")
    cited = attach_reprojection(job, b, _reprojection({"0": 0.3}, method="projection"), reason="r")
    collect_evidence(job, a, metrics=metrics(a), sfm=SFM, reason="later")
    attach_reprojection(job, a, _reprojection({"0": 0.1}, method="projection"), reason="later")

    verdict = record_goal_verdict(
        job,
        "keys",
        b,
        "pass",
        basis="b",
        items=("reprojection-1",),
        evidence=cited.version,
        baseline=a,
    )

    assert verdict.check is not None and verdict.check.baseline_value == pytest.approx(0.4)
    assert verdict.check.baseline_evidence < cited.version
