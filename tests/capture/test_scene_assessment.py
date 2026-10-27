from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import pytest
from pydantic import ValidationError
from synthetic import MAIN_LENS, ImageFactory

from reconstruct_anything import traits as traits_module
from reconstruct_anything.capture import (
    Finding,
    InspectionReport,
    RecordedInspection,
    SceneAssessment,
    SceneAssessmentInput,
    Severity,
    TraitClaim,
    check_citations,
    inspect_capture,
    latest_scene_assessment,
    list_scene_assessments,
    load_image_set,
    load_scene_assessment,
    record_inspection,
    record_scene_assessment,
)
from reconstruct_anything.job import Job
from reconstruct_anything.traits import SCENE_TRAITS

RECORDED_AT = datetime(2026, 1, 1, tzinfo=UTC)
IMAGES = ("IMG_0001.jpg", "IMG_0002.jpg", "IMG_0003.jpg")


def _finding(finding_id: str) -> Finding:
    return Finding(id=finding_id, severity=Severity.WARNING, summary=f"{finding_id} seen")


@pytest.fixture
def report(capture_dir: Path, make_image: ImageFactory) -> InspectionReport:
    for n, name in enumerate(IMAGES):
        make_image(name, seed=10 + n, lens=MAIN_LENS, taken=n)
    report = inspect_capture(load_image_set(capture_dir))
    return report.model_copy(update={"findings": (_finding("blur"), _finding("lens-switch"))})


@pytest.fixture
def job(make_job: Callable[..., Job], report: InspectionReport) -> Job:
    job = make_job()
    record_inspection(job, report)
    return job


def _claim(trait: str = "reflective", **kwargs) -> TraitClaim:
    fields = {
        "trait": trait,
        "confidence": "medium",
        "rationale": "highlights move between frames",
        "images": ("IMG_0002.jpg",),
        **kwargs,
    }
    return TraitClaim(**fields)


def test_unknown_trait_is_rejected_with_the_valid_list() -> None:
    with pytest.raises(ValidationError, match="unknown scene trait 'shiny'") as error:
        SceneAssessmentInput(traits=(_claim("shiny"),))
    assert "thin-structures" in str(error.value)
    assert "textured-background" in str(error.value)


def test_trait_must_cite_something() -> None:
    with pytest.raises(ValidationError, match="at least one finding or image"):
        _claim(images=(), findings=())


def test_finding_citation_alone_is_enough() -> None:
    assert _claim(images=(), findings=("blur",)).findings == ("blur",)


@pytest.mark.parametrize(
    "kwargs",
    [{"rationale": "  "}, {"confidence": "certain"}, {"surprise": 1}],
    ids=["blank-rationale", "bad-confidence", "extra-field"],
)
def test_claim_fields_are_validated(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        _claim(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"images": ("IMG_0001.jpg", "IMG_0001.jpg")}, {"findings": ("blur", "blur")}],
    ids=["images", "findings"],
)
def test_claim_rejects_repeated_citations(kwargs: dict) -> None:
    with pytest.raises(ValidationError, match="cited more than once"):
        _claim(**kwargs)


def test_retired_trait_keeps_old_assessments_readable(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = record_scene_assessment(
        job, SceneAssessmentInput(traits=(_claim("reflective"),)), reason="r"
    )
    monkeypatch.setattr(
        traits_module,
        "SCENE_TRAITS",
        MappingProxyType({k: v for k, v in SCENE_TRAITS.items() if k != "reflective"}),
    )

    assert load_scene_assessment(job, 1) == recorded
    assert latest_scene_assessment(job) == recorded
    assert list_scene_assessments(job).problems == {}
    with pytest.raises(ValidationError, match="unknown scene trait 'reflective'"):
        SceneAssessmentInput(traits=(_claim("reflective"),))


def test_duplicate_traits_are_rejected() -> None:
    with pytest.raises(ValidationError, match="more than once: \\['reflective'\\]"):
        SceneAssessmentInput(traits=(_claim(), _claim(confidence="high")))


def test_doubts_must_not_be_blank() -> None:
    with pytest.raises(ValidationError, match="doubt"):
        SceneAssessmentInput(traits=(_claim(),), doubts=("is the base glass?", " "))


def test_record_validates_and_stores_the_assessment(job: Job) -> None:
    assessment = record_scene_assessment(
        job,
        SceneAssessmentInput(
            traits=(_claim(), _claim("thin-structures", findings=("blur",), images=())),
            doubts=("is the base glass?",),
            summary="shiny chair",
        ),
        reason="contact sheet shows glare",
    )

    assert assessment.version == 1
    assert assessment.inspection_version == 1
    assert assessment.created_at is not None
    assert (job.paths.scene_assessments_dir / "1.json").is_file()
    entry = job.ledger.entries()[-1]
    assert (entry.actor, entry.action, entry.reason) == (
        "agent",
        "scene_assessment.recorded",
        "contact sheet shows glare",
    )
    assert entry.details["traits"] == {"reflective": "medium", "thin-structures": "medium"}
    assert entry.details["inspection_version"] == 1


def test_reason_is_required(job: Job) -> None:
    with pytest.raises(ValueError, match="reason"):
        record_scene_assessment(job, SceneAssessmentInput(traits=(_claim(),)), reason=" ")
    assert latest_scene_assessment(job) is None


def test_unknown_finding_ids_name_what_exists(job: Job) -> None:
    claim = _claim(findings=("glare", "blur"))

    with pytest.raises(ValueError, match="unknown findings \\['glare'\\]") as error:
        record_scene_assessment(job, SceneAssessmentInput(traits=(claim,)), reason="r")
    assert "blur, lens-switch" in str(error.value)
    assert not job.paths.scene_assessments_dir.exists()


def test_unknown_image_ids_suggest_close_matches(job: Job) -> None:
    claim = _claim(images=("IMG_002.jpg",))

    with pytest.raises(ValueError, match="'IMG_002.jpg'") as error:
        record_scene_assessment(job, SceneAssessmentInput(traits=(claim,)), reason="r")
    assert "3 images" in str(error.value)
    assert "did you mean 'IMG_0002.jpg'" in str(error.value)


def test_image_errors_stay_brief_for_large_sets(report: InspectionReport) -> None:
    template = report.image_set.images[0]
    many = tuple(template.model_copy(update={"id": f"IMG_{n:04d}.jpg"}) for n in range(300))
    big = report.model_copy(
        update={"image_set": report.image_set.model_copy(update={"images": many})}
    )
    inspection = RecordedInspection(version=1, created_at=RECORDED_AT, report=big)

    with pytest.raises(ValueError) as error:
        check_citations(
            SceneAssessmentInput(traits=(_claim(images=("IMG_9999.jpg",)),)), inspection
        )

    message = str(error.value)
    assert "300 images" in message
    assert message.count("IMG_") < 10


def test_every_bad_citation_is_reported_at_once(job: Job) -> None:
    traits = (
        _claim(findings=("glare",)),
        _claim("low-light", images=("nope.jpg",)),
    )

    with pytest.raises(ValueError) as error:
        record_scene_assessment(job, SceneAssessmentInput(traits=traits), reason="r")
    assert "reflective" in str(error.value) and "glare" in str(error.value)
    assert "low-light" in str(error.value) and "nope.jpg" in str(error.value)


def test_citations_are_checked_against_the_named_inspection(
    job: Job, report: InspectionReport
) -> None:
    record_inspection(job, report.model_copy(update={"findings": (_finding("exposure-spread"),)}))
    old = SceneAssessmentInput(inspection_version=1, traits=(_claim(findings=("blur",)),))
    new = SceneAssessmentInput(traits=(_claim(findings=("blur",)),))

    assert record_scene_assessment(job, old, reason="r").inspection_version == 1
    with pytest.raises(ValueError, match="inspection 2"):
        record_scene_assessment(job, new, reason="r")


def test_unknown_inspection_version_is_refused(job: Job) -> None:
    claim = _claim()

    with pytest.raises(KeyError, match="no recorded inspection 5"):
        record_scene_assessment(
            job, SceneAssessmentInput(inspection_version=5, traits=(claim,)), reason="r"
        )


def test_assessment_needs_a_recorded_inspection(make_job: Callable[..., Job]) -> None:
    with pytest.raises(ValueError, match="record an inspection first"):
        record_scene_assessment(make_job(), SceneAssessmentInput(traits=(_claim(),)), reason="r")


def test_assessments_are_versioned_and_earlier_ones_stay_readable(job: Job, tmp_path: Path) -> None:
    first = record_scene_assessment(
        job, SceneAssessmentInput(traits=(_claim(confidence="low"),)), reason="first look"
    )
    first_bytes = (job.paths.scene_assessments_dir / "1.json").read_bytes()
    second = record_scene_assessment(
        job,
        SceneAssessmentInput(traits=(_claim(confidence="high"),), doubts=("base?",)),
        reason="after the sample",
    )

    reopened = Job.open(tmp_path / "jobs", job.id)
    assert (first.version, second.version) == (1, 2)
    assert latest_scene_assessment(reopened) == second
    assert load_scene_assessment(reopened, 1) == first
    assert (job.paths.scene_assessments_dir / "1.json").read_bytes() == first_bytes
    listing = list_scene_assessments(reopened)
    assert listing.assessments == (first, second)
    assert listing.problems == {}


def test_assessment_is_immutable(job: Job) -> None:
    assessment = record_scene_assessment(job, SceneAssessmentInput(traits=(_claim(),)), reason="r")

    with pytest.raises(ValidationError):
        assessment.version = 9  # type: ignore[misc]


def test_tampered_assessment_is_reported_in_the_listing(job: Job) -> None:
    record_scene_assessment(job, SceneAssessmentInput(traits=(_claim(),)), reason="r")
    second = record_scene_assessment(job, SceneAssessmentInput(traits=(_claim(),)), reason="r")
    path = job.paths.scene_assessments_dir / "1.json"
    path.write_bytes(path.read_bytes().replace(b"medium", b"high"))

    listing = list_scene_assessments(job)

    assert listing.assessments == (second,)
    assert "changed since it was recorded" in listing.problems[1]
    with pytest.raises(ValueError, match="changed since it was recorded"):
        load_scene_assessment(job, 1)


def test_stored_assessment_holds_its_trait_vocabulary_ids(job: Job) -> None:
    assessment = record_scene_assessment(job, SceneAssessmentInput(traits=(_claim(),)), reason="r")

    assert isinstance(assessment, SceneAssessment)
    assert SceneAssessment.model_validate_json(assessment.model_dump_json()) == assessment


def test_malformed_ledger_entry_is_listed_as_a_problem(job: Job) -> None:
    good = record_scene_assessment(job, SceneAssessmentInput(traits=(_claim(),)), reason="r")
    job.log_event("agent", "scene_assessment.recorded", "hand-written", {"version": "x"})

    listing = list_scene_assessments(job)

    assert listing.assessments == (good,)
    assert set(listing.problems) == {f"ledger entry {len(job.ledger.entries())}"}
