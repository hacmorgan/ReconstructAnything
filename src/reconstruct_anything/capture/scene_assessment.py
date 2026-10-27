"""Scene Assessment: the agent's judgement of what the scene contains, with its evidence.

Each trait comes from the shared vocabulary (`reconstruct_anything.traits`) and cites findings
and images of one recorded inspection, which are checked to exist before the assessment is
stored. Assessments are versioned recorded documents: the latest is current, and earlier
versions stay readable and unchanged.
"""

import difflib
from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, PositiveInt, field_validator, model_validator

from ..job import DocumentStore, Job
from ..traits import trait_description
from .inspections import RecordedInspection, latest_inspection, load_inspection

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
_CLOSE_MATCHES = 3

Confidence = Literal["low", "medium", "high"]


class TraitClaim(BaseModel):
    """One trait the agent claims. The trait id is checked against the vocabulary only when an
    assessment is written, so retiring a trait never makes recorded assessments unreadable."""

    model_config = _MODEL_CONFIG

    trait: str
    confidence: Confidence
    rationale: str
    findings: tuple[str, ...] = ()
    images: tuple[str, ...] = ()

    @field_validator("rationale")
    @classmethod
    def _rationale_given(cls, rationale: str) -> str:
        if not rationale.strip():
            raise ValueError("a trait claim needs a non-blank rationale")
        return rationale

    @model_validator(mode="after")
    def _cites_evidence(self) -> Self:
        if not self.findings and not self.images:
            raise ValueError(f"trait {self.trait!r} must cite at least one finding or image")
        for label, ids in (("findings", self.findings), ("images", self.images)):
            repeated = sorted(i for i, n in Counter(ids).items() if n > 1)
            if repeated:
                raise ValueError(f"trait {self.trait!r} {label} cited more than once: {repeated}")
        return self


class _AssessmentBody(BaseModel):
    model_config = _MODEL_CONFIG

    traits: tuple[TraitClaim, ...] = ()
    # Open questions the agent could not settle from the evidence it has.
    doubts: tuple[str, ...] = ()
    summary: str | None = None

    @field_validator("doubts")
    @classmethod
    def _doubts_not_blank(cls, doubts: tuple[str, ...]) -> tuple[str, ...]:
        if any(not d.strip() for d in doubts):
            raise ValueError("a doubt must be a non-blank question")
        return doubts

    @model_validator(mode="after")
    def _one_claim_per_trait(self) -> Self:
        repeated = sorted(t for t, n in Counter(c.trait for c in self.traits).items() if n > 1)
        if repeated:
            raise ValueError(f"traits claimed more than once: {repeated}")
        return self


class SceneAssessmentInput(_AssessmentBody):
    """What the agent writes; `inspection_version=None` means the latest inspection."""

    inspection_version: PositiveInt | None = None

    @model_validator(mode="after")
    def _known_traits(self) -> Self:
        for claim in self.traits:
            trait_description(claim.trait)
        return self


class SceneAssessment(_AssessmentBody):
    """A recorded assessment; immutable, so record a new version rather than editing one."""

    version: PositiveInt
    created_at: datetime
    inspection_version: PositiveInt


class SceneAssessmentListing(BaseModel):
    model_config = _MODEL_CONFIG

    assessments: tuple[SceneAssessment, ...]
    # Recorded versions that could not be loaded, or "ledger entry <seq>" for an entry with no
    # valid version: -> what is wrong.
    problems: dict[int | str, str] = {}


SCENE_ASSESSMENTS = DocumentStore.versioned(
    kind="scene assessment",
    model=SceneAssessment,
    folder=lambda paths: paths.scene_assessments_dir,
    action="scene_assessment.recorded",
)


def check_citations(assessment: SceneAssessmentInput, inspection: RecordedInspection) -> None:
    """Raise ValueError naming every cited finding or image the inspection does not have."""
    report = inspection.report
    finding_ids = [f.id for f in report.findings]
    image_ids = [f.id for f in report.image_set.images]
    known_findings, known_images = set(finding_ids), set(image_ids)
    errors: list[str] = []
    for claim in assessment.traits:
        bad_findings = [f for f in claim.findings if f not in known_findings]
        if bad_findings:
            errors.append(
                f"trait {claim.trait!r} cites unknown findings {bad_findings}; "
                f"inspection {inspection.version} has: {', '.join(finding_ids) or 'none'}"
            )
        bad_images = [i for i in claim.images if i not in known_images]
        if bad_images:
            errors.append(
                f"trait {claim.trait!r} cites images not in inspection {inspection.version}'s "
                f"image set ({len(image_ids)} images): {_with_suggestions(bad_images, image_ids)}"
            )
    if errors:
        raise ValueError(
            "scene assessment cites evidence the job does not have:\n- " + "\n- ".join(errors)
        )


def _with_suggestions(bad: Iterable[str], known: list[str]) -> str:
    described = []
    for image_id in bad:
        close = difflib.get_close_matches(image_id, known, n=_CLOSE_MATCHES)
        hint = f" (did you mean {', '.join(repr(c) for c in close)}?)" if close else ""
        described.append(f"{image_id!r}{hint}")
    return "; ".join(described)


def record_scene_assessment(
    job: Job, assessment: SceneAssessmentInput, *, reason: str
) -> SceneAssessment:
    """Validate the assessment's citations and record it as the next version."""
    if not reason.strip():
        raise ValueError("recording a scene assessment needs a stated reason")
    inspection = _inspection_for(job, assessment.inspection_version)
    check_citations(assessment, inspection)
    body = assessment.model_dump(exclude={"inspection_version"})
    return SCENE_ASSESSMENTS.create_next(
        job,
        lambda version: SceneAssessment(
            **body,
            version=version,
            created_at=job.clock(),
            inspection_version=inspection.version,
        ),
        actor="agent",
        reason=reason,
        details={
            "inspection_version": inspection.version,
            "traits": {c.trait: c.confidence for c in assessment.traits},
            "doubts": len(assessment.doubts),
        },
    )


def _inspection_for(job: Job, version: int | None) -> RecordedInspection:
    if version is not None:
        return load_inspection(job, version)
    inspection = latest_inspection(job)
    if inspection is None:
        raise ValueError("no inspection is recorded on this job; record an inspection first")
    return inspection


def latest_scene_assessment(job: Job) -> SceneAssessment | None:
    return SCENE_ASSESSMENTS.latest(job)


def load_scene_assessment(job: Job, version: int) -> SceneAssessment:
    return SCENE_ASSESSMENTS.load(job, version)


def list_scene_assessments(job: Job) -> SceneAssessmentListing:
    """Recorded assessments that load, oldest first, and what is wrong with any that do not."""
    listing = SCENE_ASSESSMENTS.list(job)
    return SceneAssessmentListing(assessments=listing.documents, problems=listing.problems)
