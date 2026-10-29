"""Inspection Reports stored on a Job, so later records can cite their findings and images.

Each recorded report is a versioned recorded document; the highest version is the current one.
"""

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, PositiveInt

from ..job import Actor, DocumentStore, Job
from .inspector import InspectionReport

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


class RecordedInspection(BaseModel):
    model_config = _MODEL_CONFIG

    version: PositiveInt
    created_at: datetime
    report: InspectionReport


INSPECTIONS = DocumentStore.versioned(
    kind="inspection",
    model=RecordedInspection,
    folder=lambda paths: paths.inspections_dir,
    action="inspection.recorded",
)


def record_inspection(
    job: Job, report: InspectionReport, *, actor: Actor = "server", reason: str = ""
) -> RecordedInspection:
    if Path(job.record.data_path).resolve() != report.image_set.root.resolve():
        raise ValueError(
            f"{report.image_set.root} is not this job's capture ({job.record.data_path})"
        )
    return INSPECTIONS.create_next(
        job,
        lambda version: RecordedInspection(version=version, created_at=job.clock(), report=report),
        actor=actor,
        reason=reason,
        details={
            "images": len(report.image_set.images),
            "findings": [f.id for f in report.findings],
        },
    )


def load_inspection(job: Job, version: int) -> RecordedInspection:
    return INSPECTIONS.load(job, version)


def latest_inspection(job: Job) -> RecordedInspection | None:
    return INSPECTIONS.latest(job)
