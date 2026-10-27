from collections.abc import Callable
from pathlib import Path

import pytest
from synthetic import MAIN_LENS, ImageFactory

from reconstruct_anything.capture import (
    InspectionReport,
    inspect_capture,
    latest_inspection,
    load_image_set,
    load_inspection,
    record_inspection,
)
from reconstruct_anything.job import Job


@pytest.fixture
def report(capture_dir: Path, make_image: ImageFactory) -> InspectionReport:
    for i in range(3):
        make_image(f"img_{i:02d}.jpg", seed=100 + i, lens=MAIN_LENS, taken=i * 10)
    return inspect_capture(load_image_set(capture_dir))


def test_inspection_is_recorded_as_a_versioned_document(
    report: InspectionReport, make_job: Callable[..., Job], tmp_path: Path
) -> None:
    job = make_job()

    first = record_inspection(job, report)
    second = record_inspection(job, report)

    assert (first.version, second.version) == (1, 2)
    assert first.report == report
    assert first.created_at is not None
    assert (job.paths.inspections_dir / "1.json").is_file()
    entry = job.ledger.entries()[-1]
    assert (entry.actor, entry.action) == ("server", "inspection.recorded")
    assert entry.details["version"] == 2
    assert entry.details["images"] == 3
    reopened = Job.open(tmp_path / "jobs", job.id)
    assert latest_inspection(reopened) == second
    assert load_inspection(reopened, 1) == first


def test_no_inspection_yet_is_none(make_job: Callable[..., Job]) -> None:
    assert latest_inspection(make_job()) is None


def test_recorded_inspection_must_be_of_the_jobs_capture(
    report: InspectionReport, make_job: Callable[..., Job], tmp_path: Path
) -> None:
    elsewhere = report.model_copy(
        update={"image_set": report.image_set.model_copy(update={"root": tmp_path / "x"})}
    )

    with pytest.raises(ValueError, match="not this job's capture"):
        record_inspection(make_job(), elsewhere)


def test_inspector_module_stays_pure() -> None:
    import reconstruct_anything.capture.inspector as inspector

    assert "Job" not in vars(inspector)
