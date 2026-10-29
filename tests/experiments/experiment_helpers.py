import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reconstruct_anything._files import write_atomic
from reconstruct_anything.capture.curation import load_working_copies, working_copy_path
from reconstruct_anything.engine.pipeline_config import (
    Override,
    PipelineConfiguration,
    configure_pipeline,
)
from reconstruct_anything.engine.recipes import RecipeLibrary
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.experiments import (
    Bound,
    CostEstimate,
    ExperimentRecord,
    Hypothesis,
    RunIdentity,
    propose_experiment,
)
from reconstruct_anything.job import Job

GB = 10**9


def estimate(hours: float = 0.5, disk_gb: float = 1.0, spread: float = 1.5) -> CostEstimate:
    seconds = hours * 3600
    return CostEstimate(
        time_seconds=Bound(expected=seconds, upper=seconds * spread),
        peak_vram_bytes=Bound(expected=1.2 * GB, upper=1.5 * GB),
        disk_bytes=Bound(expected=disk_gb * GB, upper=disk_gb * GB * spread),
    )


def config(
    library: RecipeLibrary,
    images: Sequence[Path],
    stage: Stage = Stage.S1,
    overrides: dict[str, Any] | None = None,
    dense_engine: str = "meshroom",
) -> PipelineConfiguration:
    return configure_pipeline(
        stage,
        library.compose([]),
        images,
        overrides=[
            Override(path=p, value=v, reason="Testing.") for p, v in (overrides or {}).items()
        ],
        dense_engine=dense_engine,
    )


def propose(
    job: Job,
    configuration: PipelineConfiguration,
    *,
    parent: int | None = None,
    change: str = "baseline",
) -> ExperimentRecord:
    return propose_experiment(
        job,
        lambda: configuration,
        hypothesis=Hypothesis(change=change, expectation="cameras register"),
        parent=parent,
        reason="testing",
    )


RUN = RunIdentity(
    host="enzo",
    pid=4242,
    process_group=4242,
    run_dir="/jobs/j/experiments/1",
    started_at=datetime(2026, 10, 1, 10, 0, 0, tzinfo=UTC),
)


def working_images(job: Job) -> list[Path]:
    """The job's working copies, in image-id order: the only images an experiment may use."""
    copies = load_working_copies(job).copies
    return [working_copy_path(job, i) for i in sorted(copies)]


def recurate(job: Job, image: Path, data: bytes) -> None:
    """Replace a working copy and its manifest entry, as remaking it from a new source would."""
    manifest = load_working_copies(job)
    (image_id,) = (i for i in manifest.copies if working_copy_path(job, i) == image)
    image.write_bytes(data)
    stat = image.stat()
    copy = manifest.copies[image_id].model_copy(
        update={
            "working_sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    )
    updated = manifest.model_copy(update={"copies": {**manifest.copies, image_id: copy}})
    write_atomic(job.paths.working_copies_file, updated.model_dump_json().encode())
