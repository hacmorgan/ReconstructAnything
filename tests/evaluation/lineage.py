"""A small Job with proposed experiments in a lineage, for evidence and goal tests."""

from functools import cache
from pathlib import Path

import numpy as np
from PIL import Image

from reconstruct_anything.alicevision import Mesh
from reconstruct_anything.capture import load_image_set, prepare_working_copies
from reconstruct_anything.capture.curation import load_working_copies, working_copy_path
from reconstruct_anything.capture.sampling import SampleResult, deliver_sample
from reconstruct_anything.engine.pipeline_config import Override, configure_pipeline
from reconstruct_anything.engine.recipes import RecipeLibrary, load_recipe_library
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.evaluation.metrics import (
    DenseMetrics,
    ExperimentMetrics,
    MeshMetrics,
    Metrics,
    SparseMetrics,
)
from reconstruct_anything.experiments import Hypothesis, propose_experiment
from reconstruct_anything.job import BudgetLimits, Job


@cache
def library() -> RecipeLibrary:
    return load_recipe_library()


def make_job(tmp_path: Path, image_budget: int = 20) -> Job:
    capture = tmp_path / "capture"
    capture.mkdir()
    for i in range(4):
        Image.new("RGB", (64, 48), (i * 40, 80, 120)).save(capture / f"IMG_{i}.jpg", quality=90)
    job = Job.create(
        tmp_path / "jobs",
        prompt="Reconstruct the object",
        data_path=capture,
        limits=BudgetLimits(image_budget=image_budget),
    )
    prepare_working_copies(job, load_image_set(capture))
    return job


def propose(
    job: Job, *, parent: int | None = None, stage: Stage = Stage.S1, features: int | None = None
) -> int:
    copies = load_working_copies(job).copies
    images = [working_copy_path(job, i) for i in sorted(copies)]
    overrides = []
    if features is not None:
        overrides = [
            Override(path="FeatureExtraction.maxNbFeatures", value=features, reason="Testing.")
        ]
    configuration = configure_pipeline(stage, library().compose([]), images, overrides=overrides)
    record = propose_experiment(
        job,
        lambda: configuration,
        hypothesis=Hypothesis(change="testing", expectation="it works"),
        parent=parent,
        reason="testing",
    )
    return record.id


def metrics(
    experiment: int,
    *,
    points: int = 1000,
    holes: int = 3,
    region_version: str | None = "object-frame-1",
) -> ExperimentMetrics:
    mesh = MeshMetrics(
        triangles=500,
        vertices=260,
        components=2,
        largest_component_share=0.9,
        holes=holes,
        proportions=(1.0, 0.5, 0.4),
        proportions_basis="object-frame",
    )
    return ExperimentMetrics(
        experiment=experiment,
        metrics=Metrics(
            sparse=SparseMetrics(
                cameras_total=4,
                cameras_registered=4,
                reprojection_error_px=0.6,
                points=points,
                on_object_share=0.5 if region_version else None,
            ),
            dense=DenseMetrics(
                points=points * 10,
                on_object_share=0.7 if region_version else None,
                mesh=mesh,
            ),
            region_version=region_version,
        ),
    )


def sample(job: Job, kind: str = "image", ids: tuple[str, ...] = ("IMG_0.jpg",)) -> SampleResult:
    image = Image.new("RGB", (64, 48), (200, 30, 30))
    return deliver_sample(job, image, kind, ids, 80, "testing", {})


def cube(size: float = 0.5) -> Mesh:
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
    faces = np.array(
        [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1]]
        + [[2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    )
    return Mesh(corners.astype(float), faces)
