import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from experiment_helpers import working_images
from PIL import Image

from reconstruct_anything.capture import load_image_set, prepare_working_copies
from reconstruct_anything.engine.recipes import RecipeLibrary, load_recipe_library
from reconstruct_anything.job import BudgetLimits, Job
from reconstruct_anything.storage import StoragePolicy

GB = 10**9


class StepClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 10, 1, 9, 0, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture(scope="session")
def library() -> RecipeLibrary:
    return load_recipe_library()


@pytest.fixture
def jobs_root(tmp_path: Path) -> Path:
    return tmp_path / "jobs"


@pytest.fixture
def capture(tmp_path: Path) -> Path:
    folder = tmp_path / "capture"
    folder.mkdir()
    for i in range(4):
        Image.new("RGB", (64, 48), (i * 40, 80, 120)).save(folder / f"IMG_{i}.jpg", quality=90)
    return folder


@pytest.fixture
def make_job(jobs_root: Path, capture: Path) -> Callable[..., Job]:
    """A job over the capture, with working copies made; images are `working_images(job)`."""

    def make(limits: BudgetLimits | None = None, **kwargs: Any) -> Job:
        job = Job.create(
            jobs_root,
            prompt="Reconstruct the xylophone",
            data_path=capture,
            limits=limits,
            **kwargs,
        )
        prepare_working_copies(job, load_image_set(capture))
        return job

    return make


@pytest.fixture
def job(make_job: Callable[..., Job]) -> Job:
    return make_job(
        BudgetLimits(max_iterations=10, max_gpu_hours=4.0), name="main", clock=StepClock()
    )


@pytest.fixture
def images(job: Job) -> list[Path]:
    return working_images(job)


@pytest.fixture
def policy(tmp_path: Path) -> StoragePolicy:
    return StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "archive" / "ra",
        archive_mount=tmp_path / "archive",
        free_space_floor=30 * GB,
    )


GATED_MARKERS = ("engine", "gpu")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("RA_ENGINE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs the engine/GPU on enzo; set RA_ENGINE_TESTS=1")
    for item in items:
        if any(item.get_closest_marker(name) for name in GATED_MARKERS):
            item.add_marker(skip)
