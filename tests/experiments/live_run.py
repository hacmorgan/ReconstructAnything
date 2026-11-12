"""A real fake engine mid-run, for the tests that read a live run's files (the viewer's tests).

Fixtures here are exposed by the conftests of `tests/experiments` and `tests/watch`.
"""

import os
import signal
import time
from types import SimpleNamespace

import pytest
from experiment_helpers import lock_is_free
from fake_engine import stop_leftover_engines
from test_meshroom_runner import (  # noqa: F401  (fixtures)
    engine_info,
    fake_install,
    free_file,
    make_runner,
    pids_file,
    queue,
    small_policy,
    wait_for_node,
)

from reconstruct_anything.experiments._procs import process_alive


@pytest.fixture(autouse=True)
def stop_leftovers(tmp_path):
    yield
    stop_leftover_engines(tmp_path)


@pytest.fixture
def running_job(job, library, images, small_policy, make_runner):  # noqa: F811
    runner = make_runner(FAKE_SECONDS="0.1", FAKE_SECONDS_FeatureExtraction="60")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    wait_for_node(runner, job, experiment_id, "FeatureExtraction_1")

    def kill_engine() -> None:
        engine = engine_info(job, experiment_id)
        os.kill(engine.pid, signal.SIGKILL)
        deadline = time.monotonic() + 10
        while process_alive(engine.pid, engine.start_ticks, engine.boot_id):
            assert time.monotonic() < deadline, f"engine {engine.pid} survived SIGKILL"
            time.sleep(0.01)

    return SimpleNamespace(
        job=job,
        experiment=experiment_id,
        kill_engine=kill_engine,
        lock_was_free=lock_is_free(job.paths.run_lock_file),
    )
