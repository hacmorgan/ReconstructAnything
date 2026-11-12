"""Reading a running experiment's progress without touching the run (the viewer's view).

Against the fake engine of `test_meshroom_runner`: a live run, then one whose engine died
without anyone recording it.
"""

import os
import signal
from types import SimpleNamespace

import pytest
from experiment_helpers import lock_is_free, tree_digest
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

from reconstruct_anything.experiments import ExperimentState, get_experiment
from reconstruct_anything.experiments._procs import process_alive
from reconstruct_anything.experiments.progress import peek_run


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
        while process_alive(engine.pid, engine.start_ticks, engine.boot_id):
            pass

    return SimpleNamespace(
        job=job,
        experiment=experiment_id,
        kill_engine=kill_engine,
        lock_was_free=lock_is_free(job.paths.run_lock_file),
    )


def peek(running_job, **kwargs):
    return peek_run(get_experiment(running_job.job, running_job.experiment), **kwargs)


def test_peek_reports_nodes_and_current_node(running_job):
    live = peek(running_job)
    assert live.engine_alive is True
    assert live.elsewhere is None
    assert live.progress.nodes_total > 0
    assert live.progress.current_node == "FeatureExtraction_1"


def test_peek_leaves_the_job_byte_identical_and_takes_no_lock(running_job):
    assert running_job.lock_was_free is False
    before = tree_digest(running_job.job.paths.root)
    for _ in range(3):
        peek(running_job)
    assert tree_digest(running_job.job.paths.root) == before
    assert lock_is_free(running_job.job.paths.run_lock_file) is running_job.lock_was_free


def test_peek_sees_an_engine_that_exited_unrecorded(running_job):
    running_job.kill_engine()
    live = peek(running_job)
    assert live.engine_alive is False
    experiment = get_experiment(running_job.job, running_job.experiment)
    assert experiment.state == ExperimentState.RUNNING


def test_peek_names_the_host_of_a_run_elsewhere(running_job):
    live = peek(running_job, hostname="other")
    assert live.elsewhere is not None and live.progress is None
    assert live.engine_alive is None


def test_peek_of_an_experiment_that_is_not_running(
    job,
    library,
    images,
    small_policy,  # noqa: F811
):
    experiment_id = queue(job, library, images, small_policy)
    live = peek_run(get_experiment(job, experiment_id))
    assert (live.progress, live.engine_alive, live.elsewhere) == (None, None, None)
