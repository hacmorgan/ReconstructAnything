"""Reading a running experiment's progress without touching the run (the viewer's view).

Against the fake engine of `test_meshroom_runner`: a live run, then one whose engine died
without anyone recording it.
"""

from pathlib import Path

import pytest
from experiment_helpers import lock_is_free, tree_digest
from test_meshroom_runner import queue

from reconstruct_anything.experiments import ExperimentState, get_experiment
from reconstruct_anything.experiments import progress as progress_module
from reconstruct_anything.experiments.progress import peek_run, read_progress
from reconstruct_anything.experiments.supervisor import PLAN_FILE, RunPlan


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


def test_peek_never_imports_the_runs_free_space_probe(running_job, monkeypatch):
    # The fake runner's plan names a probe module; the viewer must not import job-named code.
    monkeypatch.setattr(
        progress_module, "free_space_function", lambda probe: pytest.fail(f"imported {probe}")
    )
    monkeypatch.setattr(progress_module, "disk_free", lambda path: 123)
    assert peek(running_job).progress.free_bytes == 123


def test_peek_with_an_unmeasurable_disk_has_no_free_space(running_job, monkeypatch):
    def broken(path):
        raise OSError("stale mount")

    monkeypatch.setattr(progress_module, "disk_free", broken)
    assert peek(running_job).progress.free_bytes is None


def test_the_runners_progress_still_uses_the_probe(running_job, free_file, monkeypatch):
    monkeypatch.setattr(progress_module, "disk_free", lambda path: pytest.fail("not the probe"))
    experiment = get_experiment(running_job.job, running_job.experiment)
    run_dir = Path(experiment.run.run_dir)
    plan = RunPlan.model_validate_json((run_dir / PLAN_FILE).read_text())
    progress = read_progress(experiment, run_dir, plan, ExperimentState.RUNNING)
    assert progress.free_bytes == int(free_file.read_text())
