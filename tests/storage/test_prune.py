import fcntl
import json
import os
from datetime import timedelta
from pathlib import Path

import pytest
from pruning_job import (
    build_scenario,
    launch,
    make_job,
    node_folder,
    propose,
    queue,
    run,
)

from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.experiments import RunResult, finish_run, get_experiment, list_experiments
from reconstruct_anything.experiments.experiment import cancel_queued
from reconstruct_anything.job import Job
from reconstruct_anything.storage import prune as prune_module
from reconstruct_anything.storage.prune import (
    PruneRefusedError,
    end_job,
    plan_prune,
    prune,
)
from reconstruct_anything.storage.references import experiment_folders, run_plan_folders
from reconstruct_anything.storage.retention import (
    pin_experiment,
    rerun_from_record,
    retention,
    unpin_experiment,
)
from reconstruct_anything.tuning.package import PACKAGE_DIR, tuning_build_lock


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return build_scenario(tmp_path)


def _folders(job: Job, experiment_id: int) -> frozenset[Path]:
    experiment = get_experiment(job, experiment_id)
    found = experiment_folders(job, experiment)
    assert found is not None
    return frozenset(job.paths.root / f for f in found)


def _present(folders: frozenset[Path]) -> bool:
    return all(f.is_dir() for f in folders)


def _all_cache_folders(job: Job) -> set[Path]:
    return {p for p in job.paths.cache_dir.glob("*/*") if p.is_dir()}


# --- spec test 12 ---------------------------------------------------------------------------


def test_ending_a_job_prunes_failed_and_superseded_and_keeps_best_and_pinned(job: Job) -> None:
    kept = _folders(job, 2) | _folders(job, 4)
    failed_own = {f for f in _folders(job, 3) - kept if f.is_dir()}  # it failed at Meshing
    superseded_own = _folders(job, 5) - kept
    assert failed_own and superseded_own and _present(kept)

    ended = end_job(job, best=2, outcome="satisfied", reason="the mesh is complete")

    assert ended.prune_refused is None and ended.prune is not None
    state = retention(job)
    assert state.best == 2 and state.pinned == (4,)
    assert sorted(state.pruned) == [1, 3, 5]  # 1 and 5 superseded, 3 failed
    assert [state.class_of(i) for i in (1, 2, 3, 4, 5, 6)] == [
        "evidence-only",
        "kept",
        "evidence-only",
        "kept",
        "evidence-only",
        "active",
    ]
    assert _present(kept)  # nothing a kept experiment uses is deleted, its parent's S1 included
    assert not any(f.exists() for f in failed_own | superseded_own)
    assert _all_cache_folders(job) == set(kept)
    freed = {job.paths.root / i.folder for i in ended.prune.plan.items}
    assert freed == failed_own | superseded_own
    assert ended.prune.freed_bytes == ended.prune.plan.bytes > 0
    # Records, run plans and evidence stay: the experiments are still listed and readable.
    assert [e.id for e in list_experiments(job)] == [1, 2, 3, 4, 5, 6]
    assert (job.paths.experiments_dir / "3" / "run.json").is_file()
    entry = job.ledger.entries()[-1]
    assert entry.action == "storage.pruned" and entry.details["auto"] is True


def test_a_pruned_experiment_is_re_run_from_its_record(job: Job) -> None:
    before = _folders(job, 5)
    end_job(job, best=2, outcome="satisfied", reason="done")
    assert not _present(before)

    record = rerun_from_record(job, 5, reason="the user wants it back")
    run(job, record.id, rerun_reason="its outputs were pruned")

    assert record.fingerprint == get_experiment(job, 5).record.fingerprint
    assert record.parent is None and "re-run of experiment 5" in record.hypothesis.change
    assert _folders(job, record.id) == before and _present(before)


def test_rerun_is_refused_when_the_working_copies_changed(job: Job) -> None:
    image = sorted(job.paths.images_dir.iterdir())[0]
    image.write_bytes(image.read_bytes() + b"x")
    with pytest.raises(ValueError, match="missing or changed"):
        rerun_from_record(job, 5, reason="r")


# --- reference counting ---------------------------------------------------------------------


def test_no_folder_a_queued_experiment_will_use_is_deleted(job: Job) -> None:
    before = _all_cache_folders(job)
    child = propose(job, Stage.S2, {"DepthMap.downscale": 8}, parent=1)
    queue(job, child, rerun_reason="again")  # would reuse experiment 3's depth maps
    plan = plan_prune(job, experiments=[3])
    assert plan.refused and "queued" in plan.refused
    with pytest.raises(PruneRefusedError, match="queued"):
        prune(job, experiments=[3], reason="r")
    assert _all_cache_folders(job) == before

    def resolve(job: Job, experiment) -> list[Path]:
        config = experiment.record.configuration
        return [node_folder(job, n, f) for n, f in config.node_fingerprints]

    plan = plan_prune(job, experiments=[3], resolve_queued=resolve)
    assert plan.refused is None and plan.items == ()
    kept = {i.folder: i.experiments for i in plan.kept}
    assert any(child in users for users in kept.values())
    result = prune(job, experiments=[3], reason="r", resolve_queued=resolve)
    assert result.freed_bytes == 0 and retention(job).pruned == (3,)


def test_folders_shared_with_any_unpruned_run_are_kept_before_the_job_ends(job: Job) -> None:
    plan = plan_prune(job)  # not ended: failed runs only
    assert plan.experiments == (3,) and not plan.ended
    shared = _folders(job, 3) & (_folders(job, 1) | _folders(job, 2))
    own = _folders(job, 3) - shared
    assert {job.paths.root / i.folder for i in plan.items} == {f for f in own if f.is_dir()}
    assert {job.paths.root / i.folder for i in plan.kept} == shared
    assert all(i.bytes > 0 for i in plan.items)


def test_pruning_a_parent_keeps_what_its_children_reuse(job: Job) -> None:
    result = prune(job, experiments=[1], reason="the user asked")
    assert result.plan.items == () and retention(job).pruned == (1,)
    assert _present(_folders(job, 1))


def test_a_folder_goes_once_every_experiment_using_it_is_pruned(job: Job) -> None:
    prune(job, experiments=[5], reason="r")
    camera_init = next(f for f in _folders(job, 5) if f.parent.name == "CameraInit")
    assert camera_init.is_dir()
    for experiment_id in (1, 2, 3):
        prune(job, experiments=[experiment_id], reason="r")
    assert camera_init.is_dir()  # still pinned experiment 4's
    unpin_experiment(job, 4, reason="no longer needed")
    result = prune(job, experiments=[4], reason="r")
    assert not camera_init.exists() and _all_cache_folders(job) == set()
    assert result.plan.experiments == (4,)


def test_explicit_requests_are_checked(job: Job) -> None:
    with pytest.raises(ValueError, match="pinned"):
        plan_prune(job, experiments=[4])
    with pytest.raises(ValueError, match="never ran"):
        plan_prune(job, experiments=[6])
    with pytest.raises(ValueError, match="no experiment 9"):
        plan_prune(job, experiments=[9])
    end_job(job, best=2, outcome="satisfied", reason="done")
    with pytest.raises(ValueError, match="best"):
        plan_prune(job, experiments=[2])


def test_an_unreadable_run_plan_of_a_kept_experiment_refuses_deletion(job: Job) -> None:
    (job.paths.experiments_dir / "2" / "run.json").write_text("{")
    before = _all_cache_folders(job)
    plan = plan_prune(job)
    assert plan.refused and "experiment 2" in plan.refused
    with pytest.raises(PruneRefusedError):
        prune(job, reason="r")
    assert _all_cache_folders(job) == before


def test_a_pruned_experiment_with_an_unreadable_plan_is_left_alone(job: Job) -> None:
    (job.paths.experiments_dir / "3" / "run.json").unlink()
    plan = plan_prune(job, experiments=[3])
    assert plan.refused is None and plan.experiments == () and plan.items == ()
    assert "experiment 3" in plan.notes[0]


# --- dry run, live runs ---------------------------------------------------------------------


def test_the_dry_run_lists_items_and_sizes_and_changes_nothing(job: Job) -> None:
    before = sorted(p for p in job.paths.root.rglob("*"))
    entries = len(job.ledger.entries())

    plan = plan_prune(job)

    assert sorted(p for p in job.paths.root.rglob("*")) == before
    assert len(job.ledger.entries()) == entries
    text = plan.describe()
    assert "experiments to prune to evidence-only: 3" in text
    assert all(i.folder in text for i in plan.items)
    assert "KB" in text and plan.bytes == sum(i.bytes for i in plan.items)


def test_nothing_is_pruned_while_a_run_holds_the_run_lock(job: Job) -> None:
    fd = os.open(job.paths.run_lock_file, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        assert "run lock" in (plan_prune(job).refused or "")
        with pytest.raises(PruneRefusedError, match="run lock"):
            prune(job, reason="r")
    finally:
        os.close(fd)
    assert retention(job).pruned == ()
    prune(job, reason="r")
    assert retention(job).pruned == (3,)


def test_nothing_is_pruned_while_a_segmenter_holds_the_gpu(job: Job) -> None:
    fd = os.open(job.paths.gpu_lock_file, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(PruneRefusedError, match="segmenter"):
            prune(job, reason="r")
    finally:
        os.close(fd)


def test_nothing_is_pruned_while_a_tuning_package_builds(job: Job) -> None:
    with tuning_build_lock(job):
        assert "tuning package" in (plan_prune(job).refused or "")
        with pytest.raises(PruneRefusedError, match="tuning package"):
            prune(job, reason="r")
    prune(job, reason="r")
    assert retention(job).pruned == (3,)


def test_a_prune_leaves_the_tuning_package_files_of_a_pruned_experiment(job: Job) -> None:
    # A session serves these files from the run directory, not from the cache.
    package = job.paths.experiments_dir / "5" / PACKAGE_DIR
    package.mkdir(parents=True)
    (package / "dense-cloud-abc.json").write_text("{}", encoding="utf-8")
    (package / "dense-cloud-abc.bin").write_bytes(b"\0")

    end_job(job, best=2, outcome="satisfied", reason="done")

    assert 5 in retention(job).pruned
    assert sorted(p.name for p in package.iterdir()) == [
        "dense-cloud-abc.bin",
        "dense-cloud-abc.json",
    ]


def test_a_prune_holds_the_tuning_lock_while_it_deletes(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = []
    original = prune_module.remove_folders

    def remove(job: Job, folders):
        fd = os.open(job.paths.tuning_lock_file, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            held.append(True)
        finally:
            os.close(fd)
        return original(job, folders)

    monkeypatch.setattr(prune_module, "remove_folders", remove)
    prune(job, reason="r")
    assert held == [True]


def test_the_run_lock_is_released_when_taking_the_tuning_lock_fails(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    taken: list[int] = []
    real = prune_module.try_exclusive_lock

    def take(path: Path) -> int | None:
        if path == job.paths.tuning_lock_file:
            raise PermissionError(f"cannot open {path}")
        fd = real(path)
        assert fd is not None
        taken.append(fd)
        return fd

    monkeypatch.setattr(prune_module, "try_exclusive_lock", take)
    with pytest.raises(PermissionError):
        prune(job, reason="r")

    (fd,) = taken
    with pytest.raises(OSError):
        os.fstat(fd)
    # Nothing still holds the run lock.
    probe = os.open(job.paths.run_lock_file, os.O_RDWR)
    try:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(probe)


def test_nothing_is_pruned_while_an_experiment_is_running(job: Job) -> None:
    child = propose(job, Stage.S2, {"Meshing.maxPoints": 200_000}, parent=1)
    queue(job, child)
    launch(job, child)
    assert "running" in (plan_prune(job).refused or "")
    with pytest.raises(PruneRefusedError, match="running"):
        prune(job, reason="r")
    with pytest.raises(ValueError, match="queued or running"):
        end_job(job, best=2, outcome="satisfied", reason="done")


def test_ending_needs_a_successful_best_and_ends_once(job: Job) -> None:
    with pytest.raises(ValueError, match="succeeded"):
        end_job(job, best=3, outcome="satisfied", reason="r")
    ended = end_job(job, best=None, outcome="capture-limited", reason="reshoot")
    assert ended.best is None and 2 in retention(job).pruned  # nothing is kept but the pin
    with pytest.raises(ValueError, match="already ended"):
        end_job(job, best=2, outcome="satisfied", reason="r")


def test_a_refused_auto_prune_is_reported_and_finished_later(job: Job) -> None:
    fd = os.open(job.paths.run_lock_file, os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        ended = end_job(job, best=2, outcome="satisfied", reason="done")
    finally:
        os.close(fd)
    assert ended.prune is None and "run lock" in (ended.prune_refused or "")
    assert retention(job).ended is not None and retention(job).pruned == ()
    prune(job, reason="finish the auto-prune")
    assert sorted(retention(job).pruned) == [1, 3, 5]


def test_a_crash_after_ledgering_leaves_folders_the_next_prune_deletes(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reconstruct_anything.storage import prune as prune_module

    def crash(*_: object) -> list[str]:
        raise KeyboardInterrupt

    monkeypatch.setattr(prune_module, "remove_folders", crash)
    with pytest.raises(KeyboardInterrupt):
        prune(job, reason="r")
    monkeypatch.undo()
    assert retention(job).pruned == (3,)
    leftover = plan_prune(job)
    assert leftover.experiments == () and leftover.items
    prune(job, reason="r")
    assert plan_prune(job).items == ()


def test_cancelled_runs_are_pruned_like_failed_ones(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    never_ran = propose(job)
    queue(job, never_ran)
    cancel_queued(job, never_ran, reason="never mind")
    cancelled = propose(job, Stage.S1, {"FeatureExtraction.maxNbFeatures": 4000})
    queue(job, cancelled)
    launch(job, cancelled, fail_at="StructureFromMotion_1")
    finish_run(job, cancelled, "cancelled", RunResult(wall_clock=timedelta(0), gpu_hours=0.0))
    run(job, propose(job, Stage.S1, {"FeatureExtraction.maxNbFeatures": 3000}), evaluate=False)

    plan = plan_prune(job)

    assert plan.experiments == (cancelled,)  # not the queued-only one, not the success
    assert plan.items and all(cancelled in i.experiments for i in plan.items)


# --- pins -----------------------------------------------------------------------------------


def test_pins_are_ledgered_and_checked(job: Job) -> None:
    with pytest.raises(ValueError, match="already pinned"):
        pin_experiment(job, 4, reason="r")
    with pytest.raises(ValueError, match="not pinned"):
        unpin_experiment(job, 2, reason="r")
    prune(job, experiments=[5], reason="r")
    with pytest.raises(ValueError, match="pruned"):
        pin_experiment(job, 5, reason="r")
    pin_experiment(job, 2, reason="keep it")
    assert retention(job).pinned == (4, 2)


# --- review follow-ups ----------------------------------------------------------------------


def test_an_auto_prune_that_fails_leaves_the_end_and_a_later_prune_finishes_it(
    job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reconstruct_anything.storage import prune as prune_module

    def broken(*_: object) -> list[str]:
        raise ValueError("cache/../x is not a cache node folder")

    monkeypatch.setattr(prune_module, "remove_folders", broken)
    ended = end_job(job, best=2, outcome="satisfied", reason="done")
    monkeypatch.undo()

    assert ended.prune is None and "ValueError" in (ended.prune_refused or "")
    assert retention(job).ended is not None
    result = prune(job, reason="finish the auto-prune")
    assert sorted(retention(job).pruned) == [1, 3, 5]
    assert result.plan.items and plan_prune(job).items == ()


def test_a_run_plan_naming_a_folder_outside_the_cache_reads_as_unknown(job: Job) -> None:
    for experiment_id in (3, 2):
        plan_file = job.paths.experiments_dir / str(experiment_id) / "run.json"
        data = json.loads(plan_file.read_text())
        node = data["nodes"][0]
        node["folder"] = str(Path(data["cache_dir"]) / node["node_type"] / "..")
        plan_file.write_text(json.dumps(data))
        assert run_plan_folders(job, experiment_id) is None
    plan = plan_prune(job)  # selects 3, whose plan is now unknown
    assert plan.refused and "experiment 2" in plan.refused  # 2 protects folders: refuse
    assert "experiment 3" not in plan.refused and "experiment 3" in plan.notes[0]


def test_a_symlinked_cache_is_refused_before_anything_is_ledgered(job: Job, tmp_path: Path) -> None:
    moved = tmp_path / "elsewhere-cache"
    job.paths.cache_dir.rename(moved)
    job.paths.cache_dir.symlink_to(moved)
    entries = len(job.ledger.entries())
    assert "symlink" in (plan_prune(job).refused or "")
    with pytest.raises(PruneRefusedError, match="symlink"):
        prune(job, reason="r")
    assert len(job.ledger.entries()) == entries


def test_a_pruned_experiment_whose_outputs_survived_can_be_pinned_or_best(job: Job) -> None:
    prune(job, experiments=[1], reason="r")  # every folder of 1 is shared with 2 and 4
    assert retention(job).pruned == (1,)
    pin_experiment(job, 1, reason="keep the sparse result")
    state = retention(job)
    assert state.pruned == () and state.class_of(1) == "kept"
    unpin_experiment(job, 1, reason="r")
    prune(job, experiments=[1], reason="r")
    end_job(job, best=1, outcome="capture-limited", reason="sparse is the best there is")
    assert retention(job).class_of(1) == "kept"
    assert _present(_folders(job, 1))


def test_folders_no_experiment_names_survive_a_prune(job: Job) -> None:
    orphan = job.paths.cache_dir / "Meshing" / "orphan-uid"
    orphan.mkdir()
    (orphan / "status").write_text('{"status": "SUCCESS"}')
    end_job(job, best=2, outcome="satisfied", reason="done")
    assert orphan.is_dir() and retention(job).pruned


def test_pruning_a_folder_never_follows_its_symlinks(job: Job, tmp_path: Path) -> None:
    outside = tmp_path / "precious.txt"
    outside.write_text("keep me")
    (outside_dir := tmp_path / "precious-dir").mkdir()
    (outside_dir / "a").write_text("keep me too")
    own = next(job.paths.root / i.folder for i in plan_prune(job).items)
    (own / "link-to-file").symlink_to(outside)
    (own / "link-to-dir").symlink_to(outside_dir)
    os.link(own / "output.bin", tmp_path / "hardlinked.bin")

    prune(job, reason="r")

    assert not own.exists()
    assert outside.read_text() == "keep me" and (outside_dir / "a").read_text() == "keep me too"
    assert (tmp_path / "hardlinked.bin").stat().st_size > 0
