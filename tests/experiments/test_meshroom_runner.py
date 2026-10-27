"""The Meshroom Runner.

Without the engine, against `fake_meshroom.py` (a stand-in with Spike 2's status-file and signal
behaviour): launch, progress, the run lock, what the engine computes, failure, cancel, the disk
floor, reattach, orphans and stale status cleanup. Tests marked `engine` run the real engine on
enzo.
"""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from experiment_helpers import GB, config, estimate, propose

from reconstruct_anything.engine.graph_writer import PreparedProject
from reconstruct_anything.engine.meshroom_api import MeshroomInstall, ResolvedGraph
from reconstruct_anything.engine.stages import NODES, Stage
from reconstruct_anything.experiments import (
    ExperimentState,
    get_experiment,
    start_experiment,
)
from reconstruct_anything.experiments._procs import (
    children_of,
    proc_stat,
    process_alive,
    run_is_live,
    send_signal,
    stop_engine,
)
from reconstruct_anything.experiments.meshroom_runner import MeshroomRunner
from reconstruct_anything.experiments.node_status import (
    cached_fingerprints,
    clean_stale_nodes,
    clean_unfinished_nodes,
    node_status,
    nodes_to_process,
    peak_vram_bytes,
    remove_node_folder,
    stage_leaves,
    successful_cache_nodes,
    upstream,
)
from reconstruct_anything.experiments.runner import RunInProgressError, RunnerError
from reconstruct_anything.experiments.supervisor import (
    CANCEL_FILE,
    ENGINE_FILE,
    PLAN_FILE,
    SUPERVISOR_FILE,
    CancelRequest,
    EngineInfo,
    ProcessInfo,
    now,
    request_cancel,
)
from reconstruct_anything.job import Job, StaleJobError
from reconstruct_anything.storage import StoragePolicy

FAKE = Path(__file__).with_name("fake_meshroom.py")
TESTS = str(Path(__file__).parent)
S = ExperimentState
PLENTY = 500 * GB
GIB = 2**30
S1_NODES = tuple(n.name for n in NODES.values() if n.phase is Stage.S1)


def fake_prepare(configuration, directory: Path, cache_dir: Path, *, install=None):
    graph = {
        name: {
            "nodeType": NODES[name].type,
            "uid": fingerprint[:16],
            "inputs": list(upstream(name, configuration.nodes)),
        }
        for name, fingerprint in configuration.node_fingerprints
    }
    graph_file = directory / "graph.mg"
    graph_file.write_text("{}")
    project = directory / "project.mg"
    project.write_text(json.dumps({"graph": graph}))
    return PreparedProject(
        graph_file=graph_file,
        project_file=project,
        resolved=ResolvedGraph(
            uids={n: d["uid"] for n, d in graph.items()},
            folders={n: cache_dir / d["nodeType"] / d["uid"] for n, d in graph.items()},
        ),
    )


@pytest.fixture(autouse=True)
def stop_leftover_engines(tmp_path: Path):
    """Whatever a test leaves running, by the PIDs its run files recorded (never by pattern)."""
    yield
    for path in tmp_path.rglob(SUPERVISOR_FILE):
        info = ProcessInfo.model_validate_json(path.read_text())
        if process_alive(info.pid, info.start_ticks, info.boot_id):
            os.kill(info.pid, signal.SIGTERM)
    for path in tmp_path.rglob(ENGINE_FILE):
        engine = EngineInfo.model_validate_json(path.read_text())
        if process_alive(engine.pid, engine.start_ticks, engine.boot_id):
            stop_engine(engine.pid, engine.start_ticks, timeout=10)


@pytest.fixture
def fake_install(tmp_path: Path) -> MeshroomInstall:
    root = tmp_path / "fake-engine"
    root.mkdir()
    shim = root / "meshroom_compute"
    shim.write_text(
        f"#!{sys.executable}\nimport runpy, sys\nsys.argv[0] = {str(FAKE)!r}\n"
        f"runpy.run_path({str(FAKE)!r}, run_name='__main__')\n"
    )
    shim.chmod(0o755)
    return MeshroomInstall(engine_root=root, source_tag=tmp_path / "no-source")


@pytest.fixture
def small_policy(tmp_path: Path) -> StoragePolicy:
    return StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "archive" / "ra",
        archive_mount=tmp_path / "archive",
        free_space_floor=1 * GB,
    )


@pytest.fixture
def pids_file(tmp_path: Path) -> Path:
    return tmp_path / "pids.txt"


@pytest.fixture
def free_file(tmp_path: Path, monkeypatch) -> Path:
    """Free space as the injected probe reports it, to the server and the supervisor alike."""
    path = tmp_path / "free.txt"
    path.write_text(str(PLENTY))
    monkeypatch.setenv("FAKE_FREE_FILE", str(path))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([TESTS, os.environ.get("PYTHONPATH", "")]))
    return path


@pytest.fixture
def make_runner(fake_install, small_policy, pids_file, free_file):
    def make(
        policy: StoragePolicy | None = None, *, launch_timeout: float = 60.0, **env: str
    ) -> MeshroomRunner:
        return MeshroomRunner(
            policy or small_policy,
            launch_timeout=launch_timeout,
            install=fake_install,
            prepare=fake_prepare,
            poll_seconds=0.05,
            cancel_timeout=20,
            engine_env={"FAKE_PIDS": str(pids_file), **env},
            gpu_memory=lambda: (1 * GIB, 3 * GIB),
            free_space_probe="fake_disk:free",
        )

    return make


def queue(
    job: Job,
    library,
    images,
    policy: StoragePolicy,
    stage: Stage = Stage.S1,
    rerun_reason: str | None = None,
    **overrides,
) -> int:
    record = propose(job, config(library, images, stage, overrides or None))
    start_experiment(
        job,
        record.id,
        estimate(),
        policy=policy,
        reason="testing",
        free_space=lambda _: PLENTY,
        job_bytes=0,
        rerun_reason=rerun_reason,
        override_reason="testing" if stage in (Stage.S3, Stage.S4) else None,
    )
    return record.id


def tool_pids(pids_file: Path) -> list[int]:
    if not pids_file.exists():
        return []
    return [int(line) for line in pids_file.read_text().split()]


def assert_all_gone(pids: list[int], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        alive = [p for p in pids if (s := proc_stat(p)) is not None and s.state not in "ZX"]
        if not alive:
            return
        time.sleep(0.05)
    raise AssertionError(f"processes still running: {alive}")


def run_dir(job: Job, experiment_id: int) -> Path:
    return job.paths.experiments_dir / str(experiment_id)


def engine_info(job: Job, experiment_id: int) -> EngineInfo:
    return EngineInfo.model_validate_json((run_dir(job, experiment_id) / ENGINE_FILE).read_text())


def plan_of(job: Job, experiment_id: int) -> dict:
    return json.loads((run_dir(job, experiment_id) / PLAN_FILE).read_text())


def folders_of(job: Job, experiment_id: int) -> dict[str, Path]:
    return {n["name"]: Path(n["folder"]) for n in plan_of(job, experiment_id)["nodes"]}


def wait_for_node(runner, job, experiment_id, node: str, timeout: float = 30):
    deadline = time.monotonic() + timeout
    progress = runner.wait(job, experiment_id, timeout=0)
    while progress.current_node != node:
        assert time.monotonic() < deadline, progress
        progress = runner.wait(job, experiment_id, timeout=0.1)
    return progress


def _status(folder: Path, name: str, state: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps({"status": state}))


# --- pure helpers ---------------------------------------------------------------------------


def test_stage_leaves() -> None:
    assert stage_leaves(S1_NODES) == ("ConvertSfMFormat_1", "ConvertSfMFormat_2")
    s2 = [n.name for n in NODES.values() if n.phase in (Stage.S1, Stage.S2)]
    assert stage_leaves(s2) == ("ConvertSfMFormat_1", "ConvertSfMFormat_2", "MeshFiltering_1")


def test_nodes_to_process_stops_at_successful_nodes() -> None:
    leaves = stage_leaves(S1_NODES)
    assert nodes_to_process(S1_NODES, leaves, lambda n: False) == S1_NODES
    # SfM done: nothing behind it is reached, even an unfinished FeatureMatching.
    done = {"StructureFromMotion_1", "CameraInit_1"}
    assert nodes_to_process(S1_NODES, leaves, done.__contains__) == (
        "ConvertSfMFormat_1",
        "ConvertSfMFormat_2",
    )
    done = {"CameraInit_1", "FeatureExtraction_1"}
    assert nodes_to_process(S1_NODES, ["StructureFromMotion_1"], done.__contains__) == (
        "ImageMatching_1",
        "FeatureMatching_1",
        "StructureFromMotion_1",
    )


def test_children_are_found_by_parent_pid() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert child.pid in children_of(os.getpid())
        stat = proc_stat(child.pid)
        assert stat is not None
        assert process_alive(child.pid, stat.start_ticks)
        assert not process_alive(child.pid, stat.start_ticks + 1)
        assert not process_alive(child.pid, stat.start_ticks, "another-boot")
    finally:
        child.kill()
        child.wait()
    assert not process_alive(child.pid, stat.start_ticks)


def test_node_status_folds_chunks(tmp_path: Path) -> None:
    folder = tmp_path / "FeatureExtraction" / "abc"
    _status(folder, "0.status", "SUCCESS")
    _status(folder, "1.status", "RUNNING")
    assert node_status("FeatureExtraction_1", "FeatureExtraction", folder).state == "RUNNING"
    _status(folder, "1.status", "ERROR")
    assert node_status("FeatureExtraction_1", "FeatureExtraction", folder).state == "ERROR"
    _status(folder, "1.status", "SUCCESS")
    assert node_status("FeatureExtraction_1", "FeatureExtraction", folder).state == "SUCCESS"
    _status(folder, "notes.status.bak", "ERROR")
    assert node_status("FeatureExtraction_1", "FeatureExtraction", folder).state == "SUCCESS"
    assert node_status("X_1", "X", tmp_path / "missing").state == "NONE"


def test_clean_stale_nodes_deletes_a_folder_with_any_live_chunk(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    for uid, state in [("a", "SUCCESS"), ("b", "RUNNING"), ("c", "SUBMITTED"), ("d", "ERROR")]:
        _status(cache / "CameraInit" / uid, "status", state)
    _status(cache / "DepthMap" / "e", "0.status", "ERROR")
    _status(cache / "DepthMap" / "e", "1.status", "RUNNING")
    removed = clean_stale_nodes(cache)
    assert sorted(p.name for p in removed) == ["b", "c", "e"]
    assert sorted(p.name for p in (cache / "CameraInit").iterdir()) == ["a", "d"]
    assert [p.name for p in clean_unfinished_nodes(cache)] == ["d"]


def test_node_folders_outside_the_cache_are_never_removed(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    (cache / "CameraInit").mkdir(parents=True)
    outside = tmp_path / "precious"
    _status(outside, "status", "RUNNING")
    (cache / "CameraInit" / "link").symlink_to(outside)
    assert clean_stale_nodes(cache) == []
    assert not remove_node_folder(outside, cache)
    assert outside.exists()


def test_peak_vram_is_measured_above_the_pre_run_baseline(tmp_path: Path) -> None:
    folder = tmp_path / "DepthMap" / "uid"
    folder.mkdir(parents=True)
    curves = {"gpuMemoryUsed": ["1972", "3178", "3100"]}
    (folder / "0.statistics").write_text(json.dumps({"computer": {"curves": curves}}))
    status = node_status("DepthMap_1", "DepthMap", folder)
    assert peak_vram_bytes(status, baseline_bytes=1000 * 2**20) == 2178 * 2**20
    assert peak_vram_bytes(status) == (3178 - 1972) * 2**20


# --- runs with the fake engine --------------------------------------------------------------


def test_start_returns_at_once_and_wait_reports_progress(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner(FAKE_SECONDS="0.1", FAKE_SECONDS_FeatureExtraction="1.5")
    experiment_id = queue(job, library, images, small_policy)
    began = time.monotonic()
    progress = runner.start(job, experiment_id, reason="testing")
    assert time.monotonic() - began < 2.5
    assert progress.state == S.RUNNING
    assert get_experiment(job, experiment_id).state == S.RUNNING

    progress = wait_for_node(runner, job, experiment_id, "FeatureExtraction_1")
    assert progress.state == S.RUNNING
    assert "fake tool starting" in progress.log_excerpt
    assert progress.nodes_total == 7
    assert progress.nodes_done == 1  # CameraInit_1

    progress = runner.wait(job, experiment_id, timeout=30)
    assert progress.state == S.SUCCEEDED
    assert progress.nodes_done == progress.nodes_total == 7
    assert progress.cached == ()
    experiment = get_experiment(job, experiment_id)
    result = experiment.result
    assert result is not None
    assert result.stage_reached == Stage.S1
    # Two chunks of 1.5 s each.
    assert dict(result.node_seconds)["FeatureExtraction_1"] >= 2.5
    assert result.computed_nodes == S1_NODES
    assert result.gpu_hours == pytest.approx(result.wall_clock.total_seconds() / 3600)
    command = plan_of(job, experiment_id)["command"]
    assert command[1].endswith("/engine.mg")
    assert command[2:4] == ["--cache", str(job.paths.cache_dir)]
    assert "--toNode" not in command  # S1 ends on two converts: the whole graph


def test_a_child_reports_cached_and_computed_nodes(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner()
    first = queue(job, library, images, small_policy)
    runner.start(job, first)
    assert runner.wait(job, first, timeout=30).state == S.SUCCEEDED
    second = queue(
        job,
        library,
        images,
        small_policy,
        **{"StructureFromMotion.minNumberOfObservationsForTriangulation": 3},
    )
    runner.start(job, second)
    progress = runner.wait(job, second, timeout=30)
    assert progress.state == S.SUCCEEDED
    reused = ("CameraInit_1", "FeatureExtraction_1", "ImageMatching_1", "FeatureMatching_1")
    computed = ("StructureFromMotion_1", "ConvertSfMFormat_1", "ConvertSfMFormat_2")
    assert progress.cached == reused
    assert progress.computed == computed
    # For the Cost Model: per-node figures only for computed nodes, reused ones named.
    result = get_experiment(job, second).result
    assert result is not None
    assert result.reused_nodes == reused
    assert result.computed_nodes == computed
    assert sorted(dict(result.node_seconds)) == sorted(computed)
    assert result.vram_free_at_start_bytes == 3 * GIB
    configuration = get_experiment(job, second).record.configuration
    assert cached_fingerprints(configuration, folders_of(job, second)) == set(
        configuration.fingerprints_by_node.values()
    )
    cached = successful_cache_nodes(job.paths.cache_dir)
    assert len(cached) == 10  # the first run's seven, the second's SfM and two converts
    assert all(c.folder == job.paths.cache_dir / c.node_type / c.uid for c in cached)


def test_a_node_behind_a_successful_one_is_not_computed(
    job, library, images, small_policy, make_runner, pids_file
) -> None:
    runner = make_runner()
    first = queue(job, library, images, small_policy)
    runner.start(job, first)
    assert runner.wait(job, first, timeout=30).state == S.SUCCEEDED
    matching = folders_of(job, first)["FeatureMatching_1"]
    _status(matching, "0.status", "ERROR")
    launched = len(tool_pids(pids_file))

    again = queue(job, library, images, small_policy, rerun_reason="testing the cache walk")
    runner.start(job, again)
    progress = runner.wait(job, again, timeout=30)
    assert plan_of(job, again)["to_execute"] == []
    assert progress.state == S.SUCCEEDED
    result = get_experiment(job, again).result
    assert result is not None
    assert result.computed_nodes == ()
    assert result.stage_reached == Stage.S1
    assert len(tool_pids(pids_file)) == launched


def test_peak_vram_and_the_depth_map_requirement_are_recorded(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner(
        FAKE_VRAM_DepthMap="1500,3000,2900",
        FAKE_LOG_DepthMap="\t- requirement for the first tile: 1234.5 MB",
    )
    experiment_id = queue(job, library, images, small_policy, Stage.S2)
    runner.start(job, experiment_id)
    assert runner.wait(job, experiment_id, timeout=60).state == S.SUCCEEDED
    result = get_experiment(job, experiment_id).result
    assert result is not None
    assert dict(result.node_peak_vram_bytes)["DepthMap_1"] == 3000 * 2**20 - GIB
    assert result.peak_vram_bytes == 3000 * 2**20 - GIB
    assert dict(result.vram_requirement_bytes) == {"DepthMap_1": round(1234.5 * 2**20)}
    # The converts are leaves at every stage, so no stage graph has a single leaf.
    assert "--toNode" not in plan_of(job, experiment_id)["command"]


def test_a_second_concurrent_run_is_refused(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner(FAKE_SECONDS="2")
    first = queue(job, library, images, small_policy)
    second = queue(
        job, library, images, small_policy, **{"FeatureExtraction.describerPreset": "high"}
    )
    runner.start(job, first)
    with pytest.raises(RunInProgressError, match="live"):
        runner.start(job, second)
    assert get_experiment(job, second).state == S.QUEUED
    runner.cancel(job, first, reason="done testing")


def test_a_failure_is_classified_and_not_retried(
    job, library, images, small_policy, make_runner, pids_file
) -> None:
    runner = make_runner(
        FAKE_FAIL_NODE="StructureFromMotion_1",
        FAKE_FAIL_MESSAGE="[fatal] No valid tracks.",
    )
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    progress = runner.wait(job, experiment_id, timeout=30)
    assert progress.state == S.FAILED
    failure = get_experiment(job, experiment_id).failure
    assert failure is not None
    assert failure.failure_class == "sfm-not-converged"
    assert failure.node == "StructureFromMotion_1"
    assert "return code 1" in failure.message
    assert all(r.startswith("Suggested") for r in failure.remedies)
    assert "No valid tracks" in progress.log_excerpt
    assert progress.result is not None and progress.result.stage_reached is None
    # Six tools ran (CameraInit to SfM, two FeatureExtraction chunks), once each.
    assert len(tool_pids(pids_file)) == 6
    # The failed node's folder is gone, so the next run starts clean.
    assert not folders_of(job, experiment_id)["StructureFromMotion_1"].exists()
    time.sleep(0.5)
    assert get_experiment(job, experiment_id).state == S.FAILED


def test_sfm_registering_too_few_cameras_fails(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner(FAKE_SFM_STATS="4,2")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    assert runner.wait(job, experiment_id, timeout=30).state == S.FAILED
    failure = get_experiment(job, experiment_id).failure
    assert failure is not None
    assert failure.failure_class == "too-few-cameras"
    assert "2 of 4" in failure.message

    # A dense run over that cached SfM is refused before anything launches.
    dense = queue(job, library, images, small_policy, Stage.S2)
    with pytest.raises(RunnerError, match="too thin"):
        runner.start(job, dense)
    assert get_experiment(job, dense).state == S.QUEUED


def test_a_low_registered_share_is_a_warning(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner(FAKE_SFM_STATS="8,3")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    assert runner.wait(job, experiment_id, timeout=30).state == S.SUCCEEDED
    result = get_experiment(job, experiment_id).result
    assert result is not None
    assert result.warnings == ("StructureFromMotion_1: only 38% of views registered (3 of 8)",)


def test_cancel_terminates_the_tool_and_clears_unfinished_nodes(
    job, library, images, small_policy, make_runner, pids_file
) -> None:
    runner = make_runner(FAKE_SECONDS="0.1", FAKE_SECONDS_FeatureExtraction="60")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    wait_for_node(runner, job, experiment_id, "FeatureExtraction_1")
    engine = engine_info(job, experiment_id)
    assert len(children_of(engine.pid)) == 1

    progress = runner.cancel(job, experiment_id, reason="wrong settings")
    assert progress.state == S.CANCELLED
    experiment = get_experiment(job, experiment_id)
    assert experiment.state == S.CANCELLED
    assert experiment.failure is None
    assert_all_gone([engine.pid, *tool_pids(pids_file)])
    folders = folders_of(job, experiment_id)
    assert (folders["CameraInit_1"] / "status").exists()
    assert not any(folders[n].exists() for n in folders if n != "CameraInit_1")

    # The next run starts clean, with no --forceStatus, and reuses CameraInit.
    rerun = queue(
        job, library, images, small_policy, **{"FeatureExtraction.describerPreset": "high"}
    )
    quick = make_runner()
    quick.start(job, rerun)
    progress = quick.wait(job, rerun, timeout=30)
    assert progress.state == S.SUCCEEDED
    assert progress.cached == ("CameraInit_1",)


def test_cancel_between_nodes_interrupts_an_engine_launched_with_sigint_ignored(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner(FAKE_SECONDS="0.05", FAKE_GAP="30")
    experiment_id = queue(job, library, images, small_policy)
    # A server started from a non-interactive shell inherits SIGINT ignored.
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        runner.start(job, experiment_id)
    finally:
        signal.signal(signal.SIGINT, previous)
    progress = runner.wait(job, experiment_id, timeout=0)
    while progress.nodes_done < 1:
        progress = runner.wait(job, experiment_id, timeout=0.1)
    engine = engine_info(job, experiment_id)
    assert children_of(engine.pid) == []
    began = time.monotonic()
    progress = runner.cancel(job, experiment_id, reason="stop")
    assert time.monotonic() - began < 10
    assert progress.state == S.CANCELLED
    assert_all_gone([engine.pid])
    # SIGINT leaves SUBMITTED statuses; the runner deleted them.
    for node in plan_of(job, experiment_id)["nodes"][1:]:
        assert not Path(node["folder"]).exists()


def test_a_cancel_racing_a_finished_run_records_success(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner()
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    deadline = time.monotonic() + 30
    while run_is_live(job.paths.run_lock_file):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    request_cancel(run_dir(job, experiment_id), CancelRequest(reason="requested", at=now()))
    assert runner.status(job, experiment_id).state == S.SUCCEEDED


def test_reaching_the_disk_floor_mid_run_cancels_as_out_of_disk(
    job, library, images, small_policy, make_runner, pids_file, free_file
) -> None:
    runner = make_runner(FAKE_SECONDS="0.05", FAKE_SECONDS_FeatureExtraction="30")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    wait_for_node(runner, job, experiment_id, "FeatureExtraction_1")
    free_file.write_text(str(small_policy.free_space_floor - 1))
    progress = runner.wait(job, experiment_id, timeout=30)
    assert progress.state == S.CANCELLED
    experiment = get_experiment(job, experiment_id)
    assert experiment.failure is not None
    assert experiment.failure.failure_class == "out-of-disk"
    assert "floor" in experiment.failure.message
    cancel = json.loads((run_dir(job, experiment_id) / CANCEL_FILE).read_text())
    assert cancel["reason"] == "out-of-disk"
    assert_all_gone(tool_pids(pids_file))
    assert not folders_of(job, experiment_id)["FeatureExtraction_1"].exists()


def test_start_is_refused_below_the_floor(
    job, library, images, small_policy, make_runner, free_file
) -> None:
    experiment_id = queue(job, library, images, small_policy)
    free_file.write_text(str(small_policy.free_space_floor - 1))
    with pytest.raises(RunnerError, match="floor"):
        make_runner().start(job, experiment_id)
    assert get_experiment(job, experiment_id).state == S.QUEUED


def test_start_is_refused_when_an_image_changed(
    job, library, images, small_policy, make_runner
) -> None:
    experiment_id = queue(job, library, images, small_policy)
    images[0].write_bytes(images[0].read_bytes() + b"x")
    with pytest.raises(RunnerError, match="content changed"):
        make_runner().start(job, experiment_id)


def test_a_live_run_with_an_unreadable_plan_is_still_running(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner(FAKE_SECONDS="0.1", FAKE_SECONDS_FeatureExtraction="30")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    plan = run_dir(job, experiment_id) / PLAN_FILE
    hidden = plan.with_name("hidden.json")
    plan.rename(hidden)
    try:
        assert runner.status(job, experiment_id).state == S.RUNNING
    finally:
        hidden.rename(plan)
    assert runner.cancel(job, experiment_id, reason="done").state == S.CANCELLED


def test_a_failing_supervisor_stops_its_engine(
    job, library, images, small_policy, make_runner, pids_file, monkeypatch
) -> None:
    monkeypatch.setenv("FAKE_FREE_RAISE_UNLESS_PID", str(os.getpid()))
    runner = make_runner(FAKE_SECONDS="0.1", FAKE_SECONDS_FeatureExtraction="30")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    progress = runner.wait(job, experiment_id, timeout=30)
    assert progress.state == S.FAILED
    assert_all_gone([engine_info(job, experiment_id).pid, *tool_pids(pids_file)])
    outcome = json.loads((run_dir(job, experiment_id) / "outcome.json").read_text())
    assert "failing on purpose" in outcome["error"]


def test_a_stale_handle_cannot_record_a_run_end(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner()
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    other = Job.open(job.paths.root.parent, job.id)
    other.log_event("agent", "note", "another handle writes")
    while run_is_live(job.paths.run_lock_file):
        time.sleep(0.05)
    # Nobody has recorded the end: the stale handle must say so, not report running forever.
    with pytest.raises(StaleJobError):
        runner.status(job, experiment_id)
    assert get_experiment(other, experiment_id).state == S.RUNNING
    assert runner.status(other, experiment_id).state == S.SUCCEEDED
    # Once another handle has recorded it, the stale one just reads the recorded end.
    assert runner.status(job, experiment_id).state == S.SUCCEEDED


def test_a_supervisor_sent_sigterm_stops_its_engine(
    job, library, images, small_policy, make_runner, pids_file
) -> None:
    runner = make_runner(FAKE_SECONDS="0.1", FAKE_SECONDS_FeatureExtraction="30")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    wait_for_node(runner, job, experiment_id, "FeatureExtraction_1")
    engine = engine_info(job, experiment_id)
    tools = children_of(engine.pid)
    assert send_signal(engine.supervisor_pid, engine.supervisor_start_ticks, signal.SIGTERM)
    assert_all_gone([engine.supervisor_pid, engine.pid, *tools], timeout=15)
    outcome = json.loads((run_dir(job, experiment_id) / "outcome.json").read_text())
    assert "supervisor received signal 15" in outcome["error"]
    assert runner.wait(job, experiment_id, timeout=10).state == S.FAILED


SERVER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    sys.path.insert(0, {tests!r})
    from test_meshroom_runner import fake_prepare
    from reconstruct_anything.engine.meshroom_api import MeshroomInstall
    from reconstruct_anything.experiments import meshroom_runner
    from reconstruct_anything.job import Job
    from reconstruct_anything.storage import StoragePolicy
    if {hang_before_running}:
        def hang(*args, **kwargs):
            print("launched", flush=True)
            time.sleep(600)
        meshroom_runner.mark_running = hang
    policy = StoragePolicy.model_validate_json({policy!r})
    job = Job.open(Path({jobs_root!r}), {job_id!r})
    runner = meshroom_runner.MeshroomRunner(
        policy, install=MeshroomInstall(Path({engine!r}), Path({engine!r})),
        prepare=fake_prepare, poll_seconds=0.05, engine_env={env!r},
        gpu_memory=lambda: None, free_space_probe="fake_disk:free",
    )
    runner.start(job, {experiment_id})
    print("started", flush=True)
    time.sleep(600)
    """
)


def kill_server_mid_run(job, policy, fake_install, experiment_id, env, *, hang=False) -> None:
    script = SERVER.format(
        tests=TESTS,
        policy=policy.model_dump_json(),
        jobs_root=str(job.paths.root.parent),
        job_id=job.id,
        engine=str(fake_install.engine_root),
        env=env,
        experiment_id=experiment_id,
        hang_before_running=hang,
    )
    server = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        assert server.stdout is not None
        assert server.stdout.readline().strip() == ("launched" if hang else "started")
    finally:
        server.send_signal(signal.SIGKILL)
        server.wait()


def test_a_killed_server_reattaches_to_its_run_on_reopen(
    job, library, images, small_policy, fake_install, pids_file, make_runner
) -> None:
    experiment_id = queue(job, library, images, small_policy)
    env = {
        "FAKE_PIDS": str(pids_file),
        "FAKE_SECONDS": "0.1",
        "FAKE_SECONDS_FeatureExtraction": "1.5",
    }
    kill_server_mid_run(job, small_policy, fake_install, experiment_id, env)

    reopened = Job.open(job.paths.root.parent, job.id)
    experiment = get_experiment(reopened, experiment_id)
    assert experiment.state == S.RUNNING
    runner = make_runner()
    reattached = runner.reattach(reopened)
    assert reattached.orphan is None
    (progress,) = reattached.runs
    assert progress.state == S.RUNNING
    progress = runner.wait(reopened, experiment_id, timeout=30)
    assert progress.state == S.SUCCEEDED
    # Reattached, not restarted: one engine, each tool (8 chunks) launched once.
    assert engine_info(reopened, experiment_id).pid == experiment.run.pid
    assert len(tool_pids(pids_file)) == 8


def test_an_orphaned_launch_is_reported_and_stopped_on_request(
    job, library, images, small_policy, fake_install, pids_file, make_runner
) -> None:
    experiment_id = queue(job, library, images, small_policy)
    env = {"FAKE_PIDS": str(pids_file), "FAKE_SECONDS": "30"}
    kill_server_mid_run(job, small_policy, fake_install, experiment_id, env, hang=True)

    reopened = Job.open(job.paths.root.parent, job.id)
    assert get_experiment(reopened, experiment_id).state == S.QUEUED
    # Younger than the launch timeout, it may be a start in progress elsewhere: left alone.
    patient = make_runner(launch_timeout=3600)
    assert patient.reattach(reopened).orphan is None
    assert not patient.stop_orphan(reopened)
    assert not (run_dir(reopened, experiment_id) / CANCEL_FILE).exists()
    with pytest.raises(RunInProgressError) as refused:
        patient.start(reopened, experiment_id)
    assert "stop_orphan" not in str(refused.value)

    time.sleep(1.1)
    runner = make_runner(launch_timeout=1)
    reattached = runner.reattach(reopened)
    assert reattached.runs == ()
    orphan = reattached.orphan
    assert orphan is not None
    assert orphan.experiment == experiment_id
    assert orphan.pid == engine_info(reopened, experiment_id).pid
    with pytest.raises(RunInProgressError, match="stop_orphan"):
        runner.start(reopened, experiment_id)

    supervisor = ProcessInfo.model_validate_json(
        (run_dir(reopened, experiment_id) / SUPERVISOR_FILE).read_text()
    )
    assert runner.stop_orphan(reopened)
    assert_all_gone([orphan.pid, supervisor.pid, *tool_pids(pids_file)])
    assert not runner.stop_orphan(reopened)
    assert runner.reattach(reopened).orphan is None
    runner = make_runner()
    runner.start(reopened, experiment_id)
    assert runner.wait(reopened, experiment_id, timeout=60).state == S.SUCCEEDED


def test_reopen_with_a_dead_engine_records_it_and_cleans_stale_statuses(
    job, library, images, small_policy, make_runner
) -> None:
    runner = make_runner(FAKE_SECONDS="0.1", FAKE_SECONDS_FeatureExtraction="60")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    wait_for_node(runner, job, experiment_id, "FeatureExtraction_1")
    # The host goes down: supervisor, engine and tool all die at once (our own PIDs only).
    engine = engine_info(job, experiment_id)
    victims = [engine.supervisor_pid, engine.pid, *children_of(engine.pid)]
    assert len(victims) == 3
    for pid in victims:
        os.kill(pid, signal.SIGKILL)
    assert_all_gone(victims)
    folders = folders_of(job, experiment_id)
    state = node_status("FeatureExtraction_1", "FeatureExtraction", folders["FeatureExtraction_1"])
    assert state.state == "RUNNING"

    reopened = Job.open(job.paths.root.parent, job.id)
    (progress,) = make_runner().reattach(reopened).runs
    assert progress.state == S.FAILED
    failure = get_experiment(reopened, experiment_id).failure
    assert failure is not None and failure.failure_class == "other"
    assert failure.node == "FeatureExtraction_1"
    assert "RUNNING" in failure.message
    assert folders["CameraInit_1"].exists()
    assert not folders["FeatureExtraction_1"].exists()
    assert not folders["StructureFromMotion_1"].exists()


def test_reopen_without_runs_cleans_stale_statuses(job, make_runner) -> None:
    _status(job.paths.cache_dir / "DepthMap" / "old", "0.status", "RUNNING")
    _status(job.paths.cache_dir / "Meshing" / "old", "status", "SUBMITTED")
    _status(job.paths.cache_dir / "CameraInit" / "kept", "status", "SUCCESS")
    reattached = make_runner().reattach(job)
    assert reattached.runs == () and reattached.orphan is None
    assert sorted(p.parent.name for p in job.paths.cache_dir.glob("*/*")) == ["CameraInit"]


def test_tools_orphaned_by_the_engine_are_stopped(
    job, library, images, small_policy, make_runner, pids_file
) -> None:
    runner = make_runner(FAKE_ORPHAN="1")
    experiment_id = queue(job, library, images, small_policy)
    runner.start(job, experiment_id)
    assert runner.wait(job, experiment_id, timeout=30).state == S.SUCCEEDED
    assert_all_gone(tool_pids(pids_file))


# --- with the engine (enzo) -----------------------------------------------------------------

MINI6 = Path("/home/hamish/datasets/dataset_monstree/mini6")


@pytest.fixture
def engine_job(tmp_path: Path) -> Job:
    from reconstruct_anything.capture import load_image_set, prepare_working_copies
    from reconstruct_anything.capture.curation import create_selection
    from reconstruct_anything.job import BudgetLimits

    data = tmp_path / "mini6"
    data.mkdir()
    for image in sorted(MINI6.glob("*.JPG")):
        (data / image.name).write_bytes(image.read_bytes())
    job = Job.create(
        tmp_path / "jobs",
        prompt="Reconstruct the tree trunk",
        data_path=data,
        name="engine",
        limits=BudgetLimits(max_iterations=10, max_gpu_hours=4.0),
    )
    image_set = load_image_set(data)
    prepare_working_copies(job, image_set)
    create_selection(job, image_set, name="all", reason="every image")
    return job


def queue_engine(
    job: Job, library, stage: Stage, overrides: dict | None = None, policy=None
) -> int:
    from reconstruct_anything.engine.pipeline_config import Override, configure_for_job
    from reconstruct_anything.experiments import Hypothesis, propose_experiment

    ovr = [Override(path=p, value=v, reason="Testing.") for p, v in (overrides or {}).items()]
    record = propose_experiment(
        job,
        lambda: configure_for_job(job, stage, library.compose([]), selection="all", overrides=ovr),
        hypothesis=Hypothesis(change="testing", expectation="it runs"),
        reason="testing",
    )
    start_experiment(
        job,
        record.id,
        estimate(),
        policy=policy,
        reason="testing",
        override_reason="engine test",
        free_space=lambda _: PLENTY,
        job_bytes=0,
    )
    return record.id


def engine_policy(tmp_path: Path, floor: int = 1 * GB) -> StoragePolicy:
    return StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "archive" / "ra",
        archive_mount=tmp_path / "archive",
        free_space_floor=floor,
    )


def compute_runs(job: Job, experiment_id: int) -> int:
    log = job.paths.experiments_dir / str(experiment_id) / "compute.log"
    return log.read_text().count("Nodes to execute")


ENGINE_SERVER = textwrap.dedent(
    """
    import sys, time
    from pathlib import Path
    from reconstruct_anything.experiments.meshroom_runner import MeshroomRunner
    from reconstruct_anything.job import Job
    from reconstruct_anything.storage import StoragePolicy
    job = Job.open(Path({jobs_root!r}), {job_id!r})
    runner = MeshroomRunner(StoragePolicy.model_validate_json({policy!r}), poll_seconds=0.5)
    runner.start(job, {experiment_id})
    print("started", flush=True)
    time.sleep(600)
    """
)


@pytest.mark.engine
def test_engine_run_survives_a_killed_server_and_reports_progress(
    engine_job, library, tmp_path
) -> None:
    policy = engine_policy(tmp_path)
    experiment_id = queue_engine(engine_job, library, Stage.S1, policy=policy)
    script = ENGINE_SERVER.format(
        jobs_root=str(engine_job.paths.root.parent),
        job_id=engine_job.id,
        policy=policy.model_dump_json(),
        experiment_id=experiment_id,
    )
    began = time.monotonic()
    server = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        assert server.stdout is not None
        assert server.stdout.readline().strip() == "started"
        launched = time.monotonic() - began
    finally:
        server.send_signal(signal.SIGKILL)
        server.wait()

    job = Job.open(engine_job.paths.root.parent, engine_job.id)
    runner = MeshroomRunner(policy, poll_seconds=0.5)
    (progress,) = runner.reattach(job).runs
    assert progress.state == S.RUNNING
    progress = runner.wait(job, experiment_id, timeout=8)
    assert progress.state == S.RUNNING
    assert progress.current_node is not None
    assert progress.log_excerpt
    print(f"launch {launched:.1f} s; at 8 s: {progress.current_node} {progress.nodes_done}/7")

    progress = runner.wait(job, experiment_id, timeout=300)
    assert progress.state == S.SUCCEEDED, progress
    assert progress.nodes_done == progress.nodes_total == 7
    experiment = get_experiment(job, experiment_id)
    assert engine_info(job, experiment_id).pid == experiment.run.pid
    assert compute_runs(job, experiment_id) == 1
    print(f"S1 {time.monotonic() - began:.1f} s; {dict(experiment.result.node_seconds)}")

    child = queue_engine(
        job,
        library,
        Stage.S1,
        {"StructureFromMotion.minNumberOfObservationsForTriangulation": 3},
        policy=policy,
    )
    runner.start(job, child)
    progress = runner.wait(job, child, timeout=300)
    assert progress.state == S.SUCCEEDED
    assert progress.cached == (
        "CameraInit_1",
        "FeatureExtraction_1",
        "ImageMatching_1",
        "FeatureMatching_1",
    )
    assert get_experiment(job, child).result.reused_nodes == progress.cached


@pytest.mark.engine
def test_engine_cancel_stops_the_tool_and_the_next_run_starts_clean(
    engine_job, library, tmp_path
) -> None:
    policy = engine_policy(tmp_path)
    runner = MeshroomRunner(policy, poll_seconds=0.5)
    experiment_id = queue_engine(
        engine_job, library, Stage.S1, {"FeatureExtraction.describerPreset": "ultra"}, policy
    )
    runner.start(engine_job, experiment_id)
    progress = runner.wait(engine_job, experiment_id, timeout=0)
    deadline = time.monotonic() + 60
    while progress.current_node != "FeatureExtraction_1" and time.monotonic() < deadline:
        progress = runner.wait(engine_job, experiment_id, timeout=0.5)
    time.sleep(3)
    engine = engine_info(engine_job, experiment_id)
    tools = children_of(engine.pid)
    assert len(tools) == 1
    print("tool:", Path(f"/proc/{tools[0]}/comm").read_text().strip())
    began = time.monotonic()
    progress = runner.cancel(engine_job, experiment_id, reason="testing cancel")
    print(f"cancel took {time.monotonic() - began:.1f} s")
    assert progress.state == S.CANCELLED
    assert_all_gone([engine.pid, *tools])
    statuses = [
        node_status(f.name, f.parent.name, f).state for f in engine_job.paths.cache_dir.glob("*/*")
    ]
    assert statuses == ["SUCCESS"]  # CameraInit only

    rerun = queue_engine(
        engine_job, library, Stage.S1, {"FeatureExtraction.describerPreset": "low"}, policy
    )
    runner.start(engine_job, rerun)
    progress = runner.wait(engine_job, rerun, timeout=300)
    assert progress.state == S.SUCCEEDED, progress
    assert progress.cached == ("CameraInit_1",)


@pytest.mark.engine
def test_engine_run_reaching_the_disk_floor_is_cancelled_as_out_of_disk(
    engine_job, library, tmp_path
) -> None:
    from reconstruct_anything.storage.policy import disk_free

    floor = disk_free(tmp_path) - 15 * 2**20
    policy = engine_policy(tmp_path, floor)
    experiment_id = queue_engine(engine_job, library, Stage.S1, policy=policy)
    runner = MeshroomRunner(policy, poll_seconds=0.5)
    runner.start(engine_job, experiment_id)
    progress = runner.wait(engine_job, experiment_id, timeout=300)
    assert progress.state == S.CANCELLED, progress
    experiment = get_experiment(engine_job, experiment_id)
    assert experiment.failure is not None
    assert experiment.failure.failure_class == "out-of-disk"
    print(experiment.failure.message, progress.result)
    assert all(
        node_status(f.name, f.parent.name, f).state == "SUCCESS"
        for f in engine_job.paths.cache_dir.glob("*/*")
    )


@pytest.mark.engine
@pytest.mark.gpu
def test_engine_forced_out_of_gpu_memory_is_classified_and_not_retried(
    engine_job, library, tmp_path
) -> None:
    from reconstruct_anything.experiments.meshroom_runner import nvidia_smi_memory

    memory = nvidia_smi_memory()
    if memory is None or memory[1] < 1.5 * GIB:
        pytest.skip(f"needs 1.5 GiB of free VRAM, nvidia-smi says {memory}")
    policy = engine_policy(tmp_path)
    experiment_id = queue_engine(
        engine_job,
        library,
        Stage.S3,
        {
            "DepthMap.downscale": 1,
            "DepthMap.tiling.tileBufferWidth": 2000,
            "DepthMap.tiling.tileBufferHeight": 2000,
            "DepthMap.sgm.sgmMaxDepths": 5000,
        },
        policy,
    )
    runner = MeshroomRunner(policy, poll_seconds=0.5)
    runner.start(engine_job, experiment_id)
    progress = runner.wait(engine_job, experiment_id, timeout=600)
    assert progress.state == S.FAILED, progress
    failure = get_experiment(engine_job, experiment_id).failure
    assert failure is not None
    assert failure.failure_class == "out-of-gpu-memory"
    assert failure.node == "DepthMap_1"
    assert any("low-vram" in r for r in failure.remedies)
    print(failure.message, f"free VRAM before: {memory[1] / GIB:.2f} GiB")
    time.sleep(3)
    assert get_experiment(engine_job, experiment_id).state == S.FAILED
    assert compute_runs(engine_job, experiment_id) == 1
