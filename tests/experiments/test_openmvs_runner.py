"""The OpenMVS dense engine behind the Runner port (Task 32).

Without the engine or Docker, against `fake_meshroom.py` and `fake_docker.py`: an OpenMVS run
computes the Meshroom nodes it needs and then each OpenMVS tool in its own write-once folder, in
containers with relative paths; children reuse cached folders; cancel stops the container and
leaves nothing running; failures are classified; outputs are found and read in the SfM frame;
the run plan lists every folder for pruning. The `engine` test runs the real image on enzo.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from experiment_helpers import GB, config, estimate, propose
from fake_engine import TESTS, fake_docker, fake_prepare, stop_leftover_engines
from fake_engine import fake_install as make_fake_install
from openmvs_fixtures import undistorted_images, with_observations
from synthetic_scene import synthetic_scene
from synthetic_solve import Solve

from reconstruct_anything.engine.openmvs.catalogue import load_openmvs_catalogue
from reconstruct_anything.engine.openmvs.runner import (
    CONTAINERS_FILE,
    DRIVER_FILE,
    Driver,
    DriverPlan,
    DriverStep,
    OpenMVSImageError,
    OpenMVSRunner,
    check_image,
    docker_image,
    kill_containers,
    link_inputs,
    make_opaque,
    option_value,
    stop_driver,
    tool_arguments,
)
from reconstruct_anything.engine.stages import OPENMVS_PIPELINE, Stage
from reconstruct_anything.evaluation.metrics import run_metrics
from reconstruct_anything.evaluation.outputs import locate_outputs, read_run_mesh, run_folders
from reconstruct_anything.experiments import ExperimentState, get_experiment, start_experiment
from reconstruct_anything.experiments._procs import proc_stat, run_is_live, send_signal
from reconstruct_anything.experiments.cost_model import CostModel, load_cost_seed
from reconstruct_anything.experiments.runner import RunnerError
from reconstruct_anything.experiments.supervisor import (
    ENGINE_FILE,
    PLAN_FILE,
    SUPERVISOR_FILE,
    EngineInfo,
    ProcessInfo,
    RunPlan,
)
from reconstruct_anything.job import Job
from reconstruct_anything.render.cameras import load_cameras
from reconstruct_anything.storage import StoragePolicy
from reconstruct_anything.storage.references import run_plan_folders

S = ExperimentState
PLENTY = 500 * GB
GIB = 2**30
OPENMVS_NODES = tuple(n.name for n in OPENMVS_PIPELINE if n.phase is Stage.S3)
CATALOGUE = load_openmvs_catalogue()


@pytest.fixture(autouse=True)
def stop_leftovers(tmp_path: Path):
    yield
    stop_leftover_engines(tmp_path)


@pytest.fixture
def solve_files(tmp_path: Path) -> tuple[Path, Path]:
    """An SfM JSON and its undistorted EXRs for the fake converts and PrepareDenseScene."""
    solve = Solve(synthetic_scene(cameras=4), tmp_path / "solve")
    cameras = load_cameras(solve.sfm_json)
    with_observations(solve, cameras)
    sfm = tmp_path / "copy-sfm"
    sfm.mkdir()
    (sfm / "sfm.json").write_bytes(solve.sfm_json.read_bytes())
    undistorted_images(tmp_path / "copy-pds", cameras)
    return sfm, tmp_path / "copy-pds"


@pytest.fixture
def docker_state(tmp_path: Path, monkeypatch) -> Path:
    state = tmp_path / "docker-state"
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(state))
    monkeypatch.setenv("FAKE_DOCKER_LABEL", CATALOGUE.build.label)
    return state


@pytest.fixture
def make_runner(tmp_path: Path, solve_files, docker_state, monkeypatch):
    free = tmp_path / "free.txt"
    free.write_text(str(PLENTY))
    monkeypatch.setenv("FAKE_FREE_FILE", str(free))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([TESTS, os.environ.get("PYTHONPATH", "")]))
    sfm, pds = solve_files
    policy = StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "archive" / "ra",
        archive_mount=tmp_path / "archive",
        free_space_floor=1 * GB,
    )
    install = make_fake_install(tmp_path / "fake-engine")
    docker = fake_docker(tmp_path / "fake-docker")

    def make(**env: str) -> OpenMVSRunner:
        return OpenMVSRunner(
            policy,
            install=install,
            prepare=fake_prepare,
            poll_seconds=0.05,
            cancel_timeout=20,
            engine_env={
                "FAKE_COPY_ConvertSfMFormat": str(sfm),
                "FAKE_COPY_PrepareDenseScene": str(pds),
                "FAKE_SECONDS": "0.02",
                **env,
            },
            gpu_memory=lambda: (1 * GIB, 3 * GIB),
            free_space_probe="fake_disk:free",
            docker=str(docker),
            max_threads=4,
        )

    make.policy = policy  # type: ignore[attr-defined]
    return make


def queue(job: Job, library, images, policy, stage=Stage.S3, overrides=None, parent=None) -> int:
    record = propose(
        job, config(library, images, stage, overrides, dense_engine="openmvs"), parent=parent
    )
    start_experiment(
        job,
        record.id,
        estimate(),
        policy=policy,
        reason="testing",
        free_space=lambda _: PLENTY,
        job_bytes=0,
        override_reason="testing",
    )
    return record.id


def tool_args(call: dict) -> list[str]:
    """The tool and its arguments: everything after the image."""
    argv = call["argv"]
    return argv[argv.index(CATALOGUE.build.image) + 1 :]


def calls(state: Path) -> list[dict]:
    path = state / "calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run_dir(job: Job, experiment_id: int) -> Path:
    return job.paths.experiments_dir / str(experiment_id)


def plan_of(job: Job, experiment_id: int) -> RunPlan:
    return RunPlan.model_validate_json((run_dir(job, experiment_id) / PLAN_FILE).read_text())


# --- the run --------------------------------------------------------------------------------


def test_an_openmvs_run_computes_meshroom_then_each_tool(
    job, library, images, make_runner, docker_state
) -> None:
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)

    runner.start(job, experiment_id, reason="test")
    progress = runner.wait(job, experiment_id, timeout=60)

    assert progress.state == S.SUCCEEDED, progress
    result = progress.result
    assert result.stage_reached == Stage.S3
    assert result.computed_nodes[-4:] == OPENMVS_NODES
    assert "PrepareDenseScene_1" in result.computed_nodes
    assert "DepthMap_1" not in result.computed_nodes
    assert all(dict(result.node_seconds)[n] > 0 for n in OPENMVS_NODES)
    plan = plan_of(job, experiment_id)
    assert plan.driver == "openmvs"
    # Each tool ran in its own folder, named by its fingerprint, with relative paths only.
    assert [tool_args(c)[0] for c in calls(docker_state)] == [
        "InterfaceCOLMAP",
        "DensifyPointCloud",
        "ReconstructMesh",
        "RefineMesh",
    ]
    for call, node in zip(calls(docker_state), OPENMVS_NODES, strict=True):
        folder = Path(call["workdir"])
        assert folder == Path({n.name: n.folder for n in plan.nodes}[node])
        assert folder.name == job_fingerprint(job, experiment_id, node)
        argv = call["argv"]
        assert argv[:3] == ["--rm", "--init", "--name"]
        assert not any(a.startswith("/") for a in tool_args(call))
    names = (run_dir(job, experiment_id) / CONTAINERS_FILE).read_text().split()
    assert names == [c["name"] for c in calls(docker_state)]
    assert all(n.startswith(f"ra-openmvs-{job.id}-{experiment_id}-") for n in names)


def job_fingerprint(job: Job, experiment_id: int, node: str) -> str:
    return get_experiment(job, experiment_id).record.configuration.fingerprints_by_node[node]


def test_inputs_are_linked_from_upstream_folders(job, library, images, make_runner) -> None:
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)
    runner.start(job, experiment_id, reason="test")
    assert runner.wait(job, experiment_id, timeout=60).state == S.SUCCEEDED
    folders = run_folders(run_dir(job, experiment_id))
    refine = folders["RefineMesh_1"]
    for name in ("images", "scene_dense.mvs", "mesh.ply"):
        link = refine / name
        assert link.is_symlink() and not os.readlink(link).startswith("/")
    assert (refine / "images").resolve() == folders["OpenMVSExport_1"] / "images"
    assert (folders["OpenMVSExport_1"] / "sparse" / "cameras.txt").is_file()


def test_the_run_plan_lists_every_folder_for_pruning(job, library, images, make_runner) -> None:
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)
    runner.start(job, experiment_id, reason="test")
    assert runner.wait(job, experiment_id, timeout=60).state == S.SUCCEEDED
    folders = run_plan_folders(job, experiment_id)
    assert folders is not None
    types = {Path(f).parts[-2] for f in folders}
    assert {"OpenMVSExport", "DensifyPointCloud", "ReconstructMesh", "RefineMesh"} <= types
    assert "PrepareDenseScene" in types and "DepthMap" not in types


def test_a_child_reuses_the_cached_folders(job, library, images, make_runner, docker_state) -> None:
    runner = make_runner()
    first = queue(job, library, images, make_runner.policy)
    runner.start(job, first, reason="test")
    assert runner.wait(job, first, timeout=60).state == S.SUCCEEDED
    before = len(calls(docker_state))

    overrides = {"RefineMesh.scales": 1}
    child = queue(job, library, images, make_runner.policy, overrides=overrides, parent=first)
    runner.start(job, child, reason="test")
    progress = runner.wait(job, child, timeout=60)

    assert progress.state == S.SUCCEEDED
    assert progress.result.computed_nodes == ("RefineMesh_1",)
    driver = json.loads((run_dir(job, child) / DRIVER_FILE).read_text())
    assert driver["meshroom_command"] is None
    new_calls = calls(docker_state)[before:]
    assert [tool_args(c)[0] for c in new_calls] == ["RefineMesh"]
    assert "--scales" in new_calls[0]["argv"]


def test_texturing_writes_an_opaque_material(job, library, images, make_runner) -> None:
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy, stage=Stage.S4)
    runner.start(job, experiment_id, reason="test")
    assert runner.wait(job, experiment_id, timeout=60).state == S.SUCCEEDED
    mtl = run_folders(run_dir(job, experiment_id))["TextureMesh_1"] / "textured.mtl"
    text = mtl.read_text()
    assert "Tr " not in text and "d 1.000000" in text


def test_a_failing_tool_fails_the_run_at_its_node(job, library, images, make_runner, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_FAIL", "ReconstructMesh")
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)
    runner.start(job, experiment_id, reason="test")
    progress = runner.wait(job, experiment_id, timeout=60)
    assert progress.state == S.FAILED
    assert progress.failure.node == "ReconstructMesh_1"
    assert "fake ReconstructMesh failed" in progress.log_excerpt
    folders = run_folders(run_dir(job, experiment_id))
    # The failed node's folder is cleaned; the finished ones are kept for the next run.
    assert not folders["ReconstructMesh_1"].exists()
    assert (folders["DensifyPointCloud_1"] / "status").is_file()


def test_cancel_stops_the_container_and_leaves_nothing(
    job, library, images, make_runner, docker_state, monkeypatch
) -> None:
    monkeypatch.setenv("FAKE_DOCKER_SECONDS_DensifyPointCloud", "60")
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)
    runner.start(job, experiment_id, reason="test")
    deadline = 30.0
    progress = runner.wait(job, experiment_id, timeout=0)
    while progress.current_node != "DensifyPointCloud_1":
        progress = runner.wait(job, experiment_id, timeout=0.1)
        deadline -= 0.1
        assert deadline > 0, progress

    progress = runner.cancel(job, experiment_id, reason="test")

    assert progress.state == S.CANCELLED
    (container,) = [c["name"] for c in calls(docker_state) if "DensifyPointCloud" in c["argv"]]
    pid = int((docker_state / container).read_text())
    assert not Path(f"/proc/{pid}").exists() or "Z" in Path(f"/proc/{pid}/stat").read_text()
    assert kill_containers([container], docker=runner.docker) == []
    folder = run_folders(run_dir(job, experiment_id))["DensifyPointCloud_1"]
    assert not folder.exists()


def test_a_missing_or_other_image_is_refused(job, library, images, make_runner, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_LABEL", "v2.3.0 0000 cuda=OFF")
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)
    with pytest.raises(RunnerError, match="rebuild the image"):
        runner.start(job, experiment_id, reason="test")
    monkeypatch.setenv("FAKE_DOCKER_NO_IMAGE", "1")
    with pytest.raises(RunnerError, match="no local Docker image"):
        runner.start(job, experiment_id, reason="test")


def test_outputs_are_read_in_the_sfm_frame(job, library, images, make_runner) -> None:
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy, stage=Stage.S4)
    runner.start(job, experiment_id, reason="test")
    assert runner.wait(job, experiment_id, timeout=60).state == S.SUCCEEDED
    outputs = locate_outputs(run_folders(run_dir(job, experiment_id)))

    assert outputs.engine == "openmvs" and outputs.mesh_frame == "sfm"
    mesh = read_run_mesh(outputs)
    # fake_docker's triangle is (0,0,0) (1,0,0) (0,1,0): no OBJ flip.
    assert mesh.vertices.tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    metrics = run_metrics(run_dir(job, experiment_id))
    headline = dict(metrics.headline())
    assert headline["dense_points"] == 3
    assert headline["mesh_triangles"] == 1
    assert "untextured_face_share" in headline or any(
        name == "texture" for name, _ in metrics.absent
    )


def test_the_cost_model_learns_each_tool(job, library, images, make_runner) -> None:
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)
    runner.start(job, experiment_id, reason="test")
    assert runner.wait(job, experiment_id, timeout=60).state == S.SUCCEEDED
    experiment = get_experiment(job, experiment_id)
    model = CostModel(seed=load_cost_seed())

    observed = model.observe(experiment.record.configuration, experiment.result, megapixels=0.003)
    learned = model.with_history(observed)
    estimate_run = learned.estimate_run(experiment.record.configuration, megapixels=0.003)

    assert {o.node for o in observed.nodes} >= set(OPENMVS_NODES)
    by_node = {n.node: n for n in estimate_run.nodes}
    assert all(by_node[n].observations == 1 for n in OPENMVS_NODES)
    assert by_node["DensifyPointCloud_1"].stage == Stage.S3


# --- pure helpers ---------------------------------------------------------------------------


def step(tool: str, folder: Path, upstream: Path, **options: str) -> DriverStep:
    return DriverStep(
        node=f"{tool}_1",
        tool=tool,
        folder=str(folder),
        inputs=(("input", str(upstream)),),
        options=tuple(options.items()),
    )


def test_tool_arguments_are_relative(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    densify = step(
        "DensifyPointCloud", cache / "DensifyPointCloud" / "b", cache / "OpenMVSExport" / "a"
    )
    texture = step("TextureMesh", cache / "TextureMesh" / "d", cache / "RefineMesh" / "c")

    assert tool_arguments(densify, 6) == [
        "DensifyPointCloud",
        "-i",
        "scene.mvs",
        "-o",
        "scene_dense.mvs",
        "--max-threads",
        "6",
    ]
    assert tool_arguments(texture, None) == [
        "TextureMesh",
        "-i",
        "scene_dense.mvs",
        "-m",
        "refined.ply",
        "-o",
        "textured.mvs",
        "--export-type",
        "obj",
    ]


def test_option_values_parse_as_written() -> None:
    assert option_value(True) == "1"
    assert option_value(2.0) == "2"
    assert option_value(0.25) == "0.25"
    assert option_value(3) == "3"


def test_links_are_relative_and_reach_the_export_images(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    export = cache / "OpenMVSExport" / "a"
    (export / "images").mkdir(parents=True)
    (export / "scene.mvs").write_text("x")
    densify = cache / "DensifyPointCloud" / "b"
    densify.mkdir(parents=True)
    link_inputs(step("DensifyPointCloud", densify, export))
    (densify / "scene_dense.mvs").write_text("y")
    (densify / "scene_dense.ply").write_text("z")
    mesh = cache / "ReconstructMesh" / "c"
    mesh.mkdir(parents=True)

    link_inputs(step("ReconstructMesh", mesh, densify))

    assert os.readlink(mesh / "images") == "../../OpenMVSExport/a/images"
    assert (mesh / "scene_dense.mvs").read_text() == "y"
    (mesh / "mesh.ply").write_text("m")
    refine = cache / "RefineMesh" / "d"
    refine.mkdir(parents=True)

    link_inputs(step("RefineMesh", refine, mesh))

    # The dense scene links to the folder that wrote it, not through ReconstructMesh's link.
    assert os.readlink(refine / "scene_dense.mvs") == "../../DensifyPointCloud/b/scene_dense.mvs"
    assert os.readlink(refine / "mesh.ply") == "../../ReconstructMesh/c/mesh.ply"


def test_make_opaque_replaces_openmvs_transparency(tmp_path: Path) -> None:
    mtl = tmp_path / "t.mtl"
    mtl.write_text("newmtl material_0\nKd 1 1 1\nTr 1.000000\nmap_Kd t.jpg\n")
    make_opaque(mtl)
    assert mtl.read_text() == "newmtl material_0\nd 1.000000\nKd 1 1 1\nmap_Kd t.jpg\n"


def test_only_this_projects_containers_are_killed(tmp_path: Path, docker_state) -> None:
    docker = fake_docker(tmp_path / "d")
    assert kill_containers(["someone-elses", "ra-openmvs-never-ran"], docker=str(docker)) == []
    assert not (docker_state / "killed.txt").exists()


# --- containers that outlive the CLI --------------------------------------------------------


@pytest.fixture
def dockerd(tmp_path: Path, docker_state: Path):
    """fake_docker's daemon, started here (outside any runner process tree) as dockerd is."""
    docker_state.mkdir(parents=True, exist_ok=True)
    (docker_state / "daemon").mkdir()
    env = {**os.environ, "FAKE_DOCKER_SECONDS_DensifyPointCloud": "60"}
    daemon = subprocess.Popen(
        [sys.executable, str(Path(TESTS) / "fake_docker.py"), "daemon"], env=env
    )
    yield docker_state
    for pid_file in docker_state.glob("ra-openmvs-*"):
        if pid_file.suffix:
            continue
        pid = int(pid_file.read_text())
        stat = proc_stat(pid)
        if stat is not None and stat.state not in "ZX":
            send_signal(pid, stat.start_ticks, signal.SIGKILL)
    daemon.kill()
    daemon.wait()


def running(state: Path, name: str) -> bool:
    stat = proc_stat(int((state / name).read_text()))
    return stat is not None and stat.state not in "ZX"


def wait_until(condition, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def test_a_driver_ignoring_sigterm_is_killed_and_its_container_after(
    tmp_path: Path, dockerd: Path
) -> None:
    docker = fake_docker(tmp_path / "d")
    name = "ra-openmvs-job-1-densifypointcloud_1-abc123"
    work = tmp_path / "work"
    work.mkdir()
    cli = subprocess.Popen(
        [
            str(docker),
            "run",
            "--rm",
            "--init",
            "--name",
            name,
            "-w",
            str(work),
            "image",
            "DensifyPointCloud",
            "-i",
            "scene.mvs",
            "-o",
            "scene_dense.mvs",
        ]
    )
    wait_until(lambda: (dockerd / name).exists())
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / CONTAINERS_FILE).write_text(name + "\n")
    (run_dir / DRIVER_FILE).write_text(
        DriverPlan(
            job="job",
            experiment=1,
            steps=(),
            docker=str(docker),
            image="i",
            cache_dir=str(tmp_path),
        ).model_dump_json()
    )
    driver = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
        ]
    )
    time.sleep(0.3)
    stat = proc_stat(driver.pid)

    exited = stop_driver(run_dir, driver.pid, stat.start_ticks, timeout=1.0)

    assert not exited  # it ignored SIGTERM and needed SIGKILL
    driver.wait(timeout=5)
    assert driver.returncode == -signal.SIGKILL
    assert not running(dockerd, name)
    assert (dockerd / "killed.txt").read_text().split() == [name]
    cli.wait(timeout=10)


def _start_slow(job, library, images, make_runner, dockerd):
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)
    runner.start(job, experiment_id, reason="test")
    wait_until(lambda: runner.status(job, experiment_id).current_node == "DensifyPointCloud_1")

    def densify_names() -> list[str]:
        return [c["name"] for c in calls(dockerd) if "DensifyPointCloud" in c["argv"]]

    wait_until(lambda: densify_names() and (dockerd / densify_names()[0]).exists())
    (name,) = densify_names()
    return runner, experiment_id, name


def _kill_supervisor_and_driver(job: Job, experiment_id: int) -> None:
    folder = run_dir(job, experiment_id)
    supervisor = ProcessInfo.model_validate_json((folder / SUPERVISOR_FILE).read_text())
    engine = EngineInfo.model_validate_json((folder / ENGINE_FILE).read_text())
    for pid, ticks in ((supervisor.pid, supervisor.start_ticks), (engine.pid, engine.start_ticks)):
        send_signal(pid, ticks, signal.SIGKILL)
    wait_until(lambda: not run_is_live(job.paths.run_lock_file))


def test_reattach_kills_an_orphaned_container_before_cleaning(
    job, library, images, make_runner, dockerd
) -> None:
    runner, experiment_id, name = _start_slow(job, library, images, make_runner, dockerd)
    densify = run_folders(run_dir(job, experiment_id))["DensifyPointCloud_1"]
    _kill_supervisor_and_driver(job, experiment_id)
    assert running(dockerd, name)

    reattached = runner.reattach(job)

    (progress,) = reattached.runs
    assert progress.state == S.FAILED
    assert not running(dockerd, name)
    assert not densify.exists()
    assert progress.result.warnings == ()


def test_a_container_that_survives_its_kill_keeps_its_folder(
    job, library, images, make_runner, dockerd, monkeypatch
) -> None:
    runner, experiment_id, name = _start_slow(job, library, images, make_runner, dockerd)
    densify = run_folders(run_dir(job, experiment_id))["DensifyPointCloud_1"]
    _kill_supervisor_and_driver(job, experiment_id)
    monkeypatch.setenv("FAKE_DOCKER_KILL_FAILS", "1")

    (progress,) = runner.reattach(job).runs

    assert running(dockerd, name)
    assert densify.exists()  # never deleted under a live container
    assert any(name in w and "may still be running" in w for w in progress.result.warnings)
    runner.reattach(job)
    assert densify.exists()
    other = queue(job, library, images, make_runner.policy, overrides={"RefineMesh.scales": 1})
    with pytest.raises(RunnerError, match="may still be running"):
        runner.start(job, other, reason="test")
    monkeypatch.delenv("FAKE_DOCKER_KILL_FAILS")
    assert kill_containers([name], docker=runner.docker) == []
    runner.reattach(job)  # the next pass under the run lock cleans it
    assert not densify.exists()


# --- docker's answers -----------------------------------------------------------------------


def test_docker_problems_are_told_apart(tmp_path: Path, monkeypatch, docker_state) -> None:
    docker = str(fake_docker(tmp_path / "d"))
    with pytest.raises(OpenMVSImageError, match="not installed"):
        docker_image(str(tmp_path / "no-docker"), "image")
    monkeypatch.setenv("FAKE_DOCKER_DAEMON_DOWN", "1")
    with pytest.raises(OpenMVSImageError, match="Cannot connect to the Docker daemon"):
        docker_image(docker, "image")
    monkeypatch.delenv("FAKE_DOCKER_DAEMON_DOWN")
    monkeypatch.setenv("FAKE_DOCKER_NO_IMAGE", "1")
    assert docker_image(docker, "image") is None
    monkeypatch.delenv("FAKE_DOCKER_NO_IMAGE")
    facts = docker_image(docker, "image")
    assert facts.id == "sha256:fake"
    assert facts.labels["org.reconstruct-anything.openmvs"] == CATALOGUE.build.label


def test_another_image_id_of_the_same_build_is_a_warning(
    job, library, images, make_runner, monkeypatch
) -> None:
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_ID", "sha256:" + "1" * 64)
    runner = make_runner()
    experiment_id = queue(job, library, images, make_runner.policy)
    runner.start(job, experiment_id, reason="test")
    assert runner.wait(job, experiment_id, timeout=60).state == S.SUCCEEDED
    driver = json.loads((run_dir(job, experiment_id) / DRIVER_FILE).read_text())
    assert "not the sha256:" in driver["warnings"][0]
    assert "warning: image" in (run_dir(job, experiment_id) / "compute.log").read_text()
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_ID", CATALOGUE.build.image_id)
    assert check_image(CATALOGUE, CATALOGUE.build.image, docker=runner.docker) == ()


# --- the driver in-process ------------------------------------------------------------------


@pytest.fixture
def keep_signals():
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    yield
    for s, handler in saved.items():
        signal.signal(s, handler)


def test_an_unexpected_driver_error_marks_the_node_error(tmp_path: Path, keep_signals) -> None:
    cache = tmp_path / "cache"
    export = cache / "OpenMVSExport" / "a"
    export.mkdir(parents=True)
    (export / "images").mkdir()
    (export / "scene.mvs").write_text("x")
    densify = cache / "DensifyPointCloud" / "b"
    plan = DriverPlan(
        job="job",
        experiment=1,
        steps=(step("DensifyPointCloud", densify, export),),
        image="i",
        cache_dir=str(cache),
    )

    def broken_popen(*args, **kwargs):
        raise RuntimeError("docker exploded")

    run = tmp_path / "run"
    run.mkdir()
    assert Driver(run, plan, popen=broken_popen).run() == 1

    status = json.loads((densify / "status").read_text())
    assert status["status"] == "ERROR"
    assert "RuntimeError: docker exploded" in (densify / "log").read_text()


class FakeCli:
    def __init__(self) -> None:
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout=None):
        return 0


def test_a_cancel_before_the_container_exists_stops_the_cli(tmp_path: Path, docker_state) -> None:
    plan = DriverPlan(
        job="job",
        experiment=1,
        steps=(),
        image="i",
        cache_dir=str(tmp_path),
        docker=str(fake_docker(tmp_path / "d")),
    )
    driver = Driver(tmp_path, plan)
    driver.container = "ra-openmvs-job-1-x-not-created-yet"
    driver.process = FakeCli()

    driver._stop_child()

    assert driver.process.terminated
