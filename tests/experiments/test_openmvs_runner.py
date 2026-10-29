"""The OpenMVS dense engine behind the Runner port (Task 32).

Without the engine or Docker, against `fake_meshroom.py` and `fake_docker.py`: an OpenMVS run
computes the Meshroom nodes it needs and then each OpenMVS tool in its own write-once folder, in
containers with relative paths; children reuse cached folders; cancel stops the container and
leaves nothing running; failures are classified; outputs are found and read in the SfM frame;
the run plan lists every folder for pruning. The `engine` test runs the real image on enzo.
"""

import json
import os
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
    DriverStep,
    OpenMVSRunner,
    kill_containers,
    link_inputs,
    make_opaque,
    option_value,
    tool_arguments,
)
from reconstruct_anything.engine.stages import OPENMVS_PIPELINE, Stage
from reconstruct_anything.evaluation.metrics import run_metrics
from reconstruct_anything.evaluation.outputs import locate_outputs, read_run_mesh, run_folders
from reconstruct_anything.experiments import ExperimentState, get_experiment, start_experiment
from reconstruct_anything.experiments.cost_model import CostModel, load_cost_seed
from reconstruct_anything.experiments.runner import RunnerError
from reconstruct_anything.experiments.supervisor import PLAN_FILE, RunPlan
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
