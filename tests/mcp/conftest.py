import functools
import json
from contextlib import nullcontext
from pathlib import Path

import pytest
from mcp_client import McpClient
from PIL import Image
from runs import ENGINE_UID, PRUNING_UID, FakeRunner, roomy_gpu
from splat import SplatRenderer
from synthetic_scene import SyntheticScene, synthetic_scene

from reconstruct_anything.engine.graph_writer import PreparedProject
from reconstruct_anything.engine.meshroom_api import MeshroomInstall, ResolvedGraph
from reconstruct_anything.engine.recipes import RecipeLibrary, load_recipe_library
from reconstruct_anything.engine.stages import NODES
from reconstruct_anything.experiments.cost_model import GpuMemory
from reconstruct_anything.experiments.meshroom_runner import MeshroomRunner
from reconstruct_anything.experiments.service import ExperimentService
from reconstruct_anything.mcp import Services, build_server
from reconstruct_anything.storage import StoragePolicy

GB = 10**9


def cache_prepare(
    configuration, directory: Path, cache_dir: Path, *, install=None, uid_length=PRUNING_UID
):
    """Graph preparation without the engine: every node's folder is
    `cache/<type>/<fingerprint[:uid_length]>`."""
    fingerprints = configuration.fingerprints_by_node
    graph_file, project_file = directory / "graph.mg", directory / "project.mg"
    graph_file.write_text("{}")
    project_file.write_text(json.dumps({"graph": {}}))
    return PreparedProject(
        graph_file=graph_file,
        project_file=project_file,
        resolved=ResolvedGraph(
            uids={n: fingerprints[n][:uid_length] for n in configuration.nodes},
            folders={
                n: cache_dir / NODES[n].type / fingerprints[n][:uid_length]
                for n in configuration.nodes
            },
        ),
    )


def no_gpu_probe() -> GpuMemory:
    raise AssertionError("proposing must not probe the GPU")


@pytest.fixture(scope="session")
def library() -> RecipeLibrary:
    return load_recipe_library()


@pytest.fixture
def policy(tmp_path: Path) -> StoragePolicy:
    return StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "archive" / "ra",
        archive_mount=tmp_path / "archive",
        free_space_floor=1 * GB,
    )


@pytest.fixture
def jobs_root(tmp_path: Path) -> Path:
    return tmp_path / "jobs"


@pytest.fixture
def make_services(tmp_path: Path, policy: StoragePolicy, jobs_root: Path, library):
    """Services over a fake engine; `runner` builds the runner from the policy, install and
    prepare (default: a Meshroom runner that never finds an engine)."""

    def make(*, uid_length=PRUNING_UID, runner=None, probe=no_gpu_probe, **options) -> Services:
        install = MeshroomInstall(
            engine_root=tmp_path / "no-engine", source_tag=tmp_path / "no-src"
        )
        prepare = functools.partial(cache_prepare, uid_length=uid_length)
        if runner is None:
            # "test" is the host `pruning_job` records its runs on.
            built = MeshroomRunner(policy, install=install, prepare=prepare, hostname="test")
        else:
            built = runner(policy, install, prepare)
        experiments = ExperimentService(
            policy,
            built,
            jobs_root=jobs_root,
            library=library,
            prepare=prepare,
            install=install,
            probe=probe,
        )
        return Services(policy=policy, experiments=experiments, **options)

    return make


@pytest.fixture
def services(make_services) -> Services:
    return make_services()


@pytest.fixture(scope="session")
def fake_scene() -> SyntheticScene:
    return synthetic_scene(cameras=6)


@pytest.fixture
def engine_services(make_services, fake_scene: SyntheticScene, tmp_path: Path) -> Services:
    """Services whose runs finish with outputs (`runs.FakeRunner`), on 40-character uids, with
    the CPU stand-in renderer; a module uses them by overriding `services`."""

    def build(policy, install, prepare) -> FakeRunner:
        return FakeRunner(fake_scene, tmp_path / "solve-photos", prepare, install)

    return make_services(
        uid_length=ENGINE_UID,
        runner=build,
        probe=roomy_gpu,
        renderer=lambda: nullcontext(SplatRenderer()),
    )


@pytest.fixture
def client(services: Services) -> McpClient:
    return McpClient(build_server(services))


@pytest.fixture
def capture(tmp_path: Path) -> Path:
    """Four small synthetic photos (never real ones)."""
    folder = tmp_path / "capture"
    folder.mkdir()
    for i in range(4):
        image = Image.new("RGB", (64, 48), (i * 40, 80, 120))
        for x in range(0, 64, 8):
            image.paste((255, 255, 255), (x, 0, x + 2, 48))
        image.save(folder / f"IMG_{i}.jpg", quality=90)
    return folder


@pytest.fixture
def make_job(client: McpClient, capture: Path):
    def make(**options) -> str:
        created = client.ok(
            "create_job",
            images=str(capture),
            prompt="Reconstruct the box",
            reason="the user asked for a model of the box",
            **options,
        )
        return created["job"]

    return make


@pytest.fixture
def job_id(make_job) -> str:
    return make_job(image_budget=3)
