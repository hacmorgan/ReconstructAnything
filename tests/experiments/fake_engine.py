"""Helpers that put `fake_meshroom.py` behind the runner: a fake install and graph preparation."""

import json
import os
import signal
import sys
from pathlib import Path

from reconstruct_anything.engine.graph_writer import PreparedProject
from reconstruct_anything.engine.meshroom_api import MeshroomInstall, ResolvedGraph
from reconstruct_anything.engine.stages import NODES
from reconstruct_anything.experiments._procs import process_alive, stop_engine
from reconstruct_anything.experiments.node_status import upstream
from reconstruct_anything.experiments.supervisor import (
    ENGINE_FILE,
    SUPERVISOR_FILE,
    EngineInfo,
    ProcessInfo,
)

FAKE = Path(__file__).with_name("fake_meshroom.py")
FAKE_DOCKER = Path(__file__).with_name("fake_docker.py")
TESTS = str(Path(__file__).parent)


def fake_prepare(configuration, directory: Path, cache_dir: Path, *, install=None):
    meshroom = configuration.meshroom_nodes
    fingerprints = configuration.fingerprints_by_node
    graph = {
        name: {
            "nodeType": NODES[name].type,
            "uid": fingerprints[name][:16],
            "inputs": list(upstream(name, meshroom)),
        }
        for name in meshroom
    }
    graph_file = directory / "graph.mg"
    graph_file.write_text("{}")
    project = directory / "project.mg"
    project.write_text(json.dumps({"graph": graph}))
    return PreparedProject(
        graph_file=graph_file,
        project_file=project,
        resolved=ResolvedGraph(
            uids={
                **{n: d["uid"] for n, d in graph.items()},
                **{n: fingerprints[n] for n in configuration.openmvs_nodes},
            },
            folders={
                **{n: cache_dir / d["nodeType"] / d["uid"] for n, d in graph.items()},
                **{
                    n: cache_dir / NODES[n].type / fingerprints[n]
                    for n in configuration.openmvs_nodes
                },
            },
        ),
    )


def fake_install(root: Path) -> MeshroomInstall:
    """An install at `root` whose `meshroom_compute` is `fake_meshroom.py`."""
    root.mkdir()
    shim = root / "meshroom_compute"
    shim.write_text(
        f"#!{sys.executable}\nimport runpy, sys\nsys.argv[0] = {str(FAKE)!r}\n"
        f"runpy.run_path({str(FAKE)!r}, run_name='__main__')\n"
    )
    shim.chmod(0o755)
    return MeshroomInstall(engine_root=root, source_tag=root.parent / "no-source")


def fake_docker(root: Path) -> Path:
    """An executable at `root/docker` that is `fake_docker.py`."""
    root.mkdir(parents=True, exist_ok=True)
    shim = root / "docker"
    shim.write_text(
        f"#!{sys.executable}\nimport runpy, sys\nsys.argv[0] = {str(FAKE_DOCKER)!r}\n"
        f"runpy.run_path({str(FAKE_DOCKER)!r}, run_name='__main__')\n"
    )
    shim.chmod(0o755)
    return shim


def stop_leftover_engines(root: Path) -> None:
    """Stop whatever runs under `root` left running, by the PIDs their run files recorded
    (never by pattern)."""
    for path in root.rglob(SUPERVISOR_FILE):
        info = ProcessInfo.model_validate_json(path.read_text())
        if process_alive(info.pid, info.start_ticks, info.boot_id):
            os.kill(info.pid, signal.SIGTERM)
    for path in root.rglob(ENGINE_FILE):
        engine = EngineInfo.model_validate_json(path.read_text())
        if process_alive(engine.pid, engine.start_ticks, engine.boot_id):
            stop_engine(engine.pid, engine.start_ticks, timeout=10)
