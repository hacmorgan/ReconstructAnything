"""The OpenMVS dense engine behind the Runner port: the driver and the local adapter (Task 32).

**Adapter.** `OpenMVSRunner` is the local Meshroom runner (`experiments.meshroom_runner`) that
also runs OpenMVS configurations; Meshroom configurations run exactly as before. Everything the
Meshroom runner gives a run holds for an OpenMVS one, because an OpenMVS run is planned the same
way: its OpenMVS nodes are planned nodes with cache folders (`cache/<Tool>/<fingerprint>`,
`graph_writer.prepare_project`), they write Meshroom-style `status`, `log` and `statistics`
files, and the run plan (`run.json`) lists every folder, which is what pruning counts and the
evaluation reads. So the run lock, the machine-wide GPU lock taken at launch, the supervisor,
free-space watching, reattach, progress, the cost model's per-node learning (each node's status
`elapsedTime`) and the clean-up of unfinished folders all apply unchanged. Outputs are
write-once: a folder is named by its node's fingerprint and only ever reused once SUCCESS.

**Driver.** The supervisor launches `python -m reconstruct_anything.engine.openmvs.runner
RUN_DIR` instead of `meshroom_compute`. It reads `openmvs.json` (`DriverPlan`), runs
`meshroom_compute` for the Meshroom nodes that are not cached (the sparse stage,
PrepareDenseScene), then each OpenMVS node that is not cached, in order, each in its own folder:

- `OpenMVSExport`: the COLMAP workspace (`export.py`), then `InterfaceCOLMAP` into `scene.mvs`;
- `DensifyPointCloud` -> `scene_dense.mvs` / `.ply`; `ReconstructMesh` -> `mesh.ply`;
  `RefineMesh` -> `refined.ply`; `TextureMesh` -> `textured.obj` with its MTL made opaque
  (OpenMVS writes `Tr 1.000000`, which some viewers read as fully transparent). OpenMVS 2.4's
  mesh tools save no scene, so each reads `scene_dense.mvs` and its upstream mesh (`-m`); the
  driver also writes each mesh as a geometry-only OBJ (`mesh.obj`, `refined.obj`) for the
  evaluation.

A node folder links its inputs from the upstream folders with relative symlinks (`images`, the
`.mvs` it reads, ...), and each tool runs in a container with the job cache mounted at its own
path and the node folder as working directory, all paths relative: an absolute input with
`--working-folder` crashed the 2019 build, and an unwritable working folder silently lost every
depth map. Containers are named `ra-openmvs-<job>-<experiment>-<node>-<random>` and listed in
`containers.txt` in the run dir before they start.

**Cancel.** OpenMVS runs are stopped through the driver, never its children
(`stop_driver`): SIGTERM to the driver, which stops `meshroom_compute` the Meshroom way
(`_procs.stop_engine`) or kills its current container (`docker kill`), marks the node STOPPED
and exits. If the driver does not exit in time it is SIGKILLed and every container it listed
that is still running is killed by name (`kill_containers`), so nothing is left behind.

**GPU.** A CUDA build uses the GPU in DensifyPointCloud (and RefineMesh). The driver samples
`nvidia-smi` while such a node runs and writes the samples as the node's statistics, which is
what the Meshroom runner reads peaks from. The CPU build never touches the GPU.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..._files import write_atomic
from ...experiments.meshroom_runner import MeshroomRunner
from ...experiments.supervisor import PlannedNode, RunPlan
from ...job import Job
from ..fingerprint import plain_value
from ..pipeline_config import PipelineConfiguration
from ..stages import NODES
from .catalogue import OpenMVSCatalogue
from .export import ExportError, export_workspace

MODULE = "reconstruct_anything.engine.openmvs.runner"
DRIVER_FILE = "openmvs.json"
CONTAINERS_FILE = "containers.txt"
GONE_FILE = "containers.gone"
IMAGE_ENV = "RA_OPENMVS_IMAGE"
DOCKER_ENV = "RA_DOCKER"

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid")

# The `-o` name each tool is given; only InterfaceCOLMAP and DensifyPointCloud write that scene.
SCENE = {
    "OpenMVSExport": "scene.mvs",
    "DensifyPointCloud": "scene_dense.mvs",
    "ReconstructMesh": "mesh.mvs",
    "RefineMesh": "refined.mvs",
    "TextureMesh": "textured.mvs",
}
MESH_PLY = {"ReconstructMesh": "mesh.ply", "RefineMesh": "refined.ply"}
DENSE_SCENE = "scene_dense.mvs"
DENSE_CLOUD = "scene_dense.ply"
# Files the evaluation reads from each node's folder.
OUTPUT_FILES = {
    "DensifyPointCloud": "scene_dense.ply",
    "ReconstructMesh": "mesh.obj",
    "RefineMesh": "refined.obj",
    "TextureMesh": "textured.obj",
}
GPU_TOOLS = frozenset({"DensifyPointCloud", "RefineMesh"})
# Meshes between tools stay PLY (passed with -m); only texturing writes OBJ.
EXPORT_TYPE = {"ReconstructMesh": "ply", "RefineMesh": "ply", "TextureMesh": "obj"}


class DriverStep(BaseModel):
    model_config = _MODEL_CONFIG

    node: str
    tool: str
    folder: str
    # Upstream folders by link attribute (`input`, `sfm`, `images`).
    inputs: tuple[tuple[str, str], ...]
    # `--option value` pairs from the configuration, besides what the driver sets itself.
    options: tuple[tuple[str, str], ...] = ()
    compute: bool = True


class DriverPlan(BaseModel):
    model_config = _MODEL_CONFIG

    job: str
    experiment: int
    # `meshroom_compute ...` for the Meshroom nodes not cached; None when all are.
    meshroom_command: tuple[str, ...] | None = None
    steps: tuple[DriverStep, ...]
    docker: str = "docker"
    image: str
    cache_dir: str
    gpus: bool = False
    max_threads: int | None = None
    user: str = ""
    poll_seconds: float = 2.0
    # Printed to the run's log when the driver starts (an image id the catalogue did not see).
    warnings: tuple[str, ...] = ()


# --- arguments ------------------------------------------------------------------------------


def option_arguments(options: Sequence[tuple[str, str]]) -> list[str]:
    args: list[str] = []
    for name, value in options:
        args += [f"--{name}", value]
    return args


def tool_arguments(step: DriverStep, threads: int | None) -> list[str]:
    """The tool's command line, relative to its working folder.

    Only InterfaceCOLMAP and DensifyPointCloud write a scene; the mesh tools (2.4) write just
    their mesh, so each reads the dense scene and its upstream's mesh (`-m`).
    """
    if step.tool == "OpenMVSExport":
        return ["InterfaceCOLMAP", "-i", ".", "-o", SCENE[step.tool], "--image-folder", "images"]
    source = SCENE[_upstream_tool(step)] if step.tool == "DensifyPointCloud" else DENSE_SCENE
    args = [step.tool, "-i", source]
    if _upstream_tool(step) in MESH_PLY:
        args += ["-m", MESH_PLY[_upstream_tool(step)]]
    args += ["-o", SCENE[step.tool]]
    if step.tool in EXPORT_TYPE:
        args += ["--export-type", EXPORT_TYPE[step.tool]]
    args += option_arguments(step.options)
    if threads is not None and not any(n == "max-threads" for n, _ in step.options):
        args += ["--max-threads", str(threads)]
    return args


def _upstream_tool(step: DriverStep) -> str:
    upstream = dict(step.inputs)["input"]
    return Path(upstream).parent.name


def option_value(value: object) -> str:
    """How an option is written on the command line; integral floats without a fraction, so
    an option the catalogue took for a float parses as an integer too."""
    value = plain_value(value)
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


# --- status files ---------------------------------------------------------------------------


def _now_text() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")


def write_status(
    folder: Path,
    state: str,
    *,
    start: str,
    elapsed: float = 0.0,
    return_code: int | None = None,
) -> None:
    """A Meshroom-style single-chunk `status` file, which `node_status` reads."""
    write_atomic(
        folder / "status",
        json.dumps(
            {
                "status": state,
                "execMode": "LOCAL",
                "nodeName": folder.parent.name,
                "startDateTime": start,
                "endDateTime": _now_text() if state != "RUNNING" else "",
                "elapsedTime": elapsed,
                "returnCode": return_code,
                "packageName": "OpenMVS",
            },
            indent=2,
        ).encode(),
    )


def write_statistics(folder: Path, gpu_used_mib: Sequence[int]) -> None:
    write_atomic(
        folder / "statistics",
        json.dumps({"computer": {"curves": {"gpuMemoryUsed": list(gpu_used_mib)}}}).encode(),
    )


# --- links ----------------------------------------------------------------------------------


def link_inputs(step: DriverStep) -> None:
    """Relative symlinks to what the step reads, resolved to the folder that wrote it."""
    folder = Path(step.folder)
    if step.tool == "OpenMVSExport":
        return
    upstream = Path(dict(step.inputs)["input"])
    names = ["images"]
    if step.tool == "DensifyPointCloud":
        names.append(SCENE["OpenMVSExport"])
    else:
        names += [DENSE_SCENE, DENSE_CLOUD]
    if _upstream_tool(step) in MESH_PLY:
        names.append(MESH_PLY[_upstream_tool(step)])
    for name in names:
        target = Path(os.path.realpath(upstream / name))
        link = folder / name
        if not link.is_symlink():
            link.symlink_to(os.path.relpath(target, folder))


def ply_to_obj(ply: Path, obj: Path) -> None:
    """A PLY mesh as a geometry-only OBJ (the evaluation reads OBJ), written atomically."""
    import trimesh

    mesh = trimesh.load(ply, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64) + 1
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"{ply.name} is not a triangle mesh")
    tmp = obj.with_name(f".{obj.name}.tmp")
    with tmp.open("w") as f:
        f.write(f"# {len(vertices)} vertices, {len(faces)} faces, SfM frame\n")
        np.savetxt(f, vertices, fmt="v %.9g %.9g %.9g")
        np.savetxt(f, faces, fmt="f %d %d %d")
    os.replace(tmp, obj)


def make_opaque(mtl: Path) -> None:
    """Drop OpenMVS's `Tr` (read as transparency by some viewers) and state `d 1` instead."""
    lines = mtl.read_text().splitlines()
    out = [ln for ln in lines if not ln.strip().startswith(("Tr ", "d "))]
    with_d: list[str] = []
    for line in out:
        with_d.append(line)
        if line.strip().startswith("newmtl "):
            with_d.append("d 1.000000")
    write_atomic(mtl, ("\n".join(with_d) + "\n").encode())


# --- the driver -----------------------------------------------------------------------------


class Cancelled(Exception):
    pass


def _cancelled(signum: int, frame: object) -> None:
    raise Cancelled(f"signal {signum}")


Runner = Callable[..., subprocess.Popen[bytes]]


class Driver:
    """Runs one plan; see the module docstring."""

    def __init__(self, run_dir: Path, plan: DriverPlan, *, popen: Runner = subprocess.Popen):
        self.run_dir = run_dir
        self.plan = plan
        self.popen = popen
        self.process: subprocess.Popen[bytes] | None = None
        self.container: str | None = None

    def run(self) -> int:
        signal.signal(signal.SIGTERM, _cancelled)
        signal.signal(signal.SIGINT, _cancelled)
        step: DriverStep | None = None
        start = ""
        started = 0.0
        for warning in self.plan.warnings:
            print(f"warning: {warning}", flush=True)
        try:
            if self.plan.meshroom_command:
                code = self._meshroom()
                if code != 0:
                    print(f"meshroom_compute exited with {code}", flush=True)
                    return code
            for step in self.plan.steps:
                if not step.compute:
                    continue
                folder = Path(step.folder)
                folder.mkdir(parents=True, exist_ok=True)
                start, started = _now_text(), time.monotonic()
                write_status(folder, "RUNNING", start=start)
                code = self._step(step)
                elapsed = time.monotonic() - started
                if code != 0:
                    write_status(folder, "ERROR", start=start, elapsed=elapsed, return_code=code)
                    print(f"{step.node} ({step.tool}) exited with {code}", flush=True)
                    return code
                write_status(folder, "SUCCESS", start=start, elapsed=elapsed, return_code=0)
            return 0
        except Cancelled:
            # A second stop must not interrupt the clean-up below.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            self._stop_child()
            if step is not None and start:
                write_status(
                    Path(step.folder),
                    "STOPPED",
                    start=start,
                    elapsed=time.monotonic() - started,
                    return_code=-int(signal.SIGTERM),
                )
            print("cancelled", flush=True)
            return 128 + int(signal.SIGTERM)
        except Exception:
            text = traceback.format_exc()
            print(text, flush=True)
            if step is not None and start:
                folder = Path(step.folder)
                with contextlib.suppress(OSError), (folder / "log").open("a") as log:
                    log.write(f"driver error:\n{text}")
                write_status(
                    folder, "ERROR", start=start, elapsed=time.monotonic() - started, return_code=1
                )
            return 1

    def _meshroom(self) -> int:
        assert self.plan.meshroom_command is not None
        self.process = self.popen(list(self.plan.meshroom_command), stdin=subprocess.DEVNULL)
        try:
            return self.process.wait()
        finally:
            self.process = None if self.process.poll() is not None else self.process

    def _step(self, step: DriverStep) -> int:
        folder = Path(step.folder)
        log = folder / "log"
        with log.open("ab") as out:
            if step.tool == "OpenMVSExport":
                inputs = dict(step.inputs)
                try:
                    summary = export_workspace(
                        Path(inputs["sfm"]) / "sfm.json", Path(inputs["images"]), folder
                    )
                except ExportError as err:
                    out.write(f"export failed: {err}\n".encode())
                    return 1
                out.write(
                    f"exported {summary.images} images, {summary.points} points; "
                    f"skipped {list(summary.skipped)}\n".encode()
                )
            else:
                link_inputs(step)
            code = self._container(step, out)
            if code != 0:
                return code
            if step.tool == "TextureMesh":
                for mtl in folder.glob("*.mtl"):
                    make_opaque(mtl)
            if step.tool in MESH_PLY:
                try:
                    ply_to_obj(folder / MESH_PLY[step.tool], folder / OUTPUT_FILES[step.tool])
                except (OSError, ValueError) as err:
                    out.write(f"cannot export {MESH_PLY[step.tool]} as OBJ: {err}\n".encode())
                    return 1
            expected = OUTPUT_FILES.get(step.tool)
            if expected and not (folder / expected).is_file():
                out.write(f"{step.tool} wrote no {expected}\n".encode())
                return 1
        return 0

    def _container(self, step: DriverStep, out) -> int:
        name = container_name(self.plan.job, self.plan.experiment, step.node)
        with (self.run_dir / CONTAINERS_FILE).open("a") as listing:
            listing.write(name + "\n")
        command = [
            self.plan.docker,
            "run",
            "--rm",
            "--init",
            "--name",
            name,
            "-v",
            f"{self.plan.cache_dir}:{self.plan.cache_dir}",
            "-w",
            step.folder,
        ]
        if self.plan.user:
            command += ["-u", self.plan.user]
        if self.plan.gpus:
            command += ["--gpus", "all"]
        command += [self.plan.image, *tool_arguments(step, self.plan.max_threads)]
        out.write(("$ " + " ".join(command) + "\n").encode())
        out.flush()
        self.container = name
        samples: list[int] = []
        sampler = None
        stop = threading.Event()
        if self.plan.gpus and step.tool in GPU_TOOLS:
            sampler = threading.Thread(
                target=_sample_gpu, args=(samples, stop, self.plan.poll_seconds)
            )
            sampler.start()
        try:
            self.process = self.popen(
                command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT
            )
            code = self.process.wait()
        finally:
            stop.set()
            if sampler is not None:
                sampler.join()
                write_statistics(Path(step.folder), samples)
        self.process = None
        self.container = None
        return code

    def _stop_child(self) -> None:
        from ...experiments._procs import proc_stat, stop_engine

        process = self.process
        if self.container is not None:
            kill_containers([self.container], docker=self.plan.docker)
            # The container may not exist yet: stop the CLI too (docker forwards the signal).
            if process is not None and process.poll() is None:
                process.terminate()
        elif process is not None and process.poll() is None:
            stat = proc_stat(process.pid)
            if stat is not None:
                stop_engine(process.pid, stat.start_ticks)
        if process is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=60)


def _sample_gpu(samples: list[int], stop: threading.Event, every: float) -> None:
    while not stop.is_set():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
            samples.append(int(out.splitlines()[0]))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
        stop.wait(every)


def container_name(job: str, experiment: int, node: str) -> str:
    raw = f"ra-openmvs-{job}-{experiment}-{node.lower()}-{secrets.token_hex(3)}"
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in raw)


def container_running(name: str, *, docker: str = "docker") -> bool | None:
    """Whether a container runs: None when docker cannot tell (not installed, daemon down,
    timeout), False when it is gone (exited, removed, never created)."""
    try:
        done = subprocess.run(
            [docker, "inspect", "-f", "{{.State.Running}}", name],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode == 0:
        return done.stdout.strip() == "true"
    return False if "no such" in done.stderr.lower() else None


def kill_containers(names: Sequence[str], *, docker: str = "docker") -> list[str]:
    """Kill the named containers that may still run; the names that may still run after.

    Only names this project generated (from `containers.txt`) are ever passed, so nothing
    another session started is touched. A container docker cannot account for counts as
    running: a folder under it must not be deleted.
    """
    left = []
    for name in names:
        if not name.startswith("ra-openmvs-"):
            continue
        if container_running(name, docker=docker) is False:
            continue
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run([docker, "kill", name], capture_output=True, timeout=60)
        if container_running(name, docker=docker) is not False:
            left.append(name)
    return left


def listed_containers(run_dir: Path) -> list[str]:
    try:
        return [
            ln.strip() for ln in (run_dir / CONTAINERS_FILE).read_text().splitlines() if ln.strip()
        ]
    except FileNotFoundError:
        return []


def stop_driver(run_dir: Path, pid: int, start_ticks: int, *, timeout: float = 120.0) -> bool:
    """Stop an OpenMVS run through its driver (see the module docstring); True if the driver
    exited within `timeout`. Its listed containers that are still running are killed after."""
    from ...experiments._procs import send_signal, wait_gone

    send_signal(pid, start_ticks, signal.SIGTERM)
    exited = wait_gone(pid, start_ticks, timeout)
    if not exited:
        send_signal(pid, start_ticks, signal.SIGKILL)
        wait_gone(pid, start_ticks, 10)
    plan = _driver_plan(run_dir)
    left = kill_containers(listed_containers(run_dir), docker=plan.docker if plan else "docker")
    return exited and not left


def _driver_plan(run_dir: Path) -> DriverPlan | None:
    try:
        return DriverPlan.model_validate_json((run_dir / DRIVER_FILE).read_text())
    except (OSError, ValueError):
        return None


# --- the adapter ----------------------------------------------------------------------------


class OpenMVSImageError(RuntimeError):
    """The local OpenMVS image is missing or is not the build the catalogue was read from."""


class ImageFacts(BaseModel):
    model_config = _MODEL_CONFIG

    id: str
    labels: dict[str, str]


Inspect = Callable[[str, str], ImageFacts | None]


def docker_image(docker: str, image: str) -> ImageFacts | None:
    """The local image's id and labels; None when there is no such image. OpenMVSImageError
    when docker cannot answer (not installed, daemon down, no permission on its socket)."""
    try:
        done = subprocess.run(
            [docker, "image", "inspect", "-f", "{{json .Id}} {{json .Config.Labels}}", image],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except FileNotFoundError:
        raise OpenMVSImageError(f"docker is not installed here (no {docker!r} binary)") from None
    except (OSError, subprocess.SubprocessError) as err:
        raise OpenMVSImageError(f"docker image inspect {image} did not run: {err}") from None
    if done.returncode != 0:
        stderr = done.stderr.strip()
        if "no such image" in stderr.lower() or "no such object" in stderr.lower():
            return None
        raise OpenMVSImageError(f"docker cannot inspect {image}: {stderr or done.returncode}")
    try:
        image_id, labels = done.stdout.strip().split(" ", 1)
        return ImageFacts(id=json.loads(image_id), labels=json.loads(labels) or {})
    except ValueError as err:
        raise OpenMVSImageError(
            f"docker image inspect {image} said {done.stdout!r}: {err}"
        ) from None


def check_image(
    catalogue: OpenMVSCatalogue,
    image: str,
    *,
    docker: str = "docker",
    inspect: Inspect = docker_image,
) -> tuple[str, ...]:
    """Refuse an image that is not the catalogue's build; the warnings to record otherwise."""
    facts = inspect(docker, image)
    if facts is None:
        raise OpenMVSImageError(
            f"no local Docker image {image}; build it from docker/openmvs/Dockerfile "
            f"(OpenMVS {catalogue.build.tag}, cuda={catalogue.build.cuda})"
        )
    found = facts.labels.get("org.reconstruct-anything.openmvs", "")
    if found != catalogue.build.label:
        raise OpenMVSImageError(
            f"image {image} is OpenMVS build '{found or 'unlabelled'}', but the configuration "
            f"was validated against '{catalogue.build.label}' (catalogue {catalogue.version}); "
            "rebuild the image or re-dump the catalogue"
        )
    if facts.id != catalogue.build.image_id:
        return (
            f"image {image} is {facts.id[:19]}, not the {catalogue.build.image_id[:19]} the "
            "catalogue was dumped from: same build label, so a rebuild of the same sources",
        )
    return ()


class OpenMVSRunner(MeshroomRunner):
    """The local runner for both dense engines; see the module docstring.

    `image` overrides the catalogue's image name (`RA_OPENMVS_IMAGE`); `max_threads` caps the
    OpenMVS tools' threads (all cores when None).
    """

    def __init__(
        self,
        *args: object,
        image: str | None = None,
        docker: str | None = None,
        max_threads: int | None = None,
        inspect: Inspect = docker_image,
        **kwargs: object,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.image = image or os.environ.get(IMAGE_ENV) or None
        self.docker = docker or os.environ.get(DOCKER_ENV) or "docker"
        self.max_threads = max_threads
        self.inspect = inspect

    def _engine_command(
        self,
        job: Job,
        experiment_id: int,
        configuration: PipelineConfiguration,
        run_dir: Path,
        nodes: tuple[PlannedNode, ...],
        to_execute: tuple[str, ...],
        meshroom_command: tuple[str, ...],
    ) -> tuple[tuple[str, ...], Literal["meshroom_compute", "openmvs"]]:
        if configuration.dense_engine != "openmvs":
            return super()._engine_command(
                job, experiment_id, configuration, run_dir, nodes, to_execute, meshroom_command
            )
        from ...experiments.runner import RunnerError
        from ...experiments.supervisor import write_model

        catalogue = configuration.openmvs_catalogue
        assert catalogue is not None
        image = self.image or catalogue.build.image
        try:
            warnings = check_image(catalogue, image, docker=self.docker, inspect=self.inspect)
        except OpenMVSImageError as err:
            raise RunnerError(str(err)) from None
        plan = driver_plan(
            job.id,
            experiment_id,
            configuration,
            {n.name: n.folder for n in nodes},
            to_execute,
            meshroom_command,
            image=image,
            docker=self.docker,
            cache_dir=str(job.paths.cache_dir),
            gpus=catalogue.build.cuda,
            max_threads=self.max_threads,
        ).model_copy(update={"warnings": warnings})
        write_model(run_dir / DRIVER_FILE, plan)
        return (sys.executable, "-m", MODULE, str(run_dir)), "openmvs"

    def _after_run(self, run_dir: Path, plan: RunPlan) -> tuple[str, ...]:
        if plan.driver != "openmvs":
            return ()
        left = self._stop_listed(run_dir)
        if not left:
            return ()
        return (
            f"OpenMVS container(s) {', '.join(left)} may still be running; their folders were "
            "kept and are cleaned once they are gone",
        )

    def _leftovers(self, job: Job) -> tuple[str, ...]:
        left = []
        for listing in sorted(job.paths.experiments_dir.glob(f"*/{CONTAINERS_FILE}")):
            left += self._stop_listed(listing.parent)
        if not left:
            return ()
        return (f"OpenMVS container(s) {', '.join(left)} may still be running",)

    def _stop_listed(self, run_dir: Path) -> list[str]:
        """Kill a run's listed containers that may still run; those that still may. A run whose
        containers were all seen gone is remembered (`containers.gone`) and not asked again."""
        names = listed_containers(run_dir)
        gone = run_dir / GONE_FILE
        try:
            if gone.read_text().split() == names:
                return []
        except OSError:
            pass
        left = kill_containers(names, docker=self.docker)
        if not left:
            write_atomic(gone, "".join(f"{n}\n" for n in names).encode())
        return left


def driver_plan(
    job_id: str,
    experiment_id: int,
    configuration: PipelineConfiguration,
    folders: Mapping[str, str],
    to_execute: Sequence[str],
    meshroom_command: tuple[str, ...],
    *,
    image: str,
    docker: str,
    cache_dir: str,
    gpus: bool,
    max_threads: int | None,
) -> DriverPlan:
    steps = []
    for name in configuration.openmvs_nodes:
        spec = NODES[name]
        options = tuple(
            (s.path.split(".", 1)[1], option_value(s.value))
            for s in configuration.openmvs_settings
            if s.node_type == spec.type
        )
        steps.append(
            DriverStep(
                node=name,
                tool=spec.type,
                folder=folders[name],
                inputs=tuple(
                    (attribute, folders[link.node])
                    for attribute, link in spec.links.items()
                    if not isinstance(link, tuple)
                ),
                options=options,
                compute=name in to_execute,
            )
        )
    meshroom_todo = any(n in to_execute for n in configuration.meshroom_nodes)
    return DriverPlan(
        job=job_id,
        experiment=experiment_id,
        meshroom_command=meshroom_command if meshroom_todo else None,
        steps=tuple(steps),
        docker=docker,
        image=image,
        cache_dir=cache_dir,
        gpus=gpus,
        max_threads=max_threads,
        user=f"{os.getuid()}:{os.getgid()}",
    )


def main(argv: Sequence[str]) -> int:
    if len(argv) != 1:
        raise SystemExit(f"usage: python -m {MODULE} RUN_DIR")
    run_dir = Path(argv[0])
    plan = DriverPlan.model_validate_json((run_dir / DRIVER_FILE).read_text())
    try:
        return Driver(run_dir, plan).run()
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
