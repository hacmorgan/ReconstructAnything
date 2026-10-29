"""A stand-in for `docker` running the OpenMVS image, enough for the OpenMVS driver and runner.

- `run --rm --init --name N -v SRC:DST -w DIR [-u U] [--gpus all] IMAGE TOOL ARGS...`: records the
  container as running (`$FAKE_DOCKER_STATE/<name>` holds this process's PID), logs its argv,
  sleeps FAKE_DOCKER_SECONDS (or FAKE_DOCKER_SECONDS_<TOOL>), then writes the files the tool
  would in DIR: `-o X.mvs` gives X.mvs and X.ply (a point cloud for DensifyPointCloud, a
  triangle for the mesh tools); TextureMesh with `--export-type obj` writes X.obj, X.mtl with
  OpenMVS's `Tr 1.000000` and a texture. FAKE_DOCKER_FAIL=<TOOL> makes that tool exit 1. SIGTERM
  (docker's signal proxy) exits 143.
- `inspect -f {{.State.Running}} N`: "true" while N's process lives, else "false"; exit 1 if N
  never ran.
- `kill N`: SIGKILLs N's process (or fails, leaving it running, with FAKE_DOCKER_KILL_FAILS).
- `image inspect -f '{{json .Id}} {{json .Config.Labels}}' IMAGE`: FAKE_DOCKER_IMAGE_ID and
  FAKE_DOCKER_LABEL as the OpenMVS label; "No such image" with FAKE_DOCKER_NO_IMAGE, a daemon
  that is down with FAKE_DOCKER_DAEMON_DOWN.
- With a `daemon` running (`fake_docker.py daemon`, which a test starts outside the runner's
  process tree), `run` asks it for the container instead of being it, as the real CLI does:
  the container outlives the CLI, which exits on SIGTERM without stopping it.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

STATE = Path(os.environ.get("FAKE_DOCKER_STATE", "/nonexistent"))


def alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat[stat.rindex(")") + 2] not in "ZX"


def point_cloud_ply(path: Path) -> None:
    rows = [(0.0, 0.0, 0.0, 255, 0, 0), (1.0, 0.0, 0.0, 0, 255, 0), (0.0, 1.0, 0.0, 0, 0, 255)]
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\n"
        "property float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
        "property uchar blue\nend_header\n"
    )
    import struct

    body = b"".join(struct.pack("<fffBBB", *r) for r in rows)
    path.write_bytes(header.encode() + body)


def mesh_ply(path: Path) -> None:
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
        "property float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n"
    )


def parse_run(argv: list[str]) -> tuple[str, Path, str, list[str]]:
    name = argv[argv.index("--name") + 1]
    workdir = Path(argv[argv.index("-w") + 1])
    rest = argv[argv.index("-w") + 2 :]
    while rest and rest[0] in ("-u", "--gpus"):
        rest = rest[2:]
    _image, tool, *args = rest
    return name, workdir, tool, args


def tool(workdir: Path, tool: str, args: list[str]) -> int:
    """What the OpenMVS tool would do in `workdir`."""
    print(f"fake {tool} {' '.join(args)}", flush=True)
    default = os.environ.get("FAKE_DOCKER_SECONDS", "0.1")
    time.sleep(float(os.environ.get(f"FAKE_DOCKER_SECONDS_{tool}", default)))
    if os.environ.get("FAKE_DOCKER_FAIL") == tool:
        print(f"error: fake {tool} failed", flush=True)
        return 1
    inputs = [args[args.index("-i") + 1]] + ([args[args.index("-m") + 1]] if "-m" in args else [])
    for name in inputs:
        if not (workdir / name).exists():
            print(f"error: no input {name}", flush=True)
            return 1
    output = workdir / args[args.index("-o") + 1]
    stem = output.with_suffix("")
    if tool in ("InterfaceCOLMAP", "DensifyPointCloud"):
        # OpenMVS 2.4's mesh tools write no scene, only their mesh.
        output.write_text(f"fake mvs from {tool}\n")
    if tool == "DensifyPointCloud":
        point_cloud_ply(stem.with_suffix(".ply"))
    elif tool in ("ReconstructMesh", "RefineMesh"):
        mesh_ply(stem.with_suffix(".ply"))
    elif tool == "TextureMesh":
        stem.with_suffix(".obj").write_text(
            f"mtllib {stem.name}.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n"
            "usemtl material_0\nf 1/1 2/2 3/3\n"
        )
        stem.with_suffix(".mtl").write_text(
            "newmtl material_0\nKa 1.000000 1.000000 1.000000\nKd 1.000000 1.000000 1.000000\n"
            f"Tr 1.000000\nillum 1\nmap_Kd {stem.name}_material_0_map_Kd.jpg\n"
        )
        (workdir / f"{stem.name}_material_0_map_Kd.jpg").write_bytes(b"jpeg")
    return 0


def run(argv: list[str]) -> int:
    name, workdir, tool_name, args = parse_run(argv)
    STATE.mkdir(parents=True, exist_ok=True)
    with (STATE / "calls.jsonl").open("a") as f:
        f.write(json.dumps({"name": name, "workdir": str(workdir), "argv": argv}) + "\n")
    if (STATE / "daemon").is_dir():
        return run_through_daemon(name, argv)
    (STATE / name).write_text(str(os.getpid()))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    return tool(workdir, tool_name, args)


def run_through_daemon(name: str, argv: list[str]) -> int:
    """Like the real CLI: the container is the daemon's, and outlives this process, which exits
    on SIGTERM without stopping it."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    request = STATE / "daemon" / f"{name}.json"
    request.write_text(json.dumps(argv))
    while not (STATE / name).exists():
        time.sleep(0.02)
    exit_file = STATE / f"{name}.exit"
    while not exit_file.exists():
        time.sleep(0.05)
    return int(exit_file.read_text() or 137)


def daemon() -> None:
    """The stand-in for dockerd: started by a test outside the runner's process tree, it runs
    each requested container as a child of its own until stopped."""
    requests = STATE / "daemon"
    requests.mkdir(parents=True, exist_ok=True)
    running: dict[str, subprocess.Popen] = {}
    while True:
        for path in sorted(requests.glob("*.json")):
            name = path.stem
            argv = json.loads(path.read_text())
            path.unlink()
            _name, workdir, _tool, _args = parse_run(argv)
            log = (STATE / f"{name}.log").open("w")
            running[name] = subprocess.Popen(
                [sys.executable, __file__, "_container", *argv], stdout=log, stderr=log
            )
            (STATE / name).write_text(str(running[name].pid))
        for name, process in list(running.items()):
            code = process.poll()
            if code is not None:
                (STATE / f"{name}.exit").write_text(str(code if code >= 0 else 128 - code))
                del running[name]
        time.sleep(0.02)


def main(argv: list[str]) -> int:
    if argv[0] == "run":
        return run(argv[1:])
    if argv[0] == "_container":
        _name, workdir, tool_name, args = parse_run(argv[1:])
        return tool(workdir, tool_name, args)
    if argv[0] == "daemon":
        daemon()
        return 0
    if argv[0] == "inspect":
        name = argv[-1]
        try:
            pid = int((STATE / name).read_text())
        except (OSError, ValueError):
            print(f"Error: No such object: {name}", file=sys.stderr)
            return 1
        print("true" if alive(pid) else "false")
        return 0
    if argv[0] == "kill":
        if os.environ.get("FAKE_DOCKER_KILL_FAILS"):
            print("Error response from daemon: cannot kill container", file=sys.stderr)
            return 1
        pid = int((STATE / argv[-1]).read_text())
        if alive(pid):
            os.kill(pid, signal.SIGKILL)
        with (STATE / "killed.txt").open("a") as f:
            f.write(argv[-1] + "\n")
        return 0
    if argv[:2] == ["image", "inspect"]:
        if os.environ.get("FAKE_DOCKER_DAEMON_DOWN"):
            print(
                "Cannot connect to the Docker daemon at unix:///var/run/docker.sock",
                file=sys.stderr,
            )
            return 1
        if os.environ.get("FAKE_DOCKER_NO_IMAGE"):
            print(f"Error: No such image: {argv[-1]}", file=sys.stderr)
            return 1
        label = os.environ.get("FAKE_DOCKER_LABEL", "")
        image_id = os.environ.get("FAKE_DOCKER_IMAGE_ID", "sha256:fake")
        print(f"{json.dumps(image_id)} {json.dumps({'org.reconstruct-anything.openmvs': label})}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
