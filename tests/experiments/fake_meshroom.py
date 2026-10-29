"""A stand-in for `meshroom_compute`, with the status-file and signal behaviour Spike 2 recorded.

`meshroom_compute PROJECT --cache DIR [--toNode NODE]` over a project of
`{"graph": {name: {"nodeType", "uid", "inputs": [upstream node names]}}}`. What it computes is
the engine's `dfsToProcess`: walk upstream from `--toNode` (or every leaf), stopping each branch
at a SUCCESS node. Each chunk runs as a child process in its own session, as AliceVision tools
do; FeatureExtraction and DepthMap have two chunks. Status files go SUBMITTED, RUNNING,
SUCCESS/ERROR, with a log and a statistics file per chunk.

- A child's failure marks the chunk ERROR with its return code, resets the rest to NONE, exits 255.
- SIGTERM to a child gives the same, with return code -15.
- SIGINT to this process marks the running chunk STOPPED, leaves the rest SUBMITTED and exits
  255 without stopping the child; between nodes it just leaves the rest SUBMITTED. Like the
  engine, it has Python's default SIGINT handling, so an inherited SIG_IGN would ignore it.
- SIGTERM to this process kills it at once, leaving RUNNING and SUBMITTED behind.
- It refuses to start while a node it would compute is SUBMITTED or RUNNING.

Environment: FAKE_SECONDS (per chunk, default 0.2), FAKE_SECONDS_<NodeType>, FAKE_GAP (seconds
between nodes), FAKE_FAIL_NODE and FAKE_FAIL_MESSAGE, FAKE_WRITE_MB_<NodeType>, FAKE_LOG_<NodeType>
(text the tool prints), FAKE_SFM_STATS ("views,poses" for the SfM's stats.json),
FAKE_VRAM_<NodeType> (comma-separated gpuMemoryUsed samples, MiB),
FAKE_ORPHAN (leave a child running after a successful exit), FAKE_PIDS (a file each child's
PID is appended to), FAKE_COPY_<NodeType> (a folder whose files a successful node gets: an SfM
JSON, undistorted images).
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

CHUNKS = {"FeatureExtraction": 2, "DepthMap": 2}

CHILD = r"""
import os, sys, time
folder, seconds, write_mb, fail, text = sys.argv[1:6]
seconds, write_mb = float(seconds), int(write_mb)
print("[info] fake tool starting", flush=True)
if text:
    print(text, flush=True)
if write_mb:
    with open(os.path.join(folder, f"output-{os.getpid()}.bin"), "wb") as f:
        for _ in range(write_mb):
            f.write(os.urandom(1 << 20))
            f.flush()
            time.sleep(seconds / write_mb)
else:
    time.sleep(seconds)
if fail:
    print(fail, flush=True)
    sys.exit(1)
print("[info] fake tool done", flush=True)
"""


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")


def chunk_name(node_type: str, chunk: int, suffix: str) -> str:
    return f"{chunk}.{suffix}" if node_type in CHUNKS else suffix


def write_status(folder: Path, name: str, node_type: str, chunk: int, state: str, **extra) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    data = {"nodeName": name, "nodeType": node_type, "status": state, "hostname": "fake", **extra}
    (folder / chunk_name(node_type, chunk, "status")).write_text(json.dumps(data, indent=4))


def write_all(folder: Path, name: str, node_type: str, state: str) -> None:
    for chunk in range(CHUNKS.get(node_type, 1)):
        write_status(folder, name, node_type, chunk, state)


def states(folder: Path, node_type: str) -> list[str]:
    found = []
    for chunk in range(CHUNKS.get(node_type, 1)):
        try:
            path = folder / chunk_name(node_type, chunk, "status")
            found.append(json.loads(path.read_text())["status"])
        except (OSError, ValueError):
            found.append("NONE")
    return found


def to_process(graph: dict, cache: Path, start: list[str]) -> list[str]:
    reached: set[str] = set()
    stack = list(start)
    while stack:
        name = stack.pop()
        node = graph[name]
        folder = cache / node["nodeType"] / node["uid"]
        if name in reached or set(states(folder, node["nodeType"])) == {"SUCCESS"}:
            continue
        reached.add(name)
        stack.extend(node["inputs"])
    return [n for n in graph if n in reached]


def run_chunk(name: str, node_type: str, folder: Path, chunk: int, pids: str | None) -> int:
    seconds = os.environ.get(f"FAKE_SECONDS_{node_type}", os.environ.get("FAKE_SECONDS", "0.2"))
    failing = name == os.environ.get("FAKE_FAIL_NODE")
    fail = os.environ.get("FAKE_FAIL_MESSAGE", "") if failing else ""
    write_mb = os.environ.get(f"FAKE_WRITE_MB_{node_type}", "0")
    text = os.environ.get(f"FAKE_LOG_{node_type}", "")
    start = now()
    write_status(folder, name, node_type, chunk, "RUNNING", startDateTime=start)
    sfm_stats = os.environ.get("FAKE_SFM_STATS")
    if node_type == "StructureFromMotion" and sfm_stats:
        views, poses = sfm_stats.split(",")
        (folder / "stats.json").write_text(json.dumps({"sfm": {"views": views, "poses": poses}}))
    vram = os.environ.get(f"FAKE_VRAM_{node_type}")
    if vram:
        stats = {"computer": {"curves": {"gpuMemoryUsed": vram.split(",")}}}
        (folder / chunk_name(node_type, chunk, "statistics")).write_text(json.dumps(stats))
    with (folder / chunk_name(node_type, chunk, "log")).open("w") as log:
        child = subprocess.Popen(
            [sys.executable, "-c", CHILD, str(folder), seconds, write_mb, fail, text],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    if pids:
        with open(pids, "a") as f:
            f.write(f"{child.pid}\n")
    began = time.monotonic()
    try:
        code = child.wait()
    except KeyboardInterrupt:
        write_status(folder, name, node_type, chunk, "STOPPED", startDateTime=start)
        raise
    copy = os.environ.get(f"FAKE_COPY_{node_type}")
    if code == 0 and copy:
        for source in Path(copy).iterdir():
            (folder / source.name).write_bytes(source.read_bytes())
    write_status(
        folder,
        name,
        node_type,
        chunk,
        "SUCCESS" if code == 0 else "ERROR",
        startDateTime=start,
        endDateTime=now(),
        elapsedTime=time.monotonic() - began,
        returnCode=code,
    )
    return code


def main(argv: list[str]) -> int:
    project = Path(argv[0])
    cache = Path(argv[argv.index("--cache") + 1])
    graph = json.loads(project.read_text())["graph"]
    if "--toNode" in argv:
        start = [argv[argv.index("--toNode") + 1]]
    else:
        read = {i for node in graph.values() for i in node["inputs"]}
        start = [n for n in graph if n not in read]
    todo = to_process(graph, cache, start)

    def folder(name: str) -> Path:
        return cache / graph[name]["nodeType"] / graph[name]["uid"]

    stale = [
        n for n in todo if {"SUBMITTED", "RUNNING"} & set(states(folder(n), graph[n]["nodeType"]))
    ]
    if stale:
        print(f"RuntimeError: Some nodes are already submitted with status: {stale}", flush=True)
        return 255
    print(f"Nodes to execute: {todo}", flush=True)
    project.write_text(project.read_text())  # the engine re-saves the file it is given
    for name in todo:
        write_all(folder(name), name, graph[name]["nodeType"], "SUBMITTED")
    pids = os.environ.get("FAKE_PIDS")
    gap = float(os.environ.get("FAKE_GAP", "0"))
    try:
        for index, name in enumerate(todo):
            node_type = graph[name]["nodeType"]
            if gap and index:
                time.sleep(gap)
            for chunk in range(CHUNKS.get(node_type, 1)):
                if run_chunk(name, node_type, folder(name), chunk, pids) != 0:
                    for later in todo[index + 1 :]:
                        write_all(folder(later), later, graph[later]["nodeType"], "NONE")
                    print(f'ERROR:root:Error on node computation: "{name}({chunk})"', flush=True)
                    return 255
            print(f"[{index + 1}/{len(todo)}] {node_type}", flush=True)
    except KeyboardInterrupt:
        return 255
    if os.environ.get("FAKE_ORPHAN"):
        orphan = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
        )
        if pids:
            with open(pids, "a") as f:
                f.write(f"{orphan.pid}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
