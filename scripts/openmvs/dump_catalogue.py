"""Write the OpenMVS catalogue (package data) from a built image's `--help` (Task 32).

    uv run python scripts/openmvs/dump_catalogue.py reconstruct-anything/openmvs:2.4.0-cpu \
        --version 2.4.0-cpu

Run where the image is, or name a remote docker (`--docker "ssh enzo docker"`). The build facts
come from the image's `org.reconstruct-anything.openmvs` label, the content id from
`docker image inspect`.
"""

import argparse
import json
import shlex
import subprocess
from pathlib import Path

from reconstruct_anything.engine.openmvs.catalogue import (
    OpenMVSBuild,
    OpenMVSCatalogue,
    parse_help,
)

# Types the --help defaults get wrong: integral defaults of fractional options whose
# descriptions the parser's heuristic does not catch.
TYPE_OVERRIDES = {
    "DensifyPointCloud.sample-mesh": "float",
    "DensifyPointCloud.sub-scene-area": "float",
}
TOOLS = ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh")
OUT = Path(__file__).resolve().parents[2] / "src/reconstruct_anything/engine/openmvs/catalogues"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--version", required=True)
    parser.add_argument("--docker", default="docker")
    args = parser.parse_args()
    inspect = json.loads(
        subprocess.run(
            [*shlex.split(args.docker), "image", "inspect", args.image],
            capture_output=True,
            check=True,
        ).stdout
    )[0]
    label = inspect["Config"]["Labels"]["org.reconstruct-anything.openmvs"]
    fields = dict(p.split("=", 1) for p in label.split()[2:])
    tag, commit = label.split()[:2]
    cuda = fields.get("cuda") == "ON"
    build = OpenMVSBuild(
        tag=tag,
        commit=commit,
        cuda=cuda,
        cuda_architectures=fields.get("arch", ""),
        image=args.image,
        image_id=inspect["Id"],
    )
    options = []
    for tool in TOOLS:
        text = subprocess.run(
            # A CUDA build links the driver library, which only --gpus mounts.
            [
                *shlex.split(args.docker),
                "run",
                "--rm",
                *(["--gpus", "all"] if cuda else []),
                args.image,
                tool,
                "--help",
            ],
            capture_output=True,
            text=True,
        ).stdout
        for option in parse_help(tool, text):
            kind = TYPE_OVERRIDES.get(option.path)
            if kind == "float" and option.kind == "int":
                option = option.model_copy(
                    update={"kind": "float", "default": float(option.default)}
                )
            options.append(option)
    catalogue = OpenMVSCatalogue(version=args.version, build=build, tools=TOOLS, options=options)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.version}.json"
    path.write_text(catalogue.model_dump_json(indent=1) + "\n")
    print(path, len(options), "options")


if __name__ == "__main__":
    main()
