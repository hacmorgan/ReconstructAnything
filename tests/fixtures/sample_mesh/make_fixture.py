"""Rebuild this fixture from the Spike 0 mini6 run's outputs; README.md lists the inputs.

Usage: `uv run python tests/fixtures/sample_mesh/make_fixture.py RAW_DIR OUT_DIR`
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DATASET = "/home/hamish/datasets/dataset_monstree/mini6"
LANDMARK_STEP = 3
DENSE_POINTS = 15_000
TEXTURED_FACES = 8_000
TEXTURE_SIDE = 512


def read_textured(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    v, vt, fv, ft = [], [], [], []
    for line in path.open():
        if line.startswith("v "):
            v.append(line.split()[1:4])
        elif line.startswith("vt "):
            vt.append(line.split()[1:3])
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:]]
            fv.append([c[0] for c in corners])
            ft.append([c[1] for c in corners])
    as_index = lambda rows: np.array(rows, dtype=np.int64) - 1  # noqa: E731
    return np.array(v, float), np.array(vt, float), as_index(fv), as_index(ft)


def main(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20)

    sfm = json.loads((raw / "sfm.json").read_text())
    sfm["structure"] = sfm["structure"][::LANDMARK_STEP]
    compact = json.dumps(sfm, separators=(",", ":")).replace(DATASET, "<DATASET>")
    assert "/home" not in compact
    (out / "sfm.json").write_text(compact)
    (out / "stats.json").write_bytes((raw / "stats.json").read_bytes())

    lines = (raw / "dense.ply").read_text().splitlines()
    end = lines.index("end_header")
    header, body = lines[: end + 1], lines[end + 1 :]
    cameras = [i for i, line in enumerate(body) if line.endswith(" 0 255 0")]
    assert cameras == list(range(len(cameras))), "the converter writes camera centres first"
    rest = np.sort(rng.choice(np.arange(len(cameras), len(body)), DENSE_POINTS, replace=False))
    kept = [body[i] for i in cameras] + [body[i] for i in rest]
    header = [
        f"element vertex {len(kept)}" if h.startswith("element vertex") else h for h in header
    ]
    (out / "densePointCloud.ply").write_text("\n".join(header + kept) + "\n")

    (out / "mesh.obj").write_bytes((raw / "mesh_dec.obj").read_bytes())

    v, vt, fv, ft = read_textured(raw / "texturedMesh.obj")
    texture = np.asarray(Image.open(raw / "texture_1001.png"))
    h, w = texture.shape[:2]
    uv = vt[ft].mean(axis=1)
    rows = np.clip(((1 - uv[:, 1]) * h).astype(int), 0, h - 1)
    cols = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
    black = texture[rows, cols].max(axis=-1) == 0
    centroids = v[fv].mean(axis=1)
    # A ball around the lowest-but-one decile of untextured faces: the unseen bottom rim.
    seed = centroids[black][np.argsort(centroids[black][:, 1])[len(np.flatnonzero(black)) // 10]]
    faces = np.argsort(np.linalg.norm(centroids - seed, axis=1))[:TEXTURED_FACES]
    used_v, new_v = np.unique(fv[faces], return_inverse=True)
    used_t, new_t = np.unique(ft[faces], return_inverse=True)
    new_v, new_t = new_v.reshape(-1, 3) + 1, new_t.reshape(-1, 3) + 1
    obj = ["mtllib texturedMesh.mtl"]
    obj += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v[used_v]]
    obj += [f"vt {a:.6f} {b:.6f}" for a, b in vt[used_t]]
    obj += ["usemtl material_1001"]
    obj += [f"f {a}/{p} {b}/{q} {c}/{r}" for (a, b, c), (p, q, r) in zip(new_v, new_t, strict=True)]
    (out / "texturedMesh.obj").write_text("\n".join(obj) + "\n")
    mtl = (raw / "texturedMesh.mtl").read_text().replace("texture_1001.exr", "texture_1001.png")
    (out / "texturedMesh.mtl").write_text(mtl)
    small = Image.fromarray(texture).resize((TEXTURE_SIDE, TEXTURE_SIDE), Image.NEAREST)
    small.save(out / "texture_1001.png", optimize=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
