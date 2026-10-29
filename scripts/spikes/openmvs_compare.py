"""Spike (Task 32): the same renders of several dense clouds and meshes of one solve.

    uv run python scripts/spikes/openmvs_compare.py SFM_JSON OUT_DIR \
        2019=cloud:/path/scene_dense.ply 2.4-cpu=mesh:/path/refined.ply ...

Each geometry is drawn from the project's fixed views, framed on the Object Frame derived from
the solve with its neighbour included (both instruments of the xylophone captures), with the
renderer evaluation uses; every geometry gets one sheet, and `compare-<view>.png` puts the same
view of all of them side by side. Meshes may be PLY or OBJ and are taken as SfM-frame (OpenMVS);
prefix `meshroom-mesh:` for a Meshroom OBJ. Clouds are PLY (binary or ASCII).
"""

import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from reconstruct_anything.alicevision import (
    Mesh,
    PointCloud,
    read_obj,
    read_ply_points,
    read_sfm_json,
)
from reconstruct_anything.evaluation.object_frame.derive import (
    adjust_geometry,
    derive_object_frame,
)
from reconstruct_anything.evaluation.object_frame.model import CameraRays, IncludeNeighbour
from reconstruct_anything.evaluation.views import DEFAULT_VIEW_SET, ViewFrame, render_views
from reconstruct_anything.render.renderer import Renderer

SCALE = 0.75


def load(kind: str, path: Path) -> Mesh | PointCloud:
    if kind == "cloud":
        return read_ply_points(path)
    if path.suffix == ".obj":
        return read_obj(
            path,
            texture_coords=False,
            frame="meshroom_obj" if kind.startswith("meshroom") else "sfm",
        )
    mesh = trimesh.load(path, force="mesh", process=False)
    return Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64))


def main(argv: list[str]) -> None:
    sfm = read_sfm_json(Path(argv[0]))
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    frame_geometry = derive_object_frame(sfm.landmarks, CameraRays.from_sfm(sfm))
    both = adjust_geometry(frame_geometry, [IncludeNeighbour(neighbour=1)])
    frame = ViewFrame(
        centre=tuple(both.centre),
        axes=tuple(tuple(r) for r in both.axes),
        half_extents=tuple(v * 1.05 for v in both.half_extents),
        source="object_frame",
    )
    renders: dict[str, dict] = {}
    with Renderer() as renderer:
        for spec in argv[2:]:
            label, _, rest = spec.partition("=")
            kind, _, path = rest.partition(":")
            geometry = load(kind, Path(path))
            if isinstance(geometry, PointCloud):
                renderer.set_points(geometry)
                views = render_views(renderer, "points", frame, scale=SCALE, point_size=1.5)
                size = len(geometry.points)
            else:
                renderer.set_mesh(geometry)
                views = render_views(renderer, "mesh", frame, scale=SCALE)
                size = len(geometry.faces)
            renders[label] = views
            print(label, kind, size, flush=True)
    for view in (v.name for v in DEFAULT_VIEW_SET.views):
        tiles = [(label, views[view].color) for label, views in renders.items()]
        h, w = tiles[0][1].shape[:2]
        sheet = Image.new("RGB", (w * len(tiles), h + 18), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        for k, (label, color) in enumerate(tiles):
            sheet.paste(Image.fromarray(color), (k * w, 18))
            draw.text((k * w + 4, 3), f"{label} - {view}", fill=(230, 230, 230))
        sheet.save(out / f"compare-{view}.png")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
