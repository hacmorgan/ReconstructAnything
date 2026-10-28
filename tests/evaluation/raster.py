"""A CPU stand-in for the GPU mesh renderer that fills triangles, for silhouette tests.

Distortion-free cameras only. Pixels follow the GPU renderer's convention: an image rendered at
`scale` samples full-resolution pixel coordinate `(col + 0.5) * W / w - 0.5`. Depth is camera z
from the ray-plane intersection, and the clip box is tested on each pixel's world point, as the
fragment shader does.
"""

import numpy as np

from reconstruct_anything.alicevision import Mesh, PointCloud
from reconstruct_anything.render.cameras import Camera, project
from reconstruct_anything.render.renderer import ClipBox, Render


class RasterRenderer:
    def __init__(self) -> None:
        self.mesh: Mesh | None = None
        self.calls: list[tuple[str, float, ClipBox | None]] = []

    def set_mesh(self, mesh: Mesh) -> None:
        self.mesh = mesh

    def set_points(self, cloud: PointCloud) -> None:
        raise NotImplementedError

    def render_points(self, camera: Camera, **_: object) -> Render:
        raise NotImplementedError

    def render_mesh(
        self, camera: Camera, *, scale: float = 1.0, clip: ClipBox | None = None
    ) -> Render:
        assert self.mesh is not None
        assert camera.radial_k3 == (0.0, 0.0, 0.0)
        self.calls.append((camera.name, scale, clip))
        return rasterise(self.mesh, camera, scale, clip)


def rasterise(
    mesh: Mesh, camera: Camera, scale: float = 1.0, clip: ClipBox | None = None
) -> Render:
    w, h = camera.scaled_size(scale)
    sx, sy = camera.width / w, camera.height / h
    depth = np.full((h, w), np.inf)
    r, c = camera.rotation_matrix, camera.centre_vector
    uv_all, z_all = project(camera, mesh.vertices)
    for face in np.asarray(mesh.faces):
        if np.any(z_all[face] <= 0):
            continue
        tri = uv_all[face]
        cols = (tri[:, 0] + 0.5) / sx - 0.5
        rows = (tri[:, 1] + 0.5) / sy - 0.5
        area = (cols[1] - cols[0]) * (rows[2] - rows[0]) - (rows[1] - rows[0]) * (cols[2] - cols[0])
        if abs(area) < 1e-12:
            continue
        c0, c1 = max(0, int(np.floor(cols.min()))), min(w - 1, int(np.ceil(cols.max())))
        r0, r1 = max(0, int(np.floor(rows.min()))), min(h - 1, int(np.ceil(rows.max())))
        if c0 > c1 or r0 > r1:
            continue
        gc, gr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        inside = _inside(cols, rows, gc.astype(float), gr.astype(float))
        if not inside.any():
            continue
        u = (gc + 0.5) * sx - 0.5
        v = (gr + 0.5) * sy - 0.5
        rays_cam = np.stack(
            [(u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy, np.ones_like(u)], -1
        )
        rays = rays_cam @ r
        p0, p1, p2 = mesh.vertices[face]
        normal = np.cross(p1 - p0, p2 - p0)
        denom = rays @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            z = ((p0 - c) @ normal) / denom
        world = c + z[..., None] * rays
        ok = inside & np.isfinite(z) & (z > 0)
        if clip is not None:
            ok &= clip.contains(world.reshape(-1, 3)).reshape(ok.shape)
        patch = depth[r0 : r1 + 1, c0 : c1 + 1]
        nearer = ok & (z < patch)
        patch[nearer] = z[nearer]
    drawn = np.isfinite(depth)
    color = np.zeros((h, w, 3), np.uint8)
    color[drawn] = 200
    return Render(color, np.where(drawn, depth, 0).astype(np.float32))


def _inside(xs: np.ndarray, ys: np.ndarray, gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    def edge(a: int, b: int) -> np.ndarray:
        return (xs[b] - xs[a]) * (gy - ys[a]) - (ys[b] - ys[a]) * (gx - xs[a])

    e = np.stack([edge(0, 1), edge(1, 2), edge(2, 0)])
    return np.all(e >= 0, axis=0) | np.all(e <= 0, axis=0)
