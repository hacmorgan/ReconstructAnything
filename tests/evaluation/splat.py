"""A CPU stand-in for the GPU renderer, shared by the evaluation tests."""

import numpy as np

from reconstruct_anything.alicevision import Mesh, PointCloud
from reconstruct_anything.render.cameras import Camera, project
from reconstruct_anything.render.renderer import ClipBox, Render


class SplatRenderer:
    """A CPU stand-in for the GPU renderer: projects vertices or points to single pixels."""

    def __init__(self) -> None:
        self.geometry: dict[str, np.ndarray] = {}
        self.calls: list[tuple[str, Camera, float]] = []
        self.clips: list[ClipBox | None] = []

    def set_mesh(self, mesh: Mesh) -> None:
        self.geometry["mesh"] = mesh.vertices

    def set_points(self, cloud: PointCloud) -> None:
        self.geometry["points"] = cloud.points

    def _splat(self, kind: str, camera: Camera, scale: float, clip: ClipBox | None) -> Render:
        self.calls.append((kind, camera, scale))
        self.clips.append(clip)
        w, h = camera.scaled_size(scale)
        points = self.geometry[kind]
        if clip is not None:
            local = (points - clip.centre) @ np.array(clip.axes).T
            points = points[(np.abs(local) <= clip.half_extents).all(axis=1)]
        uv, z = project(camera, points)
        px = np.floor((uv + 0.5) * scale).astype(float)
        keep = (z > 0) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        cols, rows = px[keep, 0].astype(int), px[keep, 1].astype(int)
        color = np.zeros((h, w, 3), np.uint8)
        depth = np.zeros((h, w), np.float32)
        color[rows, cols] = 200
        depth[rows, cols] = z[keep]
        return Render(color, depth)

    def render_mesh(
        self, camera: Camera, *, scale: float = 1.0, clip: ClipBox | None = None
    ) -> Render:
        return self._splat("mesh", camera, scale, clip)

    def render_points(
        self,
        camera: Camera,
        *,
        scale: float = 1.0,
        point_size: float = 2.0,
        clip: ClipBox | None = None,
    ) -> Render:
        return self._splat("points", camera, scale, clip)
