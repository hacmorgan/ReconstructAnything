"""Headless rendering of meshes and point clouds from AliceVision cameras (moderngl on EGL).

Promoted from Spike 3 (`scripts/spikes/render_headless.py`). The vertex shader applies the
camera model of `cameras.py` exactly: world-to-camera, `radialk3` distortion, then the pinhole
intrinsics at full resolution, mapped to normalised device coordinates. So a render at any
scale lines up with the raw photo, and nothing is undistorted.

One context serves every camera; geometry is uploaded once. A render returns colour and
camera-space depth as arrays in memory; nothing is written to disk here.

VRAM: the geometry (16 bytes a vertex, 12 a face, 24 a point) plus at most two framebuffers of
12 bytes a pixel (a 4032x3024 one is ~146 MB). It is held for the renderer's life, so release
it (or use it as a context manager) before an engine run needs the GPU.
"""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol, Self

import moderngl
import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

from ..alicevision import Mesh, PointCloud
from .cameras import Camera, Mat3, Vec3

# The far plane sits this far past the geometry's bounding sphere, and the near plane is never
# closer than this share of the far plane (24-bit depth keeps ~4 significant digits there).
_CLIP_PADDING = 1.05
_NEAR_SHARE_OF_FAR = 1e-4
# Points coloured by depth span these depth percentiles, per camera.
_DEPTH_RAMP_PERCENTILES = (2, 98)
# A cloud whose points almost all share one colour carries none (Meshing's dense cloud is all
# white); it is coloured by depth instead.
_UNCOLOURED_SHARE = 0.99
# Framebuffers kept for reuse, most recent sizes first: a fixed-view sheet and a reprojection
# pass each use one size.
_FRAMEBUFFERS_KEPT = 2

CAMERA_GLSL = """
uniform mat3 R;        // world to camera (OpenCV axes: x right, y down, z forward)
uniform vec3 C;        // camera centre in world
uniform vec4 K;        // fx, fy, cx, cy in full-resolution pixels
uniform vec2 size;     // full-resolution image width, height
uniform vec3 dist;     // radialk3 k1, k2, k3
uniform float r2max;   // distortion is held constant past this radius (the polynomial folds back)
uniform vec2 clip;     // near, far camera depth

vec4 project(vec3 world, out vec3 cam) {
    cam = R * (world - C);
    vec2 xy = cam.xy / cam.z;
    float r2 = min(dot(xy, xy), r2max);
    xy *= 1.0 + r2 * (dist.x + r2 * (dist.y + r2 * dist.z));
    vec2 uv = K.xy * xy + K.zw;
    // Assumes AliceVision puts pixel centres at integer coordinates (GL puts them at +0.5).
    vec2 ndc = vec2(2.0 * (uv.x + 0.5) / size.x - 1.0, 1.0 - 2.0 * (uv.y + 0.5) / size.y);
    float zc = (cam.z * (clip.y + clip.x) - 2.0 * clip.y * clip.x) / (clip.y - clip.x);
    return vec4(ndc * cam.z, zc, cam.z);
}
"""

CLIP_GLSL = """
in vec3 v_world;
uniform bool clip_on;
uniform mat3 clip_axes;   // world to box axes
uniform vec3 clip_centre;
uniform vec3 clip_half;

bool clipped() {
    return clip_on && any(greaterThan(abs(clip_axes * (v_world - clip_centre)), clip_half));
}
"""

MESH_VS = (
    "#version 330\n"
    + CAMERA_GLSL
    + """
in vec3 in_pos;
out vec3 v_cam;
out vec3 v_world;
void main() {
    gl_Position = project(in_pos, v_cam);
    v_world = in_pos;
}
"""
)

MESH_FS = (
    "#version 330\n"
    + CLIP_GLSL
    + """
in vec3 v_cam;
layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_depth;
void main() {
    if (clipped()) discard;
    vec3 n = normalize(cross(dFdx(v_cam), dFdy(v_cam)));
    float shade = 0.2 + 0.8 * abs(dot(n, normalize(v_cam)));
    // Back faces in orange: holes and thin walls show up as orange through the surface.
    vec3 albedo = gl_FrontFacing ? vec3(0.85, 0.88, 0.95) : vec3(1.0, 0.45, 0.1);
    out_color = vec4(albedo * shade, 1.0);
    out_depth = v_cam.z;
}
"""
)

POINTS_VS = (
    "#version 330\n"
    + CAMERA_GLSL
    + """
uniform float point_size;
in vec3 in_pos;
in vec3 in_color;
out vec3 v_cam;
out vec3 v_world;
out vec3 v_color;
void main() {
    gl_Position = project(in_pos, v_cam);
    v_world = in_pos;
    gl_PointSize = point_size;
    v_color = in_color;
}
"""
)

POINTS_FS = (
    "#version 330\n"
    + CLIP_GLSL
    + """
in vec3 v_cam;
in vec3 v_color;
uniform vec3 depth_ramp;  // near z, far z, 1 to colour by depth instead of by vertex colour
layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_depth;
void main() {
    if (clipped()) discard;
    float t = clamp((v_cam.z - depth_ramp.x) / (depth_ramp.y - depth_ramp.x), 0.0, 1.0);
    vec3 ramp = mix(vec3(1.0, 0.9, 0.3), vec3(0.15, 0.25, 0.9), t);
    out_color = vec4(depth_ramp.z > 0.5 ? ramp : v_color, 1.0);
    out_depth = v_cam.z;
}
"""
)


class ClipBox(BaseModel):
    """An oriented box; geometry outside it is not drawn (a scene's room, floor, neighbours)."""

    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    centre: Vec3
    # Rows are the box axes as world unit vectors.
    axes: Mat3
    half_extents: Vec3

    @model_validator(mode="after")
    def _orthonormal(self) -> Self:
        axes = np.array(self.axes)
        if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-4):
            raise ValueError("clip box axes must be orthonormal")
        if min(self.half_extents) <= 0:
            raise ValueError("clip box half extents must be positive")
        return self

    def contains(self, points: np.ndarray) -> np.ndarray:
        local = (np.asarray(points) - self.centre) @ np.array(self.axes).T
        return np.all(np.abs(local) <= self.half_extents, axis=1)


@dataclass(frozen=True)
class Render:
    """Colour `(h, w, 3)` uint8 and camera depth `(h, w)` float32, 0 where nothing was drawn."""

    color: np.ndarray
    depth: np.ndarray

    @property
    def mask(self) -> np.ndarray:
        return self.depth > 0


class SceneRenderer(Protocol):
    """What evaluation needs from a renderer; `Renderer` is the GPU one."""

    def set_mesh(self, mesh: Mesh) -> None: ...

    def set_points(self, cloud: PointCloud) -> None: ...

    def render_mesh(
        self, camera: Camera, *, scale: float = 1.0, clip: ClipBox | None = None
    ) -> Render: ...

    def render_points(
        self,
        camera: Camera,
        *,
        scale: float = 1.0,
        point_size: float = 2.0,
        clip: ClipBox | None = None,
    ) -> Render: ...


def egl_context() -> moderngl.Context:
    """A standalone EGL context: the GPU over SSH with no display, or llvmpipe when
    `__EGL_VENDOR_LIBRARY_FILENAMES` points at Mesa and `LIBGL_ALWAYS_SOFTWARE=1`."""
    return moderngl.create_standalone_context(backend="egl")


@dataclass(frozen=True)
class _Uploaded:
    vao: moderngl.VertexArray
    buffers: tuple[moderngl.Buffer, ...]
    centre: np.ndarray
    radius: float


class Renderer:
    """One GL context; the current mesh and point cloud stay uploaded across renders."""

    def __init__(self, context_factory: Callable[[], moderngl.Context] = egl_context) -> None:
        self._ctx = context_factory()
        try:
            self._mesh_prog = self._ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
            self._points_prog = self._ctx.program(
                vertex_shader=POINTS_VS, fragment_shader=POINTS_FS
            )
        except BaseException:
            self._ctx.release()
            raise
        self._framebuffers: OrderedDict[tuple[int, int], moderngl.Framebuffer] = OrderedDict()
        self._mesh: _Uploaded | None = None
        self._points: _Uploaded | None = None
        self._cloud_points: np.ndarray | None = None
        self._uncoloured = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()

    def release(self) -> None:
        self._ctx.release()

    @property
    def gl_renderer(self) -> str:
        return str(self._ctx.info["GL_RENDERER"])

    def set_mesh(self, mesh: Mesh) -> None:
        if not len(mesh.faces):
            raise ValueError("the mesh has no faces")
        _release(self._mesh)
        vbo = self._ctx.buffer(np.ascontiguousarray(mesh.vertices, dtype="f4"))
        ibo = self._ctx.buffer(np.ascontiguousarray(mesh.faces, dtype="i4"))
        vao = self._ctx.vertex_array(self._mesh_prog, [(vbo, "3f", "in_pos")], ibo)
        self._mesh = _Uploaded(vao, (vbo, ibo), *_bounding_sphere(mesh.vertices))

    def set_points(self, cloud: PointCloud) -> None:
        if not len(cloud.points):
            raise ValueError("the point cloud is empty")
        _release(self._points)
        self._uncoloured = _uncoloured(cloud.colors)
        if self._uncoloured or cloud.colors is None:
            colors = np.ones_like(cloud.points)
        else:
            colors = np.asarray(cloud.colors, dtype=np.float64) / 255.0
        data = np.ascontiguousarray(np.hstack([cloud.points, colors]), dtype="f4")
        vbo = self._ctx.buffer(data)
        vao = self._ctx.vertex_array(self._points_prog, [(vbo, "3f 3f", "in_pos", "in_color")])
        self._points = _Uploaded(vao, (vbo,), *_bounding_sphere(cloud.points))
        self._cloud_points = np.asarray(cloud.points, dtype=np.float64)

    def render_mesh(
        self, camera: Camera, *, scale: float = 1.0, clip: ClipBox | None = None
    ) -> Render:
        if self._mesh is None:
            raise RuntimeError("set_mesh before render_mesh")
        self._set_camera(self._mesh_prog, camera, self._mesh)
        _set_clip(self._mesh_prog, clip)
        return self._draw(self._mesh.vao, moderngl.TRIANGLES, camera.scaled_size(scale))

    def render_points(
        self,
        camera: Camera,
        *,
        scale: float = 1.0,
        point_size: float = 2.0,
        clip: ClipBox | None = None,
    ) -> Render:
        if self._points is None or self._cloud_points is None:
            raise RuntimeError("set_points before render_points")
        self._set_camera(self._points_prog, camera, self._points)
        _set_clip(self._points_prog, clip)
        self._points_prog["point_size"].value = point_size
        near_far = (0.0, 1.0)
        if self._uncoloured:
            points = self._cloud_points
            if clip is not None:
                points = points[clip.contains(points)]
            z = (points - camera.centre_vector) @ camera.forward
            if np.any(z > 0):
                low, high = np.percentile(z[z > 0], _DEPTH_RAMP_PERCENTILES)
                near_far = (float(low), float(max(high, low + 1e-9)))
        self._points_prog["depth_ramp"].value = (*near_far, float(self._uncoloured))
        return self._draw(self._points.vao, moderngl.POINTS, camera.scaled_size(scale))

    def _set_camera(self, prog: moderngl.Program, camera: Camera, geometry: _Uploaded) -> None:
        # GLSL matrices are column-major: writing R.T row by row writes R column by column.
        prog["R"].write(np.ascontiguousarray(camera.rotation_matrix.T, dtype="f4"))
        prog["C"].value = camera.centre
        prog["K"].value = (camera.fx, camera.fy, camera.cx, camera.cy)
        prog["size"].value = (camera.width, camera.height)
        prog["dist"].value = camera.radial_k3
        prog["r2max"].value = camera.r2_limit
        prog["clip"].value = _clip_planes(camera, geometry)

    def _framebuffer(self, size: tuple[int, int]) -> moderngl.Framebuffer:
        fbo = self._framebuffers.get(size)
        if fbo is not None:
            self._framebuffers.move_to_end(size)
        else:
            while len(self._framebuffers) >= _FRAMEBUFFERS_KEPT:
                _, old = self._framebuffers.popitem(last=False)
                _release_framebuffer(old)
            fbo = self._ctx.framebuffer(
                color_attachments=[
                    self._ctx.renderbuffer(size, components=4),
                    self._ctx.renderbuffer(size, components=1, dtype="f4"),
                ],
                depth_attachment=self._ctx.depth_renderbuffer(size),
            )
            self._framebuffers[size] = fbo
        return fbo

    def _draw(self, vao: moderngl.VertexArray, mode: int, size: tuple[int, int]) -> Render:
        fbo = self._framebuffer(size)
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self._ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        vao.render(mode)
        w, h = size
        color = np.frombuffer(fbo.read(components=3, attachment=0), np.uint8)
        depth = np.frombuffer(fbo.read(components=1, attachment=1, dtype="f4"), np.float32)
        # GL rows run bottom-up; flip so row 0 is the top of the image.
        return Render(color.reshape(h, w, 3)[::-1].copy(), depth.reshape(h, w)[::-1].copy())


def _uncoloured(colors: np.ndarray | None) -> bool:
    if colors is None or len(colors) == 0:
        return True
    _, counts = np.unique(np.asarray(colors), axis=0, return_counts=True)
    return bool(counts.max() > _UNCOLOURED_SHARE * len(colors))


def _release_framebuffer(fbo: moderngl.Framebuffer) -> None:
    for attachment in (*fbo.color_attachments, fbo.depth_attachment):
        if attachment is not None:
            attachment.release()
    fbo.release()


def _set_clip(prog: moderngl.Program, clip: ClipBox | None) -> None:
    prog["clip_on"].value = clip is not None
    if clip is not None:
        # Column-major, as for R in _set_camera.
        prog["clip_axes"].write(np.ascontiguousarray(np.array(clip.axes).T, dtype="f4"))
        prog["clip_centre"].value = clip.centre
        prog["clip_half"].value = clip.half_extents


def _bounding_sphere(points: np.ndarray) -> tuple[np.ndarray, float]:
    low, high = points.min(axis=0), points.max(axis=0)
    centre = (low + high) / 2
    return centre, float(np.linalg.norm(high - centre))


def _clip_planes(camera: Camera, geometry: _Uploaded) -> tuple[float, float]:
    distance = float(np.linalg.norm(camera.centre_vector - geometry.centre))
    reach = geometry.radius * _CLIP_PADDING
    far = max(distance + reach, 1e-6)
    return max(far * _NEAR_SHARE_OF_FAR, distance - reach), far


def _release(uploaded: _Uploaded | None) -> None:
    if uploaded is not None:
        uploaded.vao.release()
        for buffer in uploaded.buffers:
            buffer.release()
