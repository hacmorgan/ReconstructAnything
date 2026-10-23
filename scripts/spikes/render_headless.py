"""Spike 3: headless rendering of a mesh and a point cloud from AliceVision cameras.

Renders with moderngl on a standalone EGL context (the NVIDIA GPU over SSH, no display). The
vertex shader applies the AliceVision camera model directly: world-to-camera from the SfM pose,
then the `radialk3` distortion, then the pinhole intrinsics. So renders line up with the raw
photos, without undistorting anything.

Default run (on enzo): the Spike 0 `mini6` mesh from its first camera, overlaid on that photo,
plus a point-cloud render and a silhouette mask, then a timed batch over every camera.

See docs/devtools/spikes/2026-10-spike3-render.md.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import moderngl
import numpy as np
import trimesh
from PIL import Image

SPIKE0_CACHE = Path.home() / ".local/share/reconstruct-anything/spikes/spike0/full/MeshroomCache"
DEFAULT_SFM = (
    SPIKE0_CACHE / "StructureFromMotion/d888d42c9977b6f481adbb58175127fae76490ce/cameras.sfm"
)
DEFAULT_MESH = SPIKE0_CACHE / "MeshFiltering/177174e3d3875279801dff9a02e5c7cfd9525383/mesh.obj"
# Meshing writes the dense cloud only as Alembic; the PLY is converted once with
# aliceVision_convertSfMFormat --describerTypes unknown (see the spike doc).
DEFAULT_POINTS = Path.home() / ".local/share/reconstruct-anything/spikes/spike3/densePointCloud.ply"

NEAR, FAR = 0.01, 1000.0

CAMERA_GLSL = """
uniform mat3 R;        // world to camera (OpenCV axes: x right, y down, z forward)
uniform vec3 C;        // camera centre in world
uniform vec4 K;        // fx, fy, cx, cy in full-resolution pixels
uniform vec2 size;     // full-resolution image width, height
uniform vec3 dist;     // radialk3 k1, k2, k3
uniform float r2max;   // distortion is held constant past this radius (the polynomial folds back)

vec4 project(vec3 world, out vec3 cam) {
    cam = R * (world - C);
    vec2 xy = cam.xy / cam.z;
    float r2 = min(dot(xy, xy), r2max);
    xy *= 1.0 + r2 * (dist.x + r2 * (dist.y + r2 * dist.z));
    vec2 uv = K.xy * xy + K.zw;
    // Assumes AliceVision puts pixel centres at integer coordinates (GL puts them at +0.5).
    vec2 ndc = vec2(2.0 * (uv.x + 0.5) / size.x - 1.0, 1.0 - 2.0 * (uv.y + 0.5) / size.y);
    float zc = (cam.z * (FAR + NEAR) - 2.0 * FAR * NEAR) / (FAR - NEAR);
    return vec4(ndc * cam.z, zc, cam.z);
}
"""

MESH_VS = (
    f"#version 330\n#define NEAR {NEAR}\n#define FAR {FAR}\n"
    + CAMERA_GLSL
    + """
in vec3 in_pos;
out vec3 v_cam;
void main() { gl_Position = project(in_pos, v_cam); }
"""
)

MESH_FS = """
#version 330
in vec3 v_cam;
layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_depth;
void main() {
    vec3 n = normalize(cross(dFdx(v_cam), dFdy(v_cam)));
    float shade = 0.2 + 0.8 * abs(dot(n, normalize(v_cam)));
    // Back faces in orange: holes and thin walls show up as orange through the surface.
    vec3 albedo = gl_FrontFacing ? vec3(0.85, 0.88, 0.95) : vec3(1.0, 0.45, 0.1);
    out_color = vec4(albedo * shade, 1.0);
    out_depth = v_cam.z;
}
"""

POINTS_VS = (
    f"#version 330\n#define NEAR {NEAR}\n#define FAR {FAR}\n"
    + CAMERA_GLSL
    + """
uniform float point_size;
in vec3 in_pos;
in vec3 in_color;
out vec3 v_cam;
out vec3 v_color;
void main() {
    gl_Position = project(in_pos, v_cam);
    gl_PointSize = point_size;
    v_color = in_color;
}
"""
)

POINTS_FS = """
#version 330
in vec3 v_cam;
in vec3 v_color;
uniform vec3 depth_ramp;  // near z, far z, 1 to colour by depth instead of by vertex colour
layout(location = 0) out vec4 out_color;
layout(location = 1) out float out_depth;
void main() {
    float t = clamp((v_cam.z - depth_ramp.x) / (depth_ramp.y - depth_ramp.x), 0.0, 1.0);
    vec3 ramp = mix(vec3(1.0, 0.9, 0.3), vec3(0.15, 0.25, 0.9), t);
    out_color = vec4(depth_ramp.z > 0.5 ? ramp : v_color, 1.0);
    out_depth = v_cam.z;
}
"""


@dataclass(frozen=True)
class Camera:
    """An AliceVision view: world-to-camera rotation, centre and full-resolution intrinsics."""

    view_id: str
    image_path: Path
    width: int
    height: int
    rotation_w2c: np.ndarray
    centre: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    radial_k3: tuple[float, float, float]


def load_cameras(sfm_path: Path) -> list[Camera]:
    """Read every posed view of an AliceVision SfM JSON (`.sfm`/`.json`, all values strings)."""
    data = json.loads(sfm_path.read_text())
    intrinsics = {i["intrinsicId"]: i for i in data["intrinsics"]}
    poses = {p["poseId"]: p["pose"]["transform"] for p in data.get("poses", [])}
    cameras = []
    for view in data["views"]:
        if view["poseId"] not in poses:
            continue
        intr = intrinsics[view["intrinsicId"]]
        if intr["type"] != "pinhole":
            raise ValueError(f"unsupported intrinsic type {intr['type']!r}")
        if intr.get("distortionType", "none") not in ("none", "radialk3"):
            raise ValueError(f"unsupported distortion {intr['distortionType']!r}")
        width, height = int(intr["width"]), int(intr["height"])
        fx = float(intr["focalLength"]) / float(intr["sensorWidth"]) * width
        offset = [float(v) for v in intr["principalPoint"]]
        k = [float(v) for v in intr.get("distortionParams") or []] + [0.0, 0.0, 0.0]
        transform = poses[view["poseId"]]
        # Stored row-major, the matrix is camera-to-world; its transpose maps world to camera.
        rotation_c2w = np.array([float(v) for v in transform["rotation"]]).reshape(3, 3)
        cameras.append(
            Camera(
                view_id=view["viewId"],
                image_path=Path(view["path"]),
                width=width,
                height=height,
                rotation_w2c=rotation_c2w.T,
                centre=np.array([float(v) for v in transform["center"]]),
                fx=fx,
                fy=fx / float(intr.get("pixelRatio", "1")),
                cx=width / 2 + offset[0],
                cy=height / 2 + offset[1],
                radial_k3=(k[0], k[1], k[2]),
            )
        )
    return cameras


@dataclass
class Render:
    color: np.ndarray  # (h, w, 3) uint8
    depth: np.ndarray  # (h, w) float32 camera z, 0 where nothing was drawn

    @property
    def mask(self) -> np.ndarray:
        return self.depth > 0


class HeadlessRenderer:
    """One EGL context and framebuffer; geometry is uploaded once and reused for every camera."""

    def __init__(self, width: int, height: int) -> None:
        self.ctx = moderngl.create_standalone_context(backend="egl")
        self.size = (width, height)
        self.color_tex = self.ctx.renderbuffer(self.size, components=4)
        self.depth_tex = self.ctx.renderbuffer(self.size, components=1, dtype="f4")
        self.fbo = self.ctx.framebuffer(
            color_attachments=[self.color_tex, self.depth_tex],
            depth_attachment=self.ctx.depth_renderbuffer(self.size),
        )
        self.mesh_prog = self.ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
        self.points_prog = self.ctx.program(vertex_shader=POINTS_VS, fragment_shader=POINTS_FS)
        self.mesh_vao: moderngl.VertexArray | None = None
        self.points_vao: moderngl.VertexArray | None = None
        self.points: np.ndarray | None = None
        self.points_uncoloured = False

    @property
    def gl_renderer(self) -> str:
        return str(self.ctx.info["GL_RENDERER"])

    def set_mesh(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        vbo = self.ctx.buffer(np.ascontiguousarray(vertices, dtype="f4"))
        ibo = self.ctx.buffer(np.ascontiguousarray(faces, dtype="i4"))
        self.mesh_vao = self.ctx.vertex_array(self.mesh_prog, [(vbo, "3f", "in_pos")], ibo)

    def set_points(self, points: np.ndarray, colors: np.ndarray) -> None:
        self.points = np.asarray(points)
        # Meshing's dense cloud carries no colour (all white but the green camera centres that
        # convertSfMFormat adds); colour such clouds by depth.
        _, counts = np.unique(colors, axis=0, return_counts=True)
        self.points_uncoloured = bool(counts.max() > 0.99 * len(colors))
        data = np.hstack([points, colors]).astype("f4")
        vbo = self.ctx.buffer(np.ascontiguousarray(data))
        self.points_vao = self.ctx.vertex_array(
            self.points_prog, [(vbo, "3f 3f", "in_pos", "in_color")]
        )

    def _set_camera(self, prog: moderngl.Program, cam: Camera) -> None:
        # GLSL matrices are column-major: writing R.T row by row writes R column by column.
        prog["R"].write(np.ascontiguousarray(cam.rotation_w2c.T, dtype="f4"))
        prog["C"].value = tuple(cam.centre)
        prog["K"].value = (cam.fx, cam.fy, cam.cx, cam.cy)
        prog["size"].value = (cam.width, cam.height)
        prog["dist"].value = cam.radial_k3
        corner = np.hypot(cam.width, cam.height) / cam.fx  # normalised radius of the far corner
        prog["r2max"].value = float((1.5 * corner) ** 2)

    def _draw(self, prog: moderngl.Program, vao: moderngl.VertexArray, mode: int) -> Render:
        self.fbo.use()
        self.fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.PROGRAM_POINT_SIZE)
        vao.render(mode)
        w, h = self.size
        color = np.frombuffer(self.fbo.read(components=3, attachment=0), np.uint8)
        depth = np.frombuffer(self.fbo.read(components=1, attachment=1, dtype="f4"), np.float32)
        # GL rows run bottom-up; flip so row 0 is the top of the photo.
        return Render(color.reshape(h, w, 3)[::-1].copy(), depth.reshape(h, w)[::-1].copy())

    def render_mesh(self, cam: Camera) -> Render:
        assert self.mesh_vao is not None, "set_mesh first"
        self._set_camera(self.mesh_prog, cam)
        return self._draw(self.mesh_prog, self.mesh_vao, moderngl.TRIANGLES)

    def render_points(self, cam: Camera, point_size: float = 2.0) -> Render:
        assert self.points_vao is not None, "set_points first"
        self._set_camera(self.points_prog, cam)
        self.points_prog["point_size"].value = point_size
        near_far = (0.0, 1.0)
        if self.points_uncoloured:
            assert self.points is not None
            z = (self.points - cam.centre) @ cam.rotation_w2c[2]
            near_far = tuple(np.percentile(z[z > 0], [2, 98])) if np.any(z > 0) else near_far
        self.points_prog["depth_ramp"].value = (*near_far, float(self.points_uncoloured))
        return self._draw(self.points_prog, self.points_vao, moderngl.POINTS)


def load_mesh(path: Path, from_obj_frame: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Load a mesh in SfM world coordinates.

    AliceVision's Meshing, MeshFiltering and Texturing OBJs are the SfM frame turned 180 degrees
    about x, (x, -y, -z); `from_obj_frame` undoes that. The dense cloud and poses are not turned.
    """
    mesh = trimesh.load(path, force="mesh", process=False)
    vertices = np.asarray(mesh.vertices)
    if from_obj_frame:
        vertices = vertices * (1.0, -1.0, -1.0)
    return vertices, np.asarray(mesh.faces)


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    cloud = trimesh.load(path, process=False)
    points = np.asarray(cloud.vertices)
    colors = getattr(cloud, "colors", None)
    if colors is None or len(colors) != len(points):
        colors = np.full((len(points), 4), 255, np.uint8)
    return points, np.asarray(colors)[:, :3] / 255.0


def silhouette_edge(mask: np.ndarray, width: int = 2) -> np.ndarray:
    """Pixels of `mask` within `width` pixels of its boundary."""
    inner = mask.copy()
    for _ in range(width):
        shrunk = inner.copy()
        shrunk[1:] &= inner[:-1]
        shrunk[:-1] &= inner[1:]
        shrunk[:, 1:] &= inner[:, :-1]
        shrunk[:, :-1] &= inner[:, 1:]
        inner = shrunk
    return mask & ~inner


def overlay(photo: np.ndarray, render: Render, alpha: float = 0.5) -> np.ndarray:
    out = photo.astype(np.float32)
    m = render.mask
    out[m] = (1 - alpha) * out[m] + alpha * render.color[m]
    out[silhouette_edge(m)] = (255, 0, 255)
    return out.astype(np.uint8)


def load_photo(cam: Camera, image_dir: Path | None, size: tuple[int, int]) -> np.ndarray:
    path = image_dir / cam.image_path.name if image_dir else cam.image_path
    # No EXIF transpose: AliceVision works in the stored pixel grid (width x height as on disk).
    with Image.open(path) as img:
        if img.size != (cam.width, cam.height):
            raise ValueError(f"{path}: {img.size} on disk, SfM expects {cam.width}x{cam.height}")
        return np.asarray(img.convert("RGB").resize(size, Image.Resampling.BILINEAR))


def save_png(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, required=True, help="overlay PNG; siblings get _mesh, _points, _mask"
    )
    parser.add_argument(
        "--sfm", type=Path, default=DEFAULT_SFM, help="AliceVision SfM JSON with poses"
    )
    parser.add_argument("--mesh", type=Path, default=DEFAULT_MESH)
    parser.add_argument(
        "--mesh-in-sfm-frame",
        action="store_true",
        help="mesh is already in SfM coordinates (not an AliceVision OBJ)",
    )
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS, help="PLY point cloud")
    parser.add_argument("--image-dir", type=Path, help="look photos up here by file name")
    parser.add_argument("--view-id", help="view to render (default: the first posed view)")
    parser.add_argument("--scale", type=float, default=0.25, help="render size / photo size")
    parser.add_argument("--point-size", type=float, default=2.0)
    parser.add_argument("--repeat", type=int, default=5, help="passes over all cameras for timing")
    args = parser.parse_args()

    cameras = load_cameras(args.sfm)
    cam = (
        next((c for c in cameras if c.view_id == args.view_id), None)
        if args.view_id
        else cameras[0]
    )
    if cam is None:
        parser.error(f"view {args.view_id} has no pose in {args.sfm}")
    size = (round(cam.width * args.scale), round(cam.height * args.scale))

    t0 = time.perf_counter()
    vertices, faces = load_mesh(args.mesh, not args.mesh_in_sfm_frame)
    points, colors = load_points(args.points)
    t1 = time.perf_counter()
    renderer = HeadlessRenderer(*size)
    renderer.set_mesh(vertices, faces)
    renderer.set_points(points, colors)
    t2 = time.perf_counter()
    print(
        f"renderer: {renderer.gl_renderer}; {len(vertices)} vertices, {len(faces)} faces, "
        f"{len(points)} points; render size {size[0]}x{size[1]}"
    )
    print(f"load files {t1 - t0:.2f}s, context + upload {t2 - t1:.2f}s")

    t = time.perf_counter()
    mesh_render = renderer.render_mesh(cam)
    t_mesh = time.perf_counter() - t
    t = time.perf_counter()
    points_render = renderer.render_points(cam, args.point_size)
    t_points = time.perf_counter() - t
    print(
        f"view {cam.view_id}: first mesh render {t_mesh * 1e3:.1f} ms, "
        f"first points render {t_points * 1e3:.1f} ms"
    )
    coverage = mesh_render.mask.mean()
    if coverage == 0:
        raise SystemExit("mesh render is blank")
    print(f"mesh covers {coverage:.1%} of the frame")

    photo = load_photo(cam, args.image_dir, size)
    out: Path = args.out
    save_png(out, overlay(photo, mesh_render))
    save_png(out.with_stem(out.stem + "_mesh"), mesh_render.color)
    save_png(out.with_stem(out.stem + "_points"), points_render.color)
    save_png(out.with_stem(out.stem + "_mask"), (mesh_render.mask * 255).astype(np.uint8))

    for name, render_fn in (("mesh", renderer.render_mesh), ("points", renderer.render_points)):
        t = time.perf_counter()
        for _ in range(args.repeat):
            for c in cameras:
                render_fn(c)
        n = args.repeat * len(cameras)
        dt = (time.perf_counter() - t) / n
        print(
            f"batch {name}: {n} renders over {len(cameras)} cameras, {dt * 1e3:.1f} ms/render "
            "(draw + colour and depth readback)"
        )


if __name__ == "__main__":
    main()
