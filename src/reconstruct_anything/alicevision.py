"""Readers for AliceVision's file formats: SfM JSON, OBJ meshes and ASCII PLY clouds.

One parser per format, shared by evaluation (metrics) and rendering (cameras, geometry). This
module depends on numpy only, so both can import it without importing each other.

- **SfM JSON** (`sfm.json`, `cameras.sfm`): every scalar is a string (`"width": "4032"`,
  `"X": ["0.29", ...]`), so values are converted explicitly; anything that is not a string, and
  any missing key, is an `OutputFormatError` rather than a guess.
- **Focal length in pixels**: the sensor is stored landscape even for portrait images, so the
  image's long side spans the sensor's long side (`SfmIntrinsic.to_pixels`). Meshroom swaps the
  sensor sides when height > width (meshroom/ui/reconstruction.py:253-256), which is the same
  thing for images of the sensor's aspect, and still right for a 16:9 crop of a 4:3 sensor.
- **Meshes** (Meshing, MeshFiltering, Texturing OBJs) are stored turned 180 degrees about x,
  `(x, -y, -z)`, relative to the SfM frame; `read_obj` flips them back. The turn is a proper
  rotation, so face winding survives.
- **OpenMVS meshes and clouds** (Task 32) are written in the SfM frame: no flip
  (`read_obj(..., frame="sfm")`).
- **Converted clouds**: `aliceVision_convertSfMFormat` writes the camera centres into its PLY
  (pure green, ahead of the points); `read_point_cloud` drops them.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

CAMERA_GREEN = (0, 255, 0)
# OBJ coordinates to SfM coordinates (and back: it is its own inverse).
OBJ_TO_SFM = np.array([1.0, -1.0, -1.0])


class OutputFormatError(ValueError):
    """An engine output is not in the format this reader expects."""


# --- SfM ------------------------------------------------------------------------------------


def _str(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise OutputFormatError(f"{what} should be a string, as AliceVision writes it: {value!r}")
    return value


def string_float(value: Any, what: str) -> float:
    text = _str(value, what)
    try:
        return float(text)
    except ValueError:
        raise OutputFormatError(f"{what} is not a number: {value!r}") from None


def string_int(value: Any, what: str) -> int:
    text = _str(value, what)
    try:
        return int(text)
    except ValueError:
        raise OutputFormatError(f"{what} is not an integer: {value!r}") from None


def _floats(values: Any, n: int | None, what: str) -> tuple[float, ...]:
    if not isinstance(values, list) or (n is not None and len(values) != n):
        count = "" if n is None else f" of {n}"
        raise OutputFormatError(f"{what} should be a list{count} strings: {values!r}")
    return tuple(string_float(v, what) for v in values)


@dataclass(frozen=True)
class SfmView:
    view_id: str
    pose_id: str
    intrinsic_id: str
    path: str
    width: int
    height: int


@dataclass(frozen=True)
class SfmIntrinsic:
    intrinsic_id: str
    model: str
    width: int
    height: int
    sensor_width_mm: float
    sensor_height_mm: float
    focal_length_mm: float
    # AliceVision writes -1 when no initial focal length was known (no EXIF, no sensor entry).
    initial_focal_length_mm: float | None
    # Offset of the principal point from the image centre, in pixels.
    principal_point: tuple[float, float] = (0.0, 0.0)
    pixel_ratio: float = 1.0
    distortion_type: str = "none"
    distortion_params: tuple[float, ...] = ()

    def to_pixels(self, mm: float) -> float:
        """A length on the sensor in pixels: the long image side spans the long sensor side."""
        sensor = max(self.sensor_width_mm, self.sensor_height_mm)
        return mm / sensor * max(self.width, self.height)

    @property
    def focal_px(self) -> float:
        return self.to_pixels(self.focal_length_mm)

    @property
    def initial_focal_px(self) -> float | None:
        mm = self.initial_focal_length_mm
        return None if mm is None else self.to_pixels(mm)


@dataclass(frozen=True)
class SfmPose:
    # Camera-to-world, read row-major from `pose.transform.rotation` (Spike 3).
    rotation_c2w: tuple[tuple[float, float, float], ...]
    centre: tuple[float, float, float]


@dataclass(frozen=True)
class SfmData:
    views: tuple[SfmView, ...]
    intrinsics: tuple[SfmIntrinsic, ...]
    poses: Mapping[str, SfmPose]
    landmarks: np.ndarray  # (N, 3) float64, SfM frame
    track_lengths: np.ndarray  # (N,) int64, observations per landmark
    landmark_colors: np.ndarray | None = field(default=None)  # (N, 3) uint8

    @property
    def centres(self) -> Mapping[str, tuple[float, float, float]]:
        """Pose id to camera centre in world (SfM) coordinates."""
        return {pose_id: pose.centre for pose_id, pose in self.poses.items()}

    @property
    def registered(self) -> tuple[SfmView, ...]:
        return tuple(v for v in self.views if v.pose_id in self.poses)

    @property
    def unregistered(self) -> tuple[SfmView, ...]:
        return tuple(v for v in self.views if v.pose_id not in self.poses)

    def intrinsic(self, intrinsic_id: str) -> SfmIntrinsic:
        for intrinsic in self.intrinsics:
            if intrinsic.intrinsic_id == intrinsic_id:
                return intrinsic
        raise OutputFormatError(f"intrinsic {intrinsic_id} is missing from the SfM data")

    def camera_centres(self) -> np.ndarray:
        """Centres of the registered views' poses, (N, 3)."""
        return np.array(list(self.centres.values()), dtype=np.float64).reshape(-1, 3)


def _intrinsic(i: Mapping[str, Any]) -> SfmIntrinsic:
    initial = string_float(i.get("initialFocalLength", "-1"), "initialFocalLength")
    return SfmIntrinsic(
        intrinsic_id=_str(i["intrinsicId"], "intrinsicId"),
        model=_str(i["type"], "type"),
        width=string_int(i["width"], "width"),
        height=string_int(i["height"], "height"),
        sensor_width_mm=string_float(i["sensorWidth"], "sensorWidth"),
        sensor_height_mm=string_float(i["sensorHeight"], "sensorHeight"),
        focal_length_mm=string_float(i["focalLength"], "focalLength"),
        initial_focal_length_mm=initial if initial > 0 else None,
        principal_point=_floats(i.get("principalPoint", ["0", "0"]), 2, "principalPoint"),
        pixel_ratio=string_float(i.get("pixelRatio", "1"), "pixelRatio"),
        distortion_type=_str(i.get("distortionType", "none"), "distortionType"),
        distortion_params=_floats(i.get("distortionParams") or [], None, "distortionParams"),
    )


def _pose(p: Mapping[str, Any]) -> SfmPose:
    transform = p["pose"]["transform"]
    r = _floats(transform["rotation"], 9, "rotation")
    return SfmPose(
        rotation_c2w=(r[0:3], r[3:6], r[6:9]),
        centre=_floats(transform["center"], 3, "center"),
    )


def sfm_from_json(data: Mapping[str, Any], where: str = "SfM JSON") -> SfmData:
    try:
        views = tuple(
            SfmView(
                view_id=_str(v["viewId"], "viewId"),
                pose_id=_str(v["poseId"], "poseId"),
                intrinsic_id=_str(v["intrinsicId"], "intrinsicId"),
                path=_str(v["path"], "path"),
                width=string_int(v["width"], "width"),
                height=string_int(v["height"], "height"),
            )
            for v in data.get("views", ())
        )
        intrinsics = tuple(_intrinsic(i) for i in data.get("intrinsics", ()))
        poses = {_str(p["poseId"], "poseId"): _pose(p) for p in data.get("poses", ())}
        structure = data.get("structure", ())
        landmarks = np.array(
            [_floats(s["X"], 3, "landmark X") for s in structure], dtype=np.float64
        ).reshape(-1, 3)
        colors = None
        if structure and all("color" in s for s in structure):
            colors = np.array([_floats(s["color"], 3, "landmark color") for s in structure]).astype(
                np.uint8
            )
        tracks = np.array([len(s.get("observations", ())) for s in structure], dtype=np.int64)
    except (KeyError, TypeError, AttributeError) as err:
        raise OutputFormatError(f"{where} is missing or misshapes a field: {err!r}") from None
    return SfmData(views, intrinsics, poses, landmarks, tracks, colors)


def read_sfm_json(path: Path) -> SfmData:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as err:
        raise OutputFormatError(f"{path} is not readable SfM JSON: {err}") from None
    if not isinstance(data, dict):
        raise OutputFormatError(f"{path} is not an SfM JSON object")
    return sfm_from_json(data, str(path))


# --- meshes ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray  # (V, 3) float64, SfM frame
    faces: np.ndarray  # (F, 3) int64
    # Texture coordinates, when the OBJ has them: (T, 2) and per face (F, 3) indices into them.
    uvs: np.ndarray | None = None
    face_uvs: np.ndarray | None = None
    # Per face, an index into `materials` (the `usemtl` names in file order).
    face_materials: np.ndarray | None = None
    materials: tuple[str, ...] = ()
    mtllib: str | None = None


def _corner_indices(tokens: Sequence[str], slot: int, what: str, count: int) -> np.ndarray:
    try:
        values = [int(t.split("/")[slot]) for t in tokens]
    except (IndexError, ValueError):
        raise OutputFormatError(f"OBJ faces without {what} indices") from None
    index = np.array(values, dtype=np.int64)
    # OBJ indices are 1-based; negative ones count back from the end.
    return np.where(index < 0, index + count, index - 1)


MeshFrame = Literal["meshroom_obj", "sfm"]


def read_obj(path: Path, *, texture_coords: bool = True, frame: MeshFrame = "meshroom_obj") -> Mesh:
    """A triangle OBJ in the SfM frame. `frame` is the file's: Meshroom writes `(x, -y, -z)` (see
    the module docstring) and is flipped back; OpenMVS writes the SfM frame and is read as is.

    Textures are never decoded here. `texture_coords=False` also skips the UVs and materials,
    for geometry only (rendering), which keeps memory near the vertex and face arrays.
    """
    vertices: list[str] = []
    uvs: list[str] = []
    corners: list[str] = []
    face_material: list[int] = []
    materials: list[str] = []
    mtllib = None
    current = -1
    try:
        with path.open() as f:
            for line in f:
                head, _, rest = line.partition(" ")
                if head == "v":
                    vertices.append(rest)
                elif head == "f":
                    tokens = rest.split()
                    if len(tokens) != 3:
                        raise OutputFormatError(f"{path}: only triangles are supported: {line!r}")
                    corners.extend(tokens)
                    face_material.append(current)
                elif not texture_coords:
                    continue
                elif head == "vt":
                    uvs.append(rest)
                elif head == "usemtl":
                    name = rest.strip()
                    if name not in materials:
                        materials.append(name)
                    current = materials.index(name)
                elif head == "mtllib":
                    mtllib = rest.strip()
        v = np.array([r.split()[:3] for r in vertices], dtype=np.float64).reshape(-1, 3)
        uv = face_uvs = None
        if uvs and corners and len(corners[0].split("/")) > 1 and corners[0].split("/")[1]:
            uv = np.array([r.split()[:2] for r in uvs], dtype=np.float64)
            face_uvs = _corner_indices(corners, 1, "texture", len(uvs)).reshape(-1, 3)
    except (OSError, UnicodeDecodeError, ValueError) as err:
        if isinstance(err, OutputFormatError):
            raise
        raise OutputFormatError(f"{path} is not a readable OBJ: {err}") from None
    faces = _corner_indices(corners, 0, "vertex", len(vertices)).reshape(-1, 3)
    del vertices, corners, uvs
    if faces.size and (faces.min() < 0 or faces.max() >= len(v)):
        raise OutputFormatError(f"{path}: a face refers to a missing vertex")
    return Mesh(
        vertices=v * OBJ_TO_SFM if frame == "meshroom_obj" else v,
        faces=faces,
        uvs=uv,
        face_uvs=face_uvs,
        face_materials=np.array(face_material, dtype=np.int64) if materials else None,
        materials=tuple(materials),
        mtllib=mtllib,
    )


# --- point clouds ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PointCloud:
    points: np.ndarray  # (N, 3) float64, SfM frame
    colors: np.ndarray | None = None  # (N, 3) uint8


_PLY_TYPES = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


@dataclass(frozen=True)
class _PlyHeader:
    properties: list[tuple[str, str]]  # vertex scalars: (name, type)
    lists: list[tuple[str, str]]  # vertex lists: (count type, item type)
    count: int | None
    fmt: str | None
    body: bytes  # everything after end_header (the vertex element first)


def _read_ply_header(path: Path) -> _PlyHeader:
    """The vertex layout of a PLY and its body. For a binary file with vertex lists the body is
    the whole rest of the file, otherwise just the scalar vertex records."""
    try:
        with path.open("rb") as f:
            if f.readline().strip() != b"ply":
                raise OutputFormatError(f"{path} is not a PLY file")
            properties: list[tuple[str, str]] = []
            lists: list[tuple[str, str]] = []
            count = None
            in_vertex = False
            fmt = None
            for raw in f:
                words = raw.decode("ascii", "replace").split()
                if not words or words[0] in ("comment", "obj_info"):
                    continue
                if words[0] == "format":
                    fmt = words[1]
                elif words[0] == "element":
                    in_vertex = words[1] == "vertex"
                    if in_vertex:
                        count = int(words[2])
                    elif count is None:
                        raise OutputFormatError(f"{path}: the vertex element must come first")
                elif words[0] == "property" and in_vertex:
                    if words[1] == "list":
                        lists.append((words[2], words[3]))
                    elif lists:
                        raise OutputFormatError(f"{path}: a vertex scalar follows a list")
                    else:
                        properties.append((words[-1], words[1]))
                elif words[0] == "end_header":
                    break
            if fmt == "binary_little_endian" and count is not None and not lists:
                try:
                    size = sum(np.dtype(_PLY_TYPES[t]).itemsize for _, t in properties)
                except KeyError as err:
                    raise OutputFormatError(f"{path}: unknown PLY type {err}") from None
                body = f.read(size * count)
            else:
                body = f.read()
    except (OSError, ValueError, IndexError) as err:
        if isinstance(err, OutputFormatError):
            raise
        raise OutputFormatError(f"{path} is not a readable PLY: {err}") from None
    return _PlyHeader(properties, lists, count, fmt, body)


def _binary_layout(header: _PlyHeader, path: Path) -> tuple[np.dtype, list[tuple[int, int]]]:
    try:
        dtype = np.dtype([(n, "<" + _PLY_TYPES[t]) for n, t in header.properties])
        list_sizes = [
            (np.dtype(_PLY_TYPES[c]).itemsize, np.dtype(_PLY_TYPES[i]).itemsize)
            for c, i in header.lists
        ]
    except KeyError as err:
        raise OutputFormatError(f"{path}: unknown PLY type {err}") from None
    return dtype, list_sizes


def read_ply_points(path: Path) -> PointCloud:
    """The vertices of a PLY, as stored: ASCII (what `aliceVision_convertSfMFormat` writes) or
    binary little-endian (OpenMVS's clouds, the fused dense cloud). Only the vertex element is
    read, so it must come first. A binary vertex may end in list properties (OpenMVS stores each
    point's views and weights); they are skipped, and must follow every scalar."""
    header = _read_ply_header(path)
    properties, lists, count, fmt, body = (
        header.properties,
        header.lists,
        header.count,
        header.fmt,
        header.body,
    )
    if fmt == "binary_little_endian" and count is not None:
        dtype, list_sizes = _binary_layout(header, path)
    names = [n for n, _ in properties]
    if count is None or not {"x", "y", "z"} <= set(names):
        raise OutputFormatError(f"{path}: no vertex x, y, z")
    if fmt == "binary_little_endian":
        if lists:
            table, _ = _records_before_lists(body, dtype, list_sizes, count, path)
        elif len(body) != dtype.itemsize * count:
            raise OutputFormatError(f"{path}: expected {count} vertices, the file is shorter")
        else:
            table = np.frombuffer(body, dtype=dtype, count=count)
        points = np.stack([table[a].astype(np.float64) for a in "xyz"], axis=1)
        colors = None
        if {"red", "green", "blue"} <= set(names):
            colors = np.stack([table[c] for c in ("red", "green", "blue")], axis=1).astype(np.uint8)
        return PointCloud(points, colors)
    if fmt != "ascii":
        raise OutputFormatError(f"{path}: only ASCII and binary little-endian PLY are supported")
    width = len(names)
    try:
        values = np.array(body.split()[: count * width], dtype=np.float64)
    except ValueError:
        raise OutputFormatError(f"{path}: a vertex value is not a number") from None
    if values.size != count * width:
        raise OutputFormatError(f"{path}: expected {count} vertices, the file is shorter")
    table = values.reshape(count, width)
    column = {name: i for i, name in enumerate(names)}
    points = table[:, [column["x"], column["y"], column["z"]]]
    colors = None
    if {"red", "green", "blue"} <= set(column):
        colors = table[:, [column["red"], column["green"], column["blue"]]].astype(np.uint8)
    return PointCloud(points, colors)


def _records_before_lists(
    body: bytes,
    dtype: np.dtype,
    list_sizes: Sequence[tuple[int, int]],
    count: int,
    path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    """The scalar prefix of `count` variable-length vertex records (scalars, then lists), and the
    length of each record's first list.

    Each record's offset depends on every list length before it, so the walk is sequential; it
    stays in Python (about 0.2 s per million records), which is small beside reading the file.
    """
    if any(c != 1 for c, _ in list_sizes):
        raise OutputFormatError(f"{path}: only one-byte list counts are supported")
    prefix = dtype.itemsize
    offsets = np.empty(count, dtype=np.int64)
    first_lengths = np.empty(count, dtype=np.int32)
    position = 0
    try:
        for k in range(count):
            offsets[k] = position
            position += prefix
            first_lengths[k] = body[position]
            for _, item in list_sizes:
                position += 1 + body[position] * item
    except IndexError:
        raise OutputFormatError(f"{path}: expected {count} vertices, the file is shorter") from None
    if position > len(body):
        raise OutputFormatError(f"{path}: expected {count} vertices, the file is shorter")
    raw = np.frombuffer(body, dtype=np.uint8)
    rows = raw[offsets[:, None] + np.arange(prefix)]
    return np.ascontiguousarray(rows).view(dtype).reshape(count), first_lengths


def read_ply_view_counts(path: Path) -> np.ndarray:
    """Each vertex's number of views: the length of its first list property, which is where
    OpenMVS writes the view indices. Binary little-endian only."""
    header = _read_ply_header(path)
    if header.fmt != "binary_little_endian" or header.count is None or not header.lists:
        raise OutputFormatError(f"{path}: no binary vertex list properties to count views from")
    dtype, list_sizes = _binary_layout(header, path)
    _, counts = _records_before_lists(header.body, dtype, list_sizes, header.count, path)
    return counts


def read_point_cloud(path: Path, camera_centres: np.ndarray | None = None) -> PointCloud:
    """A converted cloud without the camera centres the converter adds.

    A point is a camera centre when it is pure green and, given `camera_centres` (the SfM's),
    sits on one of them (the PLY keeps six significant digits). Without centres, or when no
    green point sits on any of them, the leading run of pure-green points is dropped: the
    converter writes the centres first.
    """
    cloud = read_ply_points(path)
    if cloud.colors is None:
        return cloud
    green = np.all(cloud.colors == CAMERA_GREEN, axis=1)
    drop = np.zeros(len(green), dtype=bool)
    candidates = np.flatnonzero(green)
    if camera_centres is not None and len(camera_centres) and candidates.size:
        gap = np.linalg.norm(
            cloud.points[candidates, None, :] - camera_centres[None, :, :], axis=2
        ).min(axis=1)
        scale = np.maximum(1.0, np.abs(camera_centres).max())
        drop[candidates[gap <= 1e-4 * scale]] = True
    if not drop.any():
        leading = int(np.argmin(green)) if not green.all() else len(green)
        drop[:leading] = True
    return PointCloud(cloud.points[~drop], cloud.colors[~drop])


def read_dense_cloud(path: Path, camera_centres: np.ndarray | None = None) -> np.ndarray:
    """A converted dense cloud's points (see `read_point_cloud`)."""
    return read_point_cloud(path, camera_centres).points
