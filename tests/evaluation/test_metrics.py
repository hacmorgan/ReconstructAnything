import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from reconstruct_anything.engine.meshroom_api import MeshroomInstall
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.evaluation import metrics as metrics_module
from reconstruct_anything.evaluation.metrics import (
    NO_REGION,
    ExperimentMetrics,
    Metrics,
    compute_metrics,
    default_region_version,
    evaluate_experiment,
    in_region,
    mesh_metrics,
    metric_deltas,
    run_metrics,
    sparse_metrics,
    texture_metrics,
)
from reconstruct_anything.evaluation.outputs import (
    ConversionError,
    Mesh,
    OutputFormatError,
    RunOutputs,
    alicevision_env,
    convert_dense_cloud,
    locate_outputs,
    read_dense_cloud,
    read_obj,
    read_ply_points,
    read_sfm_json,
    read_sfm_stats,
    run_folders,
)
from reconstruct_anything.experiments import Evaluation
from reconstruct_anything.experiments.supervisor import PLAN_FILE, PlannedNode, RunPlan

FIXTURE = Path(__file__).parent.parent / "fixtures" / "sample_mesh"
SPIKE0_ABC = Path.home() / (
    ".local/share/reconstruct-anything/spikes/spike0/full/MeshroomCache/Meshing/"
    "15b8102fa1049046b21d3b89a63e47bc737d5725/densePointCloud.abc"
)


@dataclass(frozen=True)
class Box:
    """Shaped like Task 22's Object Frame, as far as metrics care."""

    centre: tuple[float, float, float]
    axes: tuple[tuple[float, float, float], ...]
    half_extents: tuple[float, float, float]


@dataclass(frozen=True)
class FirstHalf:
    """A non-box region (as a Mask Set will be): everything with x < 0."""

    def contains(self, points: np.ndarray) -> np.ndarray:
        return points[:, 0] < 0


def _rotation_z(degrees: float) -> tuple[tuple[float, float, float], ...]:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return ((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0))


def _raw_sfm() -> dict:
    return json.loads((FIXTURE / "sfm.json").read_text())


# --- SfM readers ----------------------------------------------------------------------------


def test_sfm_json_is_parsed_from_strings() -> None:
    sfm = read_sfm_json(FIXTURE / "sfm.json")
    raw = _raw_sfm()

    assert len(sfm.views) == 6 and len(sfm.registered) == 6 and sfm.unregistered == ()
    assert sfm.views[0].width == 4032 and sfm.views[0].path.startswith("<DATASET>/")
    assert sfm.landmarks.shape == (len(raw["structure"]), 3)
    assert sfm.landmarks[0].tolist() == [float(x) for x in raw["structure"][0]["X"]]
    assert sfm.track_lengths.tolist() == [len(s["observations"]) for s in raw["structure"]]
    (intrinsic,) = sfm.intrinsics
    raw_i = raw["intrinsics"][0]
    expected = float(raw_i["focalLength"]) / float(raw_i["sensorWidth"]) * 4032
    assert intrinsic.focal_px == pytest.approx(expected)
    assert intrinsic.initial_focal_length_mm == float(raw_i["initialFocalLength"])
    assert sfm.camera_centres().shape == (6, 3)


def test_sfm_json_rejects_values_that_are_not_strings(tmp_path: Path) -> None:
    raw = _raw_sfm()
    raw["views"][0]["width"] = 4032
    path = tmp_path / "sfm.json"
    path.write_text(json.dumps(raw))

    with pytest.raises(OutputFormatError, match="width should be a string"):
        read_sfm_json(path)


def test_unknown_initial_focal_length_reads_as_none(tmp_path: Path) -> None:
    raw = _raw_sfm()
    raw["intrinsics"][0]["initialFocalLength"] = "-1"
    path = tmp_path / "sfm.json"
    path.write_text(json.dumps(raw))

    (intrinsic,) = read_sfm_json(path).intrinsics

    assert intrinsic.initial_focal_length_mm is None and intrinsic.initial_focal_px is None


def test_portrait_focal_length_uses_the_long_sides(tmp_path: Path) -> None:
    raw = _raw_sfm()
    raw["intrinsics"][0].update(
        width="3000",
        height="4000",
        sensorWidth="4.8999443054199219",
        sensorHeight="3.6749582290649414",
        focalLength="3.5778232075239549",
    )
    path = tmp_path / "sfm.json"
    path.write_text(json.dumps(raw))

    (intrinsic,) = read_sfm_json(path).intrinsics

    assert intrinsic.focal_px == pytest.approx(3.5778232075239549 * 4000 / 4.8999443054199219)
    assert intrinsic.focal_px == pytest.approx(2920.7, abs=0.1)


def test_sfm_stats_come_from_stats_json() -> None:
    stats = read_sfm_stats(FIXTURE / "stats.json")

    assert (stats.views, stats.valid_views, stats.poses, stats.points) == (6, 6, 6, 9202)
    assert stats.residual_px == pytest.approx(0.64245985417594342)


def test_unreadable_stats_json_is_a_format_error(tmp_path: Path) -> None:
    (tmp_path / "stats.json").write_text('{"sfm": {"views": 6}}')

    with pytest.raises(OutputFormatError):
        read_sfm_stats(tmp_path / "stats.json")


# --- S1 metrics -----------------------------------------------------------------------------


def test_sparse_metrics_from_the_fixture() -> None:
    sfm = read_sfm_json(FIXTURE / "sfm.json")
    tracks = np.array([len(s["observations"]) for s in _raw_sfm()["structure"]])

    sparse = sparse_metrics(read_sfm_stats(FIXTURE / "stats.json"), sfm)

    assert sparse.cameras_total == 6 and sparse.cameras_registered == 6
    assert sparse.registered_share == 1.0 and sparse.unregistered == ()
    assert sparse.points == 9202
    assert sparse.reprojection_error_px == pytest.approx(0.642, abs=1e-3)
    assert sparse.track_length_mean == pytest.approx(tracks.mean())
    assert sparse.track_length_median == np.median(tracks)
    assert sparse.track_length_max == tracks.max() == 6
    (focal,) = sparse.focal
    assert focal.cameras == 6
    assert focal.change == pytest.approx(focal.focal_px / focal.initial_focal_px - 1)
    assert sparse.on_object_share is None


def test_unregistered_views_are_named(tmp_path: Path) -> None:
    raw = _raw_sfm()
    dropped = raw["poses"].pop(2)["poseId"]
    (tmp_path / "sfm.json").write_text(json.dumps(raw))
    stats = json.loads((FIXTURE / "stats.json").read_text())
    stats["sfm"]["poses"] = "5"
    (tmp_path / "stats.json").write_text(json.dumps(stats))

    sparse = sparse_metrics(
        read_sfm_stats(tmp_path / "stats.json"), read_sfm_json(tmp_path / "sfm.json")
    )

    (view,) = (v for v in raw["views"] if v["poseId"] == dropped)
    assert sparse.unregistered == (view["path"],)
    assert sparse.registered_share == pytest.approx(5 / 6)
    assert sparse.focal[0].cameras == 5


def test_sparse_on_object_share_counts_landmarks_in_the_box() -> None:
    sfm = read_sfm_json(FIXTURE / "sfm.json")
    centre = np.median(sfm.landmarks, axis=0)
    box = Box(tuple(centre), _rotation_z(30), (0.5, 0.5, 0.5))
    local = (sfm.landmarks - centre) @ np.array(box.axes).T
    expected = np.all(np.abs(local) <= 0.5, axis=1).mean()

    sparse = sparse_metrics(read_sfm_stats(FIXTURE / "stats.json"), sfm, box)

    assert 0 < sparse.on_object_share < 1
    assert sparse.on_object_share == pytest.approx(expected)


def test_a_rotated_box_holds_exactly_the_points_inside_it() -> None:
    box = Box((1.0, 2.0, 0.0), _rotation_z(45), (1.0, 0.25, 0.5))
    along = np.array(box.axes[0])
    across = np.array(box.axes[1])
    centre = np.array(box.centre)
    points = np.array(
        [
            centre + 0.9 * along,  # in
            centre - 0.9 * along + 0.2 * across,  # in
            centre + 0.3 * across,  # out: past the 0.25 half-width
            centre + (0, 0, 0.6),  # out: above
            centre + 0.9 * np.array([1.0, 0.0, 0.0]),  # out: along world x, not the box axis
        ]
    )

    assert in_region(box, points).tolist() == [True, True, False, False, False]


def test_a_region_that_is_not_a_box_uses_its_own_test() -> None:
    points = np.array([[-1.0, 0, 0], [1.0, 0, 0], [-2.0, 0, 0], [3.0, 0, 0]])

    assert in_region(FirstHalf(), points).tolist() == [True, False, True, False]


# --- meshes ---------------------------------------------------------------------------------


def _write_obj(path: Path, vertices, faces, uvs=None, mtllib=None) -> Path:
    lines = [f"mtllib {mtllib}"] if mtllib else []
    lines += [f"v {x} {y} {z}" for x, y, z in vertices]
    lines += [f"vt {u} {v}" for u, v in (uvs or [])]
    if mtllib:
        lines.append("usemtl material_1001")
    for face in faces:
        if uvs:
            lines.append("f " + " ".join(f"{i + 1}/{i + 1}" for i in face))
        else:
            lines.append("f " + " ".join(str(i + 1) for i in face))
    path.write_text("\n".join(lines) + "\n")
    return path


CUBE_VERTICES = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
CUBE_FACES = [
    (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
    (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
]  # fmt: skip


def _cube(scale=(1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0), faces=CUBE_FACES) -> Mesh:
    vertices = np.array(CUBE_VERTICES, dtype=float) * scale + offset
    return Mesh(vertices=vertices, faces=np.array(faces, dtype=np.int64))


def test_obj_meshes_are_flipped_into_the_sfm_frame(tmp_path: Path) -> None:
    path = _write_obj(tmp_path / "m.obj", [(1, 2, 3), (4, 5, 6), (7, 8, 9)], [(0, 1, 2)])

    mesh = read_obj(path)

    assert mesh.vertices.tolist() == [[1, -2, -3], [4, -5, -6], [7, -8, -9]]
    assert mesh.faces.tolist() == [[0, 1, 2]] and mesh.uvs is None


def test_polygons_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "quad.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n")

    with pytest.raises(OutputFormatError, match="only triangles"):
        read_obj(path)


def test_a_closed_cube_is_one_component_without_holes() -> None:
    mesh = mesh_metrics(_cube(scale=(4.0, 2.0, 1.0)))

    assert (mesh.triangles, mesh.vertices, mesh.components, mesh.holes) == (12, 8, 1, 0)
    assert mesh.largest_component_share == 1.0
    assert mesh.proportions_basis == "principal-axes"
    assert mesh.proportions == pytest.approx((1.0, 0.5, 0.25))


def test_an_open_cube_has_one_hole() -> None:
    assert mesh_metrics(_cube(faces=CUBE_FACES[2:])).holes == 1


def test_floaters_are_counted_and_left_out_of_the_proportions() -> None:
    big = _cube(scale=(4.0, 2.0, 1.0))
    floater = _cube(scale=(0.1, 0.1, 0.1), offset=(50.0, 50.0, 50.0))
    tiny = Mesh(vertices=floater.vertices, faces=floater.faces[:2])
    joined = Mesh(
        vertices=np.concatenate([big.vertices, tiny.vertices]),
        faces=np.concatenate([big.faces, tiny.faces + 8]),
    )

    mesh = mesh_metrics(joined)

    assert mesh.components == 2
    assert mesh.largest_component_share == pytest.approx(12 / 14)
    assert mesh.proportions == pytest.approx((1.0, 0.5, 0.25))


def test_proportions_follow_the_object_frame_axes() -> None:
    axes = np.array(_rotation_z(90))  # frame x is world y

    mesh = mesh_metrics(_cube(scale=(4.0, 2.0, 1.0)), axes)

    assert mesh.proportions_basis == "object-frame"
    assert mesh.proportions == pytest.approx((0.5, 1.0, 0.25))


def test_mesh_metrics_from_the_fixture() -> None:
    mesh = mesh_metrics(read_obj(FIXTURE / "mesh.obj"))

    assert (mesh.triangles, mesh.vertices) == (11752, 6000)
    assert mesh.components >= 1 and 0.9 < mesh.largest_component_share <= 1.0
    assert mesh.holes >= 1  # a tree trunk scanned from one side is open
    assert mesh.proportions[0] == 1.0 and 0 < mesh.proportions[2] <= mesh.proportions[1]


# --- texture --------------------------------------------------------------------------------


def test_untextured_faces_are_the_black_ones(tmp_path: Path) -> None:
    # Two triangles, the second four times the area; the left half of the texture is black.
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 1), (0, 2, 1)]
    uvs = [(0.1, 0.1), (0.2, 0.1), (0.1, 0.2), (0.7, 0.7), (0.8, 0.7), (0.7, 0.8)]
    texture = np.zeros((64, 64, 3), dtype=np.uint8)
    texture[:, 32:] = (200, 120, 40)
    Image.fromarray(texture).save(tmp_path / "texture_1001.png")
    (tmp_path / "texturedMesh.mtl").write_text("newmtl material_1001\nmap_Kd texture_1001.png\n")
    obj = _write_obj(
        tmp_path / "texturedMesh.obj", vertices, [(0, 1, 2), (3, 4, 5)], uvs, "texturedMesh.mtl"
    )

    metrics = compute_metrics(RunOutputs(textured_mesh=obj), tmp_path)

    assert metrics.texture.untextured_face_share == 0.5
    assert metrics.texture.texture_coverage == pytest.approx(4 / 5)


def test_texture_metrics_from_the_fixture() -> None:
    mesh = read_obj(FIXTURE / "texturedMesh.obj")
    image = np.asarray(Image.open(FIXTURE / "texture_1001.png"))

    texture = texture_metrics(mesh, {"material_1001": image})

    assert texture.faces == 8000
    # The crop holds part of the trunk's unseen bottom rim, a few dozen faces.
    assert 0 < texture.untextured_face_share < 0.05
    assert 0.95 < texture.texture_coverage < 1


def test_an_exr_texture_is_reported_absent(tmp_path: Path) -> None:
    for name in ("texturedMesh.obj", "texture_1001.png"):
        shutil.copy(FIXTURE / name, tmp_path / name)
    (tmp_path / "texturedMesh.mtl").write_text("newmtl material_1001\nmap_Kd texture_1001.exr\n")

    metrics = compute_metrics(RunOutputs(textured_mesh=tmp_path / "texturedMesh.obj"), tmp_path)

    assert metrics.texture is None
    assert [name for name, _ in metrics.absent] == ["texture"]
    assert "EXR" in dict(metrics.absent)["texture"]


# --- dense clouds ---------------------------------------------------------------------------


def test_the_converters_camera_centres_are_dropped() -> None:
    raw = read_ply_points(FIXTURE / "densePointCloud.ply")
    centres = read_sfm_json(FIXTURE / "sfm.json").camera_centres()

    points = read_dense_cloud(FIXTURE / "densePointCloud.ply", centres)

    assert len(raw.points) == 15006 and len(points) == 15000
    assert np.all(raw.colors[:6] == (0, 255, 0))
    assert np.array_equal(points, raw.points[6:])


def test_without_centres_the_leading_green_points_are_dropped() -> None:
    points = read_dense_cloud(FIXTURE / "densePointCloud.ply")

    assert len(points) == 15000


def test_a_green_point_away_from_every_camera_is_kept(tmp_path: Path) -> None:
    ply = tmp_path / "dense.ply"
    ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
        "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n1 2 3 0 255 0\n5 5 5 0 255 0\n0 0 0 255 255 255\n"
    )

    points = read_dense_cloud(ply, np.array([[1.0, 2.0, 3.0]]))

    assert points.tolist() == [[5, 5, 5], [0, 0, 0]]


def test_binary_little_endian_ply_is_read(tmp_path: Path) -> None:
    # OpenMVS's dense clouds: float xyz, normals, uchar colours.
    ply = tmp_path / "b.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment OpenMVS\nelement vertex 2\n"
        "property float x\nproperty float y\nproperty float z\nproperty float nx\n"
        "property float ny\nproperty float nz\nproperty uchar red\nproperty uchar green\n"
        "property uchar blue\nelement face 0\nproperty list uchar int vertex_indices\n"
        "end_header\n"
    )
    dtype = np.dtype(
        [(n, "<f4") for n in ("x", "y", "z", "nx", "ny", "nz")]
        + [(c, "u1") for c in ("red", "green", "blue")]
    )
    rows = np.array([(1, 2, 3, 0, 0, 1, 10, 20, 30), (4, 5, 6, 0, 1, 0, 40, 50, 60)], dtype=dtype)
    ply.write_bytes(header.encode() + rows.tobytes())

    cloud = read_ply_points(ply)

    assert cloud.points.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert cloud.colors is not None and cloud.colors.tolist() == [[10, 20, 30], [40, 50, 60]]


def test_openmvs_view_lists_on_vertices_are_skipped(tmp_path: Path) -> None:
    ply = tmp_path / "dense.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float32 x\n"
        "property float32 y\nproperty float32 z\nproperty uint8 red\nproperty uint8 green\n"
        "property uint8 blue\nproperty list uint8 uint32 view_indices\n"
        "property list uint8 float32 view_weights\nend_header\n"
    )
    first = np.array([1, 2, 3], "<f4").tobytes() + bytes([9, 8, 7])
    first += bytes([2]) + np.array([0, 5], "<u4").tobytes() + bytes([2]) + bytes(8)
    second = np.array([4, 5, 6], "<f4").tobytes() + bytes([1, 1, 1])
    second += bytes([1]) + np.array([3], "<u4").tobytes() + bytes([1]) + bytes(4)
    ply.write_bytes(header.encode() + first + second)

    cloud = read_ply_points(ply)

    assert cloud.points.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert cloud.colors is not None and cloud.colors.tolist() == [[9, 8, 7], [1, 1, 1]]
    ply.write_bytes(header.encode() + first + second[:-3])
    with pytest.raises(OutputFormatError, match="shorter"):
        read_ply_points(ply)


def test_truncated_binary_ply_is_rejected(tmp_path: Path) -> None:
    ply = tmp_path / "b.ply"
    ply.write_bytes(
        b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\n"
        b"property float y\nproperty float z\nend_header\n" + bytes(12)
    )
    with pytest.raises(OutputFormatError, match="shorter"):
        read_ply_points(ply)


def test_big_endian_ply_is_rejected(tmp_path: Path) -> None:
    ply = tmp_path / "b.ply"
    ply.write_bytes(
        b"ply\nformat binary_big_endian 1.0\nelement vertex 0\nproperty float x\n"
        b"property float y\nproperty float z\nend_header\n"
    )
    with pytest.raises(OutputFormatError, match="only ASCII and binary little-endian"):
        read_ply_points(ply)


class FakeConvert:
    def __init__(self, returncode: int = 0) -> None:
        self.returncode = returncode
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        self.calls.append((command, kwargs))
        if self.returncode == 0:
            output = Path(command[command.index("--output") + 1])
            output.write_bytes((FIXTURE / "densePointCloud.ply").read_bytes())
        return subprocess.CompletedProcess(command, self.returncode, "", "boost: no such file")


INSTALL = MeshroomInstall(engine_root=Path("/opt/meshroom"), source_tag=Path("/opt/src"))


def test_dense_clouds_are_converted_with_the_engine_environment(tmp_path: Path) -> None:
    abc = tmp_path / "densePointCloud.abc"
    abc.write_bytes(b"abc")
    fake = FakeConvert()

    out = convert_dense_cloud(abc, tmp_path / "eval" / "dense.ply", INSTALL, run=fake)

    ((command, kwargs),) = fake.calls
    assert command[0] == "/opt/meshroom/aliceVision/bin/aliceVision_convertSfMFormat"
    assert command[1:3] == ["--input", str(abc)]
    assert command[-2:] == ["--describerTypes", "unknown"]
    assert kwargs["env"]["ALICEVISION_ROOT"] == "/opt/meshroom/aliceVision"
    assert kwargs["env"]["LD_LIBRARY_PATH"].split(":")[0] == "/opt/meshroom/aliceVision/lib"
    assert out.read_bytes() == (FIXTURE / "densePointCloud.ply").read_bytes()
    assert list(out.parent.iterdir()) == [out]  # no temp file left behind


def test_an_up_to_date_conversion_is_reused(tmp_path: Path) -> None:
    abc = tmp_path / "densePointCloud.abc"
    abc.write_bytes(b"abc")
    fake = FakeConvert()
    out = convert_dense_cloud(abc, tmp_path / "dense.ply", INSTALL, run=fake)
    convert_dense_cloud(abc, out, INSTALL, run=fake)

    assert len(fake.calls) == 1


def test_a_failed_conversion_raises_with_the_log(tmp_path: Path) -> None:
    abc = tmp_path / "densePointCloud.abc"
    abc.write_bytes(b"abc")

    with pytest.raises(ConversionError, match="boost"):
        convert_dense_cloud(abc, tmp_path / "dense.ply", INSTALL, run=FakeConvert(returncode=1))
    assert [p.name for p in tmp_path.iterdir()] == ["densePointCloud.abc"]


def test_the_engine_library_path_goes_first() -> None:
    env = alicevision_env(INSTALL, {"LD_LIBRARY_PATH": "/usr/lib/x", "HOME": "/h"})

    assert env["LD_LIBRARY_PATH"] == "/opt/meshroom/aliceVision/lib:/usr/lib/x"
    assert env["HOME"] == "/h"


@pytest.mark.engine
def test_a_real_dense_cloud_converts(tmp_path: Path) -> None:
    if not SPIKE0_ABC.is_file():
        pytest.skip(f"needs the Spike 0 run's dense cloud at {SPIKE0_ABC}")

    ply = convert_dense_cloud(SPIKE0_ABC, tmp_path / "dense.ply", MeshroomInstall.from_env())

    raw = read_ply_points(ply)
    points = read_dense_cloud(ply, raw.points[:6])
    assert len(raw.points) == 238_343 and len(points) == 238_337


# --- locating a run's outputs and computing everything --------------------------------------

S2_NODES = (
    ("StructureFromMotion_1", {"stats.json": "stats.json"}),
    ("ConvertSfMFormat_1", {"sfm.json": "sfm.json"}),
    ("Meshing_1", {"densePointCloud.abc": None}),
    ("MeshFiltering_1", {"mesh.obj": "mesh.obj"}),
)


def _node(cache: Path, name: str, files: dict, status: str = "SUCCESS") -> Path:
    folder = cache / name.split("_")[0] / f"uid-{name}"
    folder.mkdir(parents=True)
    (folder / "status").write_text(json.dumps({"status": status}))
    for target, source in files.items():
        data = (FIXTURE / source).read_bytes() if source else b"abc"
        (folder / target).write_bytes(data)
    return folder


def _run_dir(tmp_path: Path, nodes=S2_NODES, failed: str | None = None) -> Path:
    cache = tmp_path / "cache"
    planned = [
        PlannedNode(
            name=name,
            node_type=name.split("_")[0],
            folder=str(_node(cache, name, files, "ERROR" if name == failed else "SUCCESS")),
        )
        for name, files in nodes
    ]
    run_dir = tmp_path / "experiments" / "2"
    run_dir.mkdir(parents=True)
    plan = RunPlan(
        experiment=2,
        stage=Stage.S2,
        command=("meshroom_compute",),
        cache_dir=str(cache),
        nodes=tuple(planned),
        to_execute=(),
        cached_starts=(),
        hot_root=str(tmp_path),
        floor_bytes=0,
        poll_seconds=1.0,
    )
    (run_dir / PLAN_FILE).write_text(plan.model_dump_json())
    return run_dir


def test_outputs_are_found_through_the_resolved_folders(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path, failed="MeshFiltering_1")
    # Another experiment's mesh in the same cache must not be picked up.
    _node(tmp_path / "cache", "MeshFiltering_9", {"mesh.obj": "mesh.obj"})

    outputs = locate_outputs(run_folders(run_dir))

    assert outputs.sfm_stats.name == "stats.json" and outputs.sfm_json.name == "sfm.json"
    assert outputs.dense_cloud_abc.name == "densePointCloud.abc"
    assert outputs.mesh is None and outputs.textured_mesh is None
    assert outputs.unavailable == (("MeshFiltering_1", "MeshFiltering_1 is ERROR"),)


def test_a_run_without_a_plan_has_no_outputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_folders(tmp_path)


def test_s1_and_s2_metrics_from_a_run(tmp_path: Path) -> None:
    run_dir = _run_dir(tmp_path)
    fake = FakeConvert()

    metrics = run_metrics(run_dir, install=INSTALL, run=fake)

    assert (run_dir / "evaluation" / "densePointCloud.ply").is_file()
    headline = dict(metrics.headline())
    assert headline["cameras_registered"] == 6 and headline["sparse_points"] == 9202
    assert headline["dense_points"] == 15000
    assert headline["mesh_triangles"] == 11752
    assert {"mesh_proportion_mid", "mesh_proportion_min"} <= set(headline)
    assert "texture_coverage" not in headline
    assert dict(metrics.absent) == {
        "sparse_on_object_share": NO_REGION,
        "dense_on_object_share": NO_REGION,
    }
    Evaluation(metrics=metrics.headline())  # recordable as is


def test_on_object_shares_are_reported_with_a_region(tmp_path: Path) -> None:
    sfm = read_sfm_json(FIXTURE / "sfm.json")
    box = Box(tuple(np.median(sfm.landmarks, axis=0)), _rotation_z(0), (1.0, 1.0, 1.0))

    metrics = run_metrics(_run_dir(tmp_path), region=box, install=INSTALL, run=FakeConvert())

    headline = dict(metrics.headline())
    assert 0 < headline["sparse_on_object_share"] <= 1
    assert 0 <= headline["dense_on_object_share"] <= 1
    assert {"mesh_frame_extent_0", "mesh_frame_extent_1", "mesh_frame_extent_2"} <= set(headline)
    assert metrics.absent == ()


def test_a_failed_conversion_leaves_dense_points_absent(tmp_path: Path) -> None:
    metrics = run_metrics(_run_dir(tmp_path), install=INSTALL, run=FakeConvert(returncode=1))

    assert metrics.dense.points is None and metrics.dense.mesh is not None
    assert "boost" in dict(metrics.absent)["dense_points"]


def test_without_sfm_json_s1_falls_back_to_stats(tmp_path: Path) -> None:
    nodes = (S2_NODES[0],)

    metrics = run_metrics(_run_dir(tmp_path, nodes=nodes), install=INSTALL, run=FakeConvert())

    assert metrics.sparse.points == 9202 and metrics.sparse.track_length_mean is None
    assert {"track_length", "focal_px", "sparse_on_object_share"} <= dict(metrics.absent).keys()


# --- deltas ---------------------------------------------------------------------------------


def test_deltas_from_the_parent() -> None:
    deltas = metric_deltas(
        [("dense_points", 1500.0), ("sparse_points", 900.0), ("mesh_holes", 3.0)],
        [("sparse_points", 1000.0), ("cameras_registered", 6.0), ("mesh_holes", 3.0)],
        parent=1,
    )

    assert deltas.parent == 1
    assert [(c.name, c.delta) for c in deltas.changes] == [
        ("mesh_holes", 0.0),
        ("sparse_points", -100.0),
    ]
    assert deltas.only_here == ("dense_points",)
    assert deltas.only_parent == ("cameras_registered",)


def _experiment(id: int, parent: int | None, run_dir: Path | None, evaluation=None):
    run = SimpleNamespace(run_dir=str(run_dir)) if run_dir else None
    result = SimpleNamespace(warnings=("only 50% of views registered",)) if run_dir else None
    return SimpleNamespace(
        id=id, parent=parent, run=run, result=result, evaluation=evaluation, state="succeeded"
    )


def test_evaluating_an_experiment_reports_deltas_from_the_evaluated_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = _run_dir(tmp_path)
    parent = _experiment(1, None, None, Evaluation(metrics={"sparse_points": 9000.0}))
    child = _experiment(2, 1, run_dir)
    experiments = {1: parent, 2: child}
    monkeypatch.setattr(metrics_module, "get_experiment", lambda job, i: experiments[i])

    result = evaluate_experiment(object(), 2, install=INSTALL, run=FakeConvert())

    assert isinstance(result, ExperimentMetrics) and result.experiment == 2
    (change,) = result.deltas.changes
    assert (change.name, change.parent_value, change.delta) == ("sparse_points", 9000.0, 202.0)
    assert "dense_points" in result.deltas.only_here
    assert result.warnings == ("only 50% of views registered",)
    assert result.evaluation("yes").hypothesis_held == "yes"


def test_an_unevaluated_parent_is_computed_from_its_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_dir = _run_dir(tmp_path / "p", nodes=S2_NODES[:2])
    child_dir = _run_dir(tmp_path / "c")
    experiments = {1: _experiment(1, None, parent_dir), 2: _experiment(2, 1, child_dir)}
    monkeypatch.setattr(metrics_module, "get_experiment", lambda job, i: experiments[i])

    result = evaluate_experiment(object(), 2, install=INSTALL, run=FakeConvert())

    assert result.deltas.only_parent == ()
    assert all(c.delta == 0 for c in result.deltas.changes)
    assert "mesh_triangles" in result.deltas.only_here


def test_a_parent_that_never_ran_gives_no_deltas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    experiments = {1: _experiment(1, None, None), 2: _experiment(2, 1, _run_dir(tmp_path))}
    monkeypatch.setattr(metrics_module, "get_experiment", lambda job, i: experiments[i])

    result = evaluate_experiment(object(), 2, install=INSTALL, run=FakeConvert())

    assert result.deltas is None and result.deltas_absent == "parent experiment 1 never ran"


def test_an_experiment_that_never_ran_cannot_be_evaluated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics_module, "get_experiment", lambda job, i: _experiment(i, None, None))

    with pytest.raises(ValueError, match="has not run"):
        evaluate_experiment(object(), 3)


def test_headline_drops_unknown_values() -> None:
    assert Metrics().headline() == ()


def test_metric_names_are_stable(tmp_path: Path) -> None:
    """Deltas pair metrics by name across experiments, so renaming one breaks comparisons."""
    metrics = run_metrics(_run_dir(tmp_path), install=INSTALL, run=FakeConvert())

    names = {n.split(".")[0] for n, _ in metrics.headline()}

    assert names == {
        "cameras_total", "cameras_registered", "registered_share", "reprojection_error_px",
        "sparse_points", "track_length_mean", "track_length_median", "track_length_p90",
        "track_length_max", "focal_px", "focal_change", "dense_points", "mesh_triangles",
        "mesh_vertices", "mesh_components", "mesh_largest_component_share", "mesh_holes",
        "mesh_proportion_mid", "mesh_proportion_min",
    }  # fmt: skip


# --- review fixes: bad outputs, region versions, registered views ---------------------------


def test_bad_mesh_outputs_are_reported_absent_not_raised(tmp_path: Path) -> None:
    empty = tmp_path / "empty.obj"
    empty.write_text("v 0 0 0\n")
    garbage = tmp_path / "garbage.obj"
    garbage.write_text("v 0 0 zero\nf 1 1 1\n")

    for mesh in (empty, garbage):
        metrics = compute_metrics(RunOutputs(mesh=mesh, textured_mesh=garbage), tmp_path)

        assert metrics.dense is not None and metrics.dense.mesh is None
        assert {"mesh", "texture"} <= dict(metrics.absent).keys()


def test_misshapen_sfm_json_is_a_format_error_and_reported_absent(tmp_path: Path) -> None:
    data = json.loads((FIXTURE / "sfm.json").read_text())
    del data["views"][0]["width"]
    bad = tmp_path / "sfm.json"
    bad.write_text(json.dumps(data))

    with pytest.raises(OutputFormatError, match="width"):
        read_sfm_json(bad)
    metrics = compute_metrics(RunOutputs(sfm_stats=FIXTURE / "stats.json", sfm_json=bad), tmp_path)
    assert metrics.sparse is not None and metrics.sparse.track_length_mean is None
    assert "sfm_json" in dict(metrics.absent)


def test_an_unreadable_parent_gives_no_deltas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "p" / "experiments" / "1"
    broken.mkdir(parents=True)
    (broken / PLAN_FILE).write_text("{not json")
    experiments = {1: _experiment(1, None, broken), 2: _experiment(2, 1, _run_dir(tmp_path))}
    monkeypatch.setattr(metrics_module, "get_experiment", lambda job, i: experiments[i])

    result = evaluate_experiment(object(), 2, install=INSTALL, run=FakeConvert())

    assert result.deltas is None and "unreadable" in result.deltas_absent


def test_a_material_without_a_texture_is_absent_not_untextured(tmp_path: Path) -> None:
    for name in ("texturedMesh.obj", "texture_1001.png"):
        shutil.copy(FIXTURE / name, tmp_path / name)
    (tmp_path / "texturedMesh.mtl").write_text("newmtl material_1001\nKd 1 1 1\n")

    metrics = compute_metrics(RunOutputs(textured_mesh=tmp_path / "texturedMesh.obj"), tmp_path)

    assert metrics.texture is None
    assert "material_1001" in dict(metrics.absent)["texture"]


def test_cameras_registered_counts_the_posed_views(tmp_path: Path) -> None:
    data = json.loads((FIXTURE / "sfm.json").read_text())
    data["poses"] = data["poses"][1:]
    sfm = tmp_path / "sfm.json"
    sfm.write_text(json.dumps(data))

    metrics = compute_metrics(RunOutputs(sfm_stats=FIXTURE / "stats.json", sfm_json=sfm), tmp_path)

    assert metrics.sparse.cameras_total == 6 and metrics.sparse.cameras_registered == 5
    assert len(metrics.sparse.unregistered) == 1


@dataclass(frozen=True)
class VersionedBox(Box):
    version: int = 1
    region_kind: str = "object-frame"


def test_on_object_shares_carry_the_region_version_and_only_delta_within_it(
    tmp_path: Path,
) -> None:
    sfm = read_sfm_json(FIXTURE / "sfm.json")
    centre = tuple(np.median(sfm.landmarks, axis=0))
    outputs = RunOutputs(sfm_stats=FIXTURE / "stats.json", sfm_json=FIXTURE / "sfm.json")

    v1 = compute_metrics(outputs, tmp_path, region=VersionedBox(centre, _rotation_z(0), (1, 1, 1)))
    v2 = compute_metrics(
        outputs, tmp_path, region=VersionedBox(centre, _rotation_z(0), (2, 2, 2), version=2)
    )

    assert v1.region_version == "object-frame-1"
    assert "sparse_on_object_share.object-frame-1" in dict(v1.headline())
    deltas = metric_deltas(v2.headline(), v1.headline(), parent=1)
    assert "sparse_on_object_share.object-frame-2" in deltas.only_here
    assert "sparse_on_object_share.object-frame-1" in deltas.only_parent
    assert all("on_object" not in c.name for c in deltas.changes)


def test_without_a_matching_centre_the_leading_green_run_is_dropped(tmp_path: Path) -> None:
    ply = tmp_path / "dense.ply"
    ply.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
        "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n1 2 3 0 255 0\n0 0 0 255 255 255\n5 5 5 0 255 0\n"
    )

    points = read_dense_cloud(ply, np.array([[9.0, 9.0, 9.0]]))

    assert points.tolist() == [[0, 0, 0], [5, 5, 5]]


@dataclass(frozen=True)
class VersionedMasks:
    version: int = 1
    region_kind: str = "mask-set"

    def contains(self, points: np.ndarray) -> np.ndarray:
        return np.ones(len(points), dtype=bool)


@dataclass(frozen=True)
class UnkindedRegion:
    version: int = 1

    def contains(self, points: np.ndarray) -> np.ndarray:
        return np.ones(len(points), dtype=bool)


def test_region_versions_carry_their_kind_so_frames_and_masks_never_compare() -> None:
    frame = VersionedBox((0, 0, 0), _rotation_z(0), (1, 1, 1), version=3)

    assert default_region_version(frame) == "object-frame-3"
    assert default_region_version(VersionedMasks(version=3)) == "mask-set-3"
    assert default_region_version(Box((0, 0, 0), _rotation_z(0), (1, 1, 1))) is None
    with pytest.raises(ValueError, match="region_kind"):
        default_region_version(UnkindedRegion())
