"""Readers for the engine outputs evaluation scores (Spike 0 layout, Spike 3 conventions).

- **SfM JSON, OBJ meshes and PLY clouds** are parsed by `..alicevision` (re-exported here), the
  one parser per format that rendering shares.
- **SfM statistics** (`StructureFromMotion_1`'s `stats.json`, also all strings): view, pose and
  point counts and the reprojection residual.
- **Dense clouds** exist only as Meshing's `densePointCloud.abc`; `convert_dense_cloud` turns
  one into an ASCII PLY with `aliceVision_convertSfMFormat`, which also writes the camera
  centres into it (pure green, ahead of the points); `read_dense_cloud` drops them.

Outputs are found through the node folders the engine resolved for a run (its `RunPlan`), never
by scanning the cache: a cache holds the outputs of every experiment in the job.

**OpenMVS runs** (Task 32) have their dense cloud as DensifyPointCloud's binary PLY (no camera
centres in it), their mesh as RefineMesh's OBJ and their textured mesh as TextureMesh's OBJ, all
in the SfM frame: `RunOutputs.engine` says which engine made the dense outputs, `mesh_frame` the
frame its OBJs are in, and `read_run_mesh` reads either kind into the SfM frame.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..alicevision import (
    CAMERA_GREEN,
    OBJ_TO_SFM,
    Mesh,
    MeshFrame,
    OutputFormatError,
    PointCloud,
    SfmData,
    SfmIntrinsic,
    SfmPose,
    SfmView,
    read_dense_cloud,
    read_obj,
    read_ply_points,
    read_point_cloud,
    read_sfm_json,
    sfm_from_json,
    string_float,
    string_int,
)
from ..engine.meshroom_api import MeshroomInstall
from ..engine.stages import NODES, DenseEngine
from ..experiments.node_status import SUCCESS, node_status
from ..experiments.supervisor import PLAN_FILE, RunPlan, read_model

SFM_NODE = "StructureFromMotion_1"
SFM_JSON_NODE = "ConvertSfMFormat_1"
MESHING_NODE = "Meshing_1"
MESH_NODE = "MeshFiltering_1"
TEXTURING_NODE = "Texturing_1"
OPENMVS_CLOUD_NODE = "DensifyPointCloud_1"
OPENMVS_MESH_NODE = "RefineMesh_1"
OPENMVS_TEXTURED_NODE = "TextureMesh_1"

CONVERT_TOOL = "aliceVision_convertSfMFormat"


class ConversionError(RuntimeError):
    """`aliceVision_convertSfMFormat` failed."""


# --- SfM statistics ---------------------------------------------------------------------


@dataclass(frozen=True)
class SfmStats:
    views: int
    valid_views: int
    poses: int
    points: int
    residual_px: float


def read_sfm_stats(path: Path) -> SfmStats:
    try:
        sfm = json.loads(path.read_text())["sfm"]
        return SfmStats(
            views=string_int(sfm["views"], "views"),
            valid_views=string_int(sfm["validViews"], "validViews"),
            poses=string_int(sfm["poses"], "poses"),
            points=string_int(sfm["points"], "points"),
            residual_px=string_float(sfm["residual"], "residual"),
        )
    except (OSError, ValueError, KeyError, TypeError) as err:
        if isinstance(err, OutputFormatError):
            raise
        raise OutputFormatError(f"{path} is not a readable SfM stats.json: {err!r}") from None


# --- meshes ---------------------------------------------------------------------------------


def read_mtl_textures(path: Path) -> dict[str, Path]:
    """Material name to its colour texture (`map_Kd`), resolved next to the MTL file."""
    textures: dict[str, Path] = {}
    material = None
    for line in path.read_text().splitlines():
        head, _, rest = line.strip().partition(" ")
        if head == "newmtl":
            material = rest.strip()
        elif head == "map_Kd" and material is not None:
            textures[material] = path.parent / rest.strip()
    return textures


def read_texture(path: Path) -> np.ndarray:
    """An 8-bit texture image as an (H, W, C) array. EXR is not readable without extra deps."""
    if path.suffix.lower() == ".exr":
        raise OutputFormatError(f"{path.name}: EXR textures cannot be read; texture as PNG")
    with Image.open(path) as image:
        array = np.asarray(image)
    return array[:, :, None] if array.ndim == 2 else array


Run = Callable[..., subprocess.CompletedProcess[str]]


def alicevision_env(
    install: MeshroomInstall, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The environment an `aliceVision_*` tool needs when run outside `meshroom_compute`."""
    root = install.engine_root / "aliceVision"
    env = dict(os.environ if environ is None else environ)
    inherited = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = f"{root / 'lib'}:{inherited}" if inherited else str(root / "lib")
    env["ALICEVISION_ROOT"] = str(root)
    return env


def convert_dense_cloud(
    abc: Path,
    output: Path,
    install: MeshroomInstall | None = None,
    *,
    run: Run = subprocess.run,
    timeout: float = 600.0,
) -> Path:
    """Convert Meshing's `densePointCloud.abc` to an ASCII PLY at `output`, once.

    `--describerTypes unknown` is what keeps the dense points: the default exports only the
    camera centres. A PLY newer than its source is reused.
    """
    if output.is_file() and output.stat().st_mtime_ns >= abc.stat().st_mtime_ns:
        return output
    install = install or MeshroomInstall.from_env()
    tool = install.engine_root / "aliceVision" / "bin" / CONVERT_TOOL
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output.parent, prefix=f".{output.stem}.", suffix=".ply")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        try:
            completed = run(
                [
                    str(tool),
                    "--input",
                    str(abc),
                    "--output",
                    str(tmp),
                    "--describerTypes",
                    "unknown",
                ],
                capture_output=True,
                text=True,
                env=alicevision_env(install),
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as err:
            raise ConversionError(f"{CONVERT_TOOL} on {abc} did not run: {err}") from None
        if completed.returncode != 0 or not tmp.is_file() or tmp.stat().st_size == 0:
            log = "\n".join((completed.stdout + completed.stderr).strip().splitlines()[-15:])
            raise ConversionError(
                f"{CONVERT_TOOL} on {abc} failed ({completed.returncode}):\n{log}"
            )
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return output


# --- locating a run's outputs ---------------------------------------------------------------


@dataclass(frozen=True)
class RunOutputs:
    """The output files of a run's succeeded nodes; `unavailable` says why others are missing."""

    sfm_stats: Path | None = None
    sfm_json: Path | None = None
    dense_cloud_abc: Path | None = None
    # A dense cloud already in PLY and the SfM frame (OpenMVS's).
    dense_cloud_ply: Path | None = None
    mesh: Path | None = None
    textured_mesh: Path | None = None
    # (node name, reason) for each planned node whose output cannot be used.
    unavailable: tuple[tuple[str, str], ...] = ()
    engine: DenseEngine = "meshroom"

    @property
    def mesh_frame(self) -> MeshFrame:
        """The frame the mesh OBJs are in: Meshroom's flipped one, or OpenMVS's SfM frame."""
        return "sfm" if self.engine == "openmvs" else "meshroom_obj"


_OUTPUT_FILES = {
    SFM_NODE: ("sfm_stats", "stats.json"),
    SFM_JSON_NODE: ("sfm_json", "sfm.json"),
    MESHING_NODE: ("dense_cloud_abc", "densePointCloud.abc"),
    MESH_NODE: ("mesh", "mesh.obj"),
    TEXTURING_NODE: ("textured_mesh", "texturedMesh.obj"),
    OPENMVS_CLOUD_NODE: ("dense_cloud_ply", "scene_dense.ply"),
    OPENMVS_MESH_NODE: ("mesh", "refined.obj"),
    OPENMVS_TEXTURED_NODE: ("textured_mesh", "textured.obj"),
}
_OPENMVS_NODES = frozenset({OPENMVS_CLOUD_NODE, OPENMVS_MESH_NODE, OPENMVS_TEXTURED_NODE})


def _node_state(name: str, folder: Path) -> str:
    return node_status(name, NODES[name].type, folder).state


def locate_outputs(
    folders: Mapping[str, Path], state: Callable[[str, Path], str] = _node_state
) -> RunOutputs:
    """The scored outputs among a run's resolved node folders (`{node name: folder}`)."""
    found: dict[str, Path] = {}
    unavailable = []
    for name, (field, filename) in _OUTPUT_FILES.items():
        if name not in folders:
            continue
        folder = folders[name]
        node_state = state(name, folder)
        if node_state != SUCCESS:
            unavailable.append((name, f"{name} is {node_state}"))
        elif not (folder / filename).is_file():
            unavailable.append((name, f"{name} succeeded but wrote no {filename}"))
        else:
            found[field] = folder / filename
    engine: DenseEngine = "openmvs" if _OPENMVS_NODES & set(folders) else "meshroom"
    return RunOutputs(**found, unavailable=tuple(unavailable), engine=engine)


def read_run_mesh(
    outputs: RunOutputs, *, textured: bool = False, texture_coords: bool = True
) -> Mesh | None:
    """The run's mesh (or textured mesh) in the SfM frame, whichever engine wrote it."""
    path = outputs.textured_mesh if textured else outputs.mesh
    if path is None:
        return None
    return read_obj(path, texture_coords=texture_coords, frame=outputs.mesh_frame)


def run_folders(run_dir: Path) -> dict[str, Path]:
    """The node folders the engine resolved for the run in `run_dir`, from its plan."""
    plan = read_model(run_dir / PLAN_FILE, RunPlan)
    if plan is None:
        raise FileNotFoundError(f"no readable run plan in {run_dir}")
    return {node.name: Path(node.folder) for node in plan.nodes}


__all__ = [
    "CAMERA_GREEN",
    "OBJ_TO_SFM",
    "ConversionError",
    "Mesh",
    "OutputFormatError",
    "PointCloud",
    "RunOutputs",
    "SfmData",
    "SfmIntrinsic",
    "SfmPose",
    "SfmStats",
    "SfmView",
    "alicevision_env",
    "convert_dense_cloud",
    "locate_outputs",
    "read_dense_cloud",
    "read_mtl_textures",
    "read_obj",
    "read_ply_points",
    "read_run_mesh",
    "read_point_cloud",
    "read_sfm_json",
    "read_sfm_stats",
    "read_texture",
    "run_folders",
    "sfm_from_json",
]
