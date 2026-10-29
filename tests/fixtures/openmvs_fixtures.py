"""An SfM JSON with observations and its undistorted EXRs, as Meshroom leaves them for OpenMVS
(Task 32): shared by the export and runner tests."""

import json
from pathlib import Path

import numpy as np
import OpenEXR
from synthetic_solve import Solve

from reconstruct_anything.render.cameras import project


def write_exr(path: Path, channels: dict[str, np.ndarray]) -> None:
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {k: v.astype(np.float32) for k, v in channels.items()}) as f:
        f.write(str(path))


def with_observations(solve: Solve, cameras) -> None:
    """Give each landmark the views it projects into, as AliceVision's structure would."""
    data = json.loads(solve.sfm_json.read_text())
    for point, landmark in zip(solve.scene.points, data["structure"], strict=True):
        observations = []
        for camera in cameras:
            (u, v), z = (a[0] for a in project(camera, point[None]))
            if z > 0 and 0 <= u < camera.width and 0 <= v < camera.height:
                observations.append(
                    {"observationId": camera.name, "featureId": "0", "x": [str(u), str(v)]}
                )
        landmark["observations"] = observations
        landmark["color"] = ["10", "20", "30"]
    solve.sfm_json.write_text(json.dumps(data))


def undistorted_images(folder: Path, cameras) -> None:
    folder.mkdir(parents=True)
    for camera in cameras:
        h, w = camera.height, camera.width
        write_exr(
            folder / f"{camera.name}.exr",
            {"R": np.full((h, w), 0.5), "G": np.full((h, w), 0.2), "B": np.zeros((h, w))},
        )
