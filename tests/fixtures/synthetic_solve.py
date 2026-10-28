"""A synthetic solve on disk: an AliceVision SfM JSON and plain photos for a synthetic scene,
with its Object Frame derived (shared by the masking and reprojection tests)."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from synthetic_scene import SyntheticScene

from reconstruct_anything.evaluation.object_frame import (
    CameraRays,
    ObjectFrame,
    SfmIdentity,
    derive_object_frame,
    record_object_frame,
)
from reconstruct_anything.job import Job
from reconstruct_anything.render.cameras import Camera, load_cameras

SENSOR_MM = (36.0, 27.0)


def _s(value: float) -> str:
    return repr(float(value))


def write_sfm(path: Path, cameras: Sequence[Camera], points: np.ndarray, images: Path) -> None:
    """An AliceVision SfM JSON of pinhole cameras (one shared intrinsic) and their photos."""
    images.mkdir(parents=True, exist_ok=True)
    first = cameras[0]
    views, poses = [], []
    for k, cam in enumerate(cameras):
        image = images / f"img{k:02d}.png"
        # The red channel numbers the photo, so a fake segmenter knows which view it is shown.
        Image.new("RGB", (cam.width, cam.height), (k, 120, 130)).save(image)
        view_id = str(1000 + k)
        views.append(
            {
                "viewId": view_id,
                "poseId": view_id,
                "intrinsicId": "1",
                "path": str(image),
                "width": str(cam.width),
                "height": str(cam.height),
            }
        )
        c2w = np.array(cam.rotation).T
        poses.append(
            {
                "poseId": view_id,
                "pose": {
                    "transform": {
                        "rotation": [_s(v) for v in c2w.reshape(-1)],
                        "center": [_s(v) for v in cam.centre],
                    }
                },
            }
        )
    intrinsic = {
        "intrinsicId": "1",
        "type": "pinhole",
        "width": str(first.width),
        "height": str(first.height),
        "sensorWidth": _s(SENSOR_MM[0]),
        "sensorHeight": _s(SENSOR_MM[1]),
        "focalLength": _s(first.fx * max(SENSOR_MM) / max(first.width, first.height)),
        "principalPoint": [_s(first.cx - first.width / 2), _s(first.cy - first.height / 2)],
        "distortionType": "none",
    }
    structure = [{"X": [_s(v) for v in p]} for p in points]
    path.write_text(
        json.dumps(
            {"views": views, "intrinsics": [intrinsic], "poses": poses, "structure": structure}
        )
    )


def portrait(camera: Camera, offset: tuple[float, float] = (37.0, -21.0)) -> Camera:
    """The camera turned a quarter about its axis (480x640, as phones store portrait photos),
    with its principal point off the image centre."""
    r = np.array(camera.rotation)
    width, height = camera.height, camera.width
    return camera.model_copy(
        update={
            "width": width,
            "height": height,
            "rotation": tuple(tuple(float(v) for v in row) for row in (r[1], -r[0], r[2])),
            "cx": (width - 1) / 2 + offset[0],
            "cy": (height - 1) / 2 + offset[1],
        }
    )


class Solve:
    def __init__(self, scene: SyntheticScene, root: Path, orientation: str = "landscape") -> None:
        self.scene = scene
        self.cameras = scene.cameras
        if orientation == "portrait":
            self.cameras = tuple(portrait(c) for c in scene.cameras)
        self.sfm_json = root / "sfm" / "StructureFromMotion" / ("c" * 40) / "sfm.json"
        self.sfm_json.parent.mkdir(parents=True)
        write_sfm(self.sfm_json, self.cameras, scene.points, root / "photos")
        for written, loaded in zip(self.cameras, load_cameras(self.sfm_json), strict=True):
            assert (loaded.width, loaded.height) == (written.width, written.height)
            for a in ("fx", "cx", "cy"):
                assert getattr(loaded, a) == pytest.approx(getattr(written, a), abs=1e-6)
        self.identity = SfmIdentity.of_file(self.sfm_json)
        self.geometry = derive_object_frame(scene.points, CameraRays.from_cameras(scene.cameras))

    def record(self, job: Job) -> ObjectFrame:
        return record_object_frame(
            job,
            self.geometry,
            sfm=self.identity,
            derived_from="a synthetic solve",
            actor="agent",
            reason="test",
        )
