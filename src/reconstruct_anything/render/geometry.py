"""Meshes and point clouds in the SfM world frame, ready to render.

The types and readers are `..alicevision`'s, so rendering and metrics read every file the same
way: Meshroom's OBJs are flipped from `(x, -y, -z)` into the SfM frame on load, and converted
clouds lose the camera centres `aliceVision_convertSfMFormat` adds.
"""

from pathlib import Path

import numpy as np

from ..alicevision import Mesh, MeshFrame, PointCloud, SfmData, read_obj, read_point_cloud


def load_mesh(path: Path, *, frame: MeshFrame = "meshroom_obj") -> Mesh:
    """Geometry only (no UVs, materials or textures); `frame` is the frame the file is in."""
    return read_obj(path, texture_coords=False, frame=frame)


def load_point_cloud(path: Path, camera_centres: np.ndarray | None = None) -> PointCloud:
    """A PLY cloud in the SfM frame, without the converter's camera centres.

    Pass the SfM's camera centres (`SfmData.camera_centres()`) for a converted dense cloud.
    """
    return read_point_cloud(path, camera_centres)


def sparse_cloud(sfm: SfmData) -> PointCloud:
    """The SfM landmarks with their colours."""
    return PointCloud(sfm.landmarks, sfm.landmark_colors)
