"""Per-face and per-point scores the tuning viewer shades by."""

import numpy as np
from scipy.spatial import cKDTree


def _longest_edges(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    corners = vertices[faces]
    edges = np.stack(
        [
            np.linalg.norm(corners[:, 0] - corners[:, 1], axis=1),
            np.linalg.norm(corners[:, 1] - corners[:, 2], axis=1),
            np.linalg.norm(corners[:, 2] - corners[:, 0], axis=1),
        ]
    )
    return edges.max(axis=0)


def edge_ratio(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Each face's longest edge over the mean of every face's longest edge.

    The mean is AliceVision MeshFiltering's average edge length. The `large-triangles` knob
    removes a face at factor `f > 0` when its ratio is `f` or more. ValueError for a mesh with
    no faces or only zero-length edges.
    """
    if len(faces) == 0:
        raise ValueError("the mesh has no faces to score")
    longest = _longest_edges(vertices, faces)
    mean = longest.mean()
    if not mean > 0:
        raise ValueError("the mesh's edges all have zero length, so no edge ratio can be had")
    return longest / mean


def cloud_distance(vertices: np.ndarray, faces: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Distance from each face's centroid to the nearest cloud point, in SfM units.
    ValueError for a mesh with no faces or a cloud with no points."""
    if len(faces) == 0:
        raise ValueError("the mesh has no faces to score")
    if len(cloud) == 0:
        raise ValueError("the cloud has no points to measure distance to")
    centroids = vertices[faces].mean(axis=1)
    distance, _ = cKDTree(cloud).query(centroids, workers=-1)
    return distance
