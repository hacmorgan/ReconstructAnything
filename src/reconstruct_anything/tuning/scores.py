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
    removes a face at factor `f > 0` when its ratio is `f` or more.
    """
    longest = _longest_edges(vertices, faces)
    return longest / longest.mean()


def cloud_distance(vertices: np.ndarray, faces: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Distance from each face's centroid to the nearest cloud point, in SfM units."""
    centroids = vertices[faces].mean(axis=1)
    distance, _ = cKDTree(cloud).query(centroids, workers=-1)
    return distance
