from math import sqrt

import numpy as np
import pytest

from reconstruct_anything.tuning.scores import cloud_distance, edge_ratio


def _triangles() -> tuple[np.ndarray, np.ndarray]:
    # three unit right triangles (longest edge sqrt 2) and one stretched 10x
    vertices, faces = [], []
    for k, scale in enumerate((1.0, 1.0, 1.0, 10.0)):
        base = len(vertices)
        origin = np.array([20.0 * k, 0.0, 0.0])
        vertices += [origin, origin + [scale, 0, 0], origin + [0, scale, 0]]
        faces.append([base, base + 1, base + 2])
    return np.array(vertices), np.array(faces)


def test_edge_ratio_flags_the_long_triangle() -> None:
    vertices, faces = _triangles()
    mean_longest = (3 * sqrt(2) + 10 * sqrt(2)) / 4

    r = edge_ratio(vertices, faces)

    assert r.argmax() == 3
    assert r[3] == pytest.approx(10 * sqrt(2) / mean_longest)


@pytest.mark.parametrize(("factor", "removed"), [(4.0, 0), (3.0, 1), (0.3, 4)])
def test_large_triangle_rule_matches_meshfiltering_count(factor: float, removed: int) -> None:
    vertices, faces = _triangles()

    r = edge_ratio(vertices, faces)

    assert (r >= factor).sum() == removed


def test_cloud_distance_is_zero_on_the_cloud_and_grows_off_it() -> None:
    grid = np.arange(-5, 6, 0.25)
    cloud = np.array([[x, y, 0.0] for x in grid for y in grid])
    vertices = np.array(
        [[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0, 0.5], [0, 0.5, 0.5]], float
    )
    # degenerate faces put each centroid on a vertex: one on the plane, one 0.5 above it
    faces = np.array([[0, 0, 0], [3, 3, 3]])

    d = cloud_distance(vertices, faces, cloud)

    assert d[0] == pytest.approx(0.0)
    assert d[1] == pytest.approx(0.5)


def test_scores_refuse_what_they_cannot_measure() -> None:
    vertices, faces = _triangles()
    no_faces = np.zeros((0, 3), dtype=np.int64)
    with pytest.raises(ValueError, match="no faces"):
        edge_ratio(vertices, no_faces)
    with pytest.raises(ValueError, match="no faces"):
        cloud_distance(vertices, no_faces, vertices)
    with pytest.raises(ValueError, match="no points"):
        cloud_distance(vertices, faces, np.zeros((0, 3)))
    point = np.zeros((3, 3))
    with pytest.raises(ValueError, match="zero"):
        edge_ratio(point, np.array([[0, 1, 2]]))
