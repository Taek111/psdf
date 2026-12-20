"""Pairwise compatibility interface for the native Muli GJK/EPA evaluator."""

from __future__ import annotations

import numpy as np

from .gjk_muli import DEFAULT_DTYPE, make_muli_scene


def _ccw_vertices(vertices: np.ndarray, dtype) -> np.ndarray:
    """The original pair API accepted convex vertices in any order."""
    points = np.asarray(vertices, dtype=dtype)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite polygon vertices with shape (V, 2), V >= 3")
    edges = np.roll(points, -1, axis=0) - points
    following = np.roll(edges, -1, axis=0)
    if np.all(edges[:, 0] * following[:, 1] > edges[:, 1] * following[:, 0]):
        return points

    # Only the compatibility API needs to normalize unordered or repeated points.
    from scipy.spatial import ConvexHull, QhullError

    try:
        return points[ConvexHull(points).vertices]
    except QhullError as exc:
        raise ValueError("GJK/EPA requires full-dimensional convex polygons") from exc


def signed_distance(
    robot_vertices: np.ndarray, obstacle_vertices: np.ndarray, *, dtype=DEFAULT_DTYPE
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return signed clearance, world translation gradient and a robot witness."""
    robot = _ccw_vertices(robot_vertices, dtype)
    obstacle = _ccw_vertices(obstacle_vertices, dtype)
    scene = make_muli_scene(robot, [obstacle], dtype)
    # Both polygons are already in world coordinates.
    distance, gradient, witness = scene.query(np.zeros((1, 3), dtype=dtype), return_witness=True)
    return float(distance[0]), gradient[0, :2], witness[0]
