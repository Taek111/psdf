"""CPU signed-distance queries for pairs of planar convex polygons."""

from __future__ import annotations

from math import hypot
from typing import Callable, Iterable, NamedTuple

import numpy as np


_DISTANCE_TOLERANCE = 1e-12


class _SupportPoint(NamedTuple):
    x: float
    y: float
    robot_index: int


_Support = Callable[[float, float], _SupportPoint]


def _side(a: _SupportPoint, b: _SupportPoint, x: float, y: float) -> float:
    return (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x)


def _closest_on_edge(
    a: _SupportPoint, b: _SupportPoint
) -> tuple[float, float, float]:
    """Project the origin onto the segment and return the weight of b."""
    dx, dy = b.x - a.x, b.y - a.y
    length_squared = dx * dx + dy * dy
    if length_squared == 0.0:
        return a.x, a.y, 0.0
    weight = -(a.x * dx + a.y * dy) / length_squared
    if weight <= 0.0:
        return a.x, a.y, 0.0
    if weight >= 1.0:
        return b.x, b.y, 1.0
    return a.x + weight * dx, a.y + weight * dy, weight


def _closest_boundary(
    polygon: tuple[_SupportPoint, ...] | list[_SupportPoint],
) -> tuple[tuple[_SupportPoint, ...], float, float, float]:
    nearest = float("inf")
    edge_count = 1 if len(polygon) == 2 else len(polygon)
    for index in range(edge_count):
        a, b = polygon[index - 1], polygon[index]
        x, y, weight = _closest_on_edge(a, b)
        squared_distance = x * x + y * y
        if squared_distance < nearest:
            nearest = squared_distance
            feature = (a, b)
            closest_x, closest_y, closest_weight = x, y, weight

    if closest_weight == 0.0:
        return (feature[0],), closest_x, closest_y, 0.0
    if closest_weight == 1.0:
        return (feature[1],), closest_x, closest_y, 0.0
    return feature, closest_x, closest_y, closest_weight


def _witness(
    robot: np.ndarray, feature: tuple[_SupportPoint, ...], weight: float
) -> np.ndarray:
    a = robot[feature[0].robot_index]
    if len(feature) == 1:
        return a.copy()
    return a + weight * (robot[feature[1].robot_index] - a)


def _convex_hull(points: Iterable[_SupportPoint]) -> list[_SupportPoint]:
    ordered = sorted({(point.x, point.y): point for point in points}.values())

    def build_half(vertices: Iterable[_SupportPoint]) -> list[_SupportPoint]:
        half = []
        for point in vertices:
            while len(half) >= 2 and _side(
                half[-2], half[-1], point.x, point.y
            ) <= 0.0:
                half.pop()
            half.append(point)
        return half

    if len(ordered) < 2:
        return ordered
    return build_half(ordered)[:-1] + build_half(reversed(ordered))[:-1]


def _epa_seed(
    simplex: tuple[_SupportPoint, ...], support: _Support
) -> list[_SupportPoint]:
    if len(simplex) == 3:
        return list(simplex)

    # The origin can land on a simplex edge during penetration. Probe both
    # sides so even a symmetric overlap produces a full-dimensional seed.
    if len(simplex) == 1:
        simplex += (support(1.0, 0.0), support(-1.0, 0.0))
    a, b = simplex[-2:]
    nx, ny = b.y - a.y, a.x - b.x
    return _convex_hull((*simplex, support(nx, ny), support(-nx, -ny)))


def _nearest_supporting_edge(
    hull: list[_SupportPoint],
) -> tuple[int, float, float, float]:
    best_depth = float("inf")
    best_offset = float("inf")
    for right, b in enumerate(hull):
        a = hull[right - 1]
        dx, dy = b.x - a.x, b.y - a.y
        length = hypot(dx, dy)
        nx, ny = dy / length, -dx / length
        depth = a.x * nx + a.y * ny
        # Tied supporting lines can be split into subedges by roundoff.
        # Prefer the one containing the perpendicular foot.
        along = a.x * ny - a.y * nx
        offset = max(0.0, -along, along - length)
        if depth < best_depth - _DISTANCE_TOLERANCE or (
            abs(depth - best_depth) <= _DISTANCE_TOLERANCE
            and (offset, depth) < (best_offset, best_depth)
        ):
            best_right, best_nx, best_ny, best_depth = right, nx, ny, depth
            best_offset = offset
    return best_right, best_nx, best_ny, best_depth


def _penetration_result(
    robot: np.ndarray,
    hull: list[_SupportPoint],
    right: int,
    nx: float,
    ny: float,
    depth: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    a, b = hull[right - 1], hull[right]
    _, _, weight = _closest_on_edge(a, b)
    distance = -depth if depth > _DISTANCE_TOLERANCE else 0.0
    return distance, np.array([-nx, -ny]), _witness(robot, (a, b), weight)


def _epa(
    robot: np.ndarray,
    hull: list[_SupportPoint],
    support: _Support,
    support_pair_count: int,
) -> tuple[float, np.ndarray, np.ndarray] | None:
    if len(hull) < 3:
        return None
    for _ in range(support_pair_count):
        right, nx, ny, depth = _nearest_supporting_edge(hull)
        point = support(nx, ny)
        if point.x * nx + point.y * ny - depth <= _DISTANCE_TOLERANCE:
            return _penetration_result(robot, hull, right, nx, ny, depth)

        left = (right - 1) % len(hull)
        previous = (left - 1) % len(hull)
        following = (right + 1) % len(hull)
        # The support point may see several adjacent edges. Replace the whole
        # visible chain to preserve a convex, counter-clockwise hull.
        while previous != right and _side(
            hull[previous], hull[left], point.x, point.y
        ) <= 0.0:
            left = previous
            previous = (left - 1) % len(hull)
        while following != left and _side(
            hull[right], hull[following], point.x, point.y
        ) <= 0.0:
            right = following
            following = (right + 1) % len(hull)
        if right <= left:
            hull = [point, *hull[right:left + 1]]
        else:
            hull = [point, *hull[right:], *hull[:left + 1]]
    return None


def signed_distance(
    robot_vertices: np.ndarray, obstacle_vertices: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return signed clearance, its world translation gradient and a robot witness.

    The inputs are vertices of full-dimensional convex polygons in world
    coordinates. The witness lies on the robot at its input pose. Distance is
    positive in separation and negative in penetration. At a feature tie the
    query selects one normal and one witness.
    """
    robot = robot_vertices
    obstacle = obstacle_vertices
    direction = np.empty(2)

    def support(dx: float, dy: float) -> _SupportPoint:
        direction[:] = dx, dy
        i = int(np.argmax(robot @ direction))
        j = int(np.argmin(obstacle @ direction))
        return _SupportPoint(
            float(robot[i, 0] - obstacle[j, 0]),
            float(robot[i, 1] - obstacle[j, 1]),
            i,
        )

    dx, dy = obstacle[0] - robot[0]
    simplex = (support(dx, dy),)
    support_pair_count = len(robot) * len(obstacle)
    for _ in range(max(32, len(robot) + len(obstacle))):
        if len(simplex) == 3:
            a, b, c = simplex
            area = _side(a, b, c.x, c.y)
            if area < 0.0:
                simplex = (a, c, b)
            if area != 0.0 and all(
                _side(simplex[i - 1], point, 0.0, 0.0) >= 0.0
                for i, point in enumerate(simplex)
            ):
                break

        if len(simplex) == 1:
            x, y, weight = simplex[0].x, simplex[0].y, 0.0
        else:
            simplex, x, y, weight = _closest_boundary(simplex)
        distance = hypot(x, y)
        if distance <= _DISTANCE_TOLERANCE:
            break

        nx, ny = x / distance, y / distance
        point = support(-nx, -ny)
        improvement = distance - (point.x * nx + point.y * ny)
        if point in simplex or improvement <= _DISTANCE_TOLERANCE:
            return distance, np.array([nx, ny]), _witness(robot, simplex, weight)
        simplex += (point,)
    else:
        simplex = ()

    if simplex:
        result = _epa(robot, _epa_seed(simplex, support), support, support_pair_count)
        if result is not None:
            return result

    # Exhaustive convex hull of the same support geometry is a fallback if
    # floating-point degeneracy prevents GJK or EPA from converging.
    hull = _convex_hull(
        _SupportPoint(float(a[0] - b[0]), float(a[1] - b[1]), i)
        for i, a in enumerate(robot) for b in obstacle
    )
    if len(hull) < 3:
        raise ValueError("GJK/EPA requires full-dimensional convex polygons")
    edge = _nearest_supporting_edge(hull)
    if edge[-1] >= -_DISTANCE_TOLERANCE:
        return _penetration_result(robot, hull, *edge)
    feature, x, y, weight = _closest_boundary(hull)
    distance = hypot(x, y)
    normal = np.array([x / distance, y / distance])
    return distance, normal, _witness(robot, feature, weight)
