"""Obstacle groups for Oblique-Maze-50 before reflection."""

import numpy as np


# Identify each original island by (left, right, bottom, top) in map units.
_LOWER_PENTAGON = (2.75, 6.625, 1, 3.75)
_RIGHT_HEXAGON = (5.875, 8.875, 3.125, 6.375)
_CENTRAL_PENTAGON = (2.375, 4.75, 4, 5.875)

_GROUPS = {
    _LOWER_PENTAGON: (
        [(2.90, 1.20), (3.80, 1.18), (4.60, 3.375), (4.20, 3.25)],
        [(4.15, 1.10), (6.50, 1), (6.42, 1.77), (4.40, 2.07)],
        [(4.625, 2.40), (6.025, 2.1), (6.625, 2.5), (5.125, 3.75)],
    ),
    _RIGHT_HEXAGON: (
        [(5.875, 5.875), (6.125, 4.875), (7.65, 5.75), (6.875, 6.375)],
        [(6.25, 4.375), (6.625, 4.0), (7.2, 4.12), (8.325, 4.575), (8, 5.5), (6.20, 4.65)],
        [(6.85, 3.775), (7.125, 3.50), (8.875, 3.125), (8.45, 4.255)],
    ),
    _CENTRAL_PENTAGON: (
        [(2.375, 4.875), (3.375, 4), (3.75, 4.3), (3.30, 5.875), (2.875, 5.875)],
        [(4.125, 4), (4.75, 4), (4.5, 5.875), (3.65, 5.675)],
    ),
}


def split_island(vertices, row, unit):
    """Return CCW polygons in base metres, keeping the middle course's central island solid."""
    local = vertices / unit
    left, bottom = local.min(axis=0)
    right, top = local.max(axis=0)
    bounds = tuple(np.round([left, right, bottom, top], 7))
    if bounds not in _GROUPS or (row == 1 and bounds == _CENTRAL_PENTAGON):
        return (vertices,)
    return tuple(np.asarray(polygon) * unit for polygon in _GROUPS[bounds])
