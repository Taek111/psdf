"""Join three courses with a reflected middle course and shared connecting walls."""

import numpy as np

from sim.oblique_islands import split_island

CONNECTED_MAZES = {"maze_50": "maze_15", "oblique_maze_50": "oblique_maze_15"}
MAZE_UNIT = 0.15


def _maze_interior():
    """Rectangular turns and connecting walls, in units of one passage width."""
    from models.geometry_utils import RectangleRegion

    # Each pair of stepped profiles bounds a single through route. The
    # low points at y=2.5 face teeth ending at y=3.5, leaving one unit.
    ceiling = (
        (1, 2, 3.5, 6), (2, 3, 4, 6), (3, 6, 5, 6),
        (6, 7, 3.5, 6), (7, 8, 4.5, 6), (8, 10, 5, 6),
    )
    floor = (
        (3, 5, 2.5, 3), (4, 5, 3, 4), (8, 11, 2.5, 3),
        (8, 9, 3, 3.5), (9, 12, 3, 4), (11, 12, 4, 5),
    )
    blocks = [
        (0, 11, 0, 2.5), (12, 13, 1, 2),  # Goal approach
        (1, 13, 6, 8),                     # Straight left connection
        # The right connection shifts left by 0.75 units and back.
        (0, 10.25, 11.5, 15.5), (11.25, 12, 12.5, 14.5), (12, 13, 12, 15),
    ]
    # Translate the outer courses and mirror the middle across y=7.
    for offset, sign in ((0, 1), (14, -1), (13, 1)):
        for left, right, low, high in ceiling + floor:
            bottom, top = sorted((offset + sign * low, offset + sign * high))
            blocks.append((left, right, bottom, top))
    return [RectangleRegion(*(round(v * MAZE_UNIT, 12) for v in block)) for block in blocks]


def connect_courses(base, start, goal, grid, obstacles, *, dummy_obstacles=0):
    """Keep the side walls and replace adjacent end walls with shared obstacles.

    Maze-15 runs from top to bottom, Oblique-Maze-15 from bottom to top. The
    reflected course is traversed backwards, so its two ends line up with
    the unreflected courses. Compact the straight links before adding the
    walls that span them.
    """
    from models.geometry_utils import PolytopeRegion, RectangleRegion

    if type(dummy_obstacles) is not int or dummy_obstacles < 0:
        raise ValueError("dummy_obstacles must be a nonnegative integer")

    bounds, cell = grid
    (left, bottom), (right, top) = bounds
    s = MAZE_UNIT
    pitch = top - bottom + 2 * s
    lower_seam = top + s
    upper_seam = lower_seam + pitch
    if base == "maze_15":
        # Compact the outer frame to fit the stepped interior.
        bands = ((upper_seam, 3 * s),)
    elif base == "oblique_maze_15":
        # Only the paired end walls are straight between the polygons.
        bands = ((lower_seam, s), (upper_seam, s))
    else:
        raise ValueError(f"No connecting gates defined for {base!r}")

    def transform_y(y, row):
        y = bottom + top + pitch - y if row == 1 else y + row * pitch
        # Halve the part of each band below y. Above it the course moves
        # down rigidly, including the side walls, endpoints and grid.
        removed = sum(
            0.5 * min(max(y - (center - half), 0), 2 * half)
            for center, half in bands
        )
        # Keep touching edges identical and avoid a spurious extra grid row
        # when the planner rounds the number of cells up.
        return round(y - removed, 12)

    if base == "maze_15":
        start = start.copy()
        start[1] = transform_y(start[1], 2)
    else:
        goal = goal.copy()
        goal[1] = transform_y(goal[1], 2)

    walls = []
    for row in range(3):
        for region in obstacles:
            if not isinstance(region, RectangleRegion):
                vertices = region.get_ccw_vertices().copy()
                # The two triangles attached to the lower separator are
                # replaced by a single pentagon. Keep the one at the goal.
                if (base == "oblique_maze_15" and row < 2 and len(vertices) == 3
                        and np.count_nonzero(np.isclose(vertices[:, 1], top)) == 2):
                    continue
                for island in split_island(vertices, row, s):
                    island[:, 1] = [transform_y(y, row) for y in island[:, 1]]
                    walls.append(PolytopeRegion.convex_hull(island))
                continue

            if (region.up == bottom and row != 0) or (region.down == top and row != 2):
                continue

            if base == "maze_15" and bottom <= region.down and region.up <= top:
                continue  # Only the outer frame is shared with the single course.
            lo, hi = sorted((transform_y(region.down, row), transform_y(region.up, row)))
            # Rejoin adjacent pieces of the single course's horizontal end walls.
            if (walls and isinstance(walls[-1], RectangleRegion)
                    and (walls[-1].right, walls[-1].down, walls[-1].up) == (region.left, lo, hi)):
                walls[-1].right = region.right
            else:
                walls.append(RectangleRegion(region.left, region.right, lo, hi))

    if base == "maze_15":
        walls.extend(_maze_interior())
    else:
        # The upper opening starts flush with the left wall. The lower
        # wall ends at the pentagon's flat edge, with its tip at x=8.
        lower_lo, lower_hi = transform_y(top, 0), transform_y(top, 1)
        walls.append(RectangleRegion(1.75 * s, right, transform_y(bottom, 1), transform_y(bottom, 2)))
        walls.append(RectangleRegion(left, 6 * s, lower_lo, lower_hi))
        mid = (lower_lo + lower_hi) / 2
        pentagon = s * np.array([[6, -1.375], [7.75, -0.5], [8, 0], [7.75, 0.5], [6, 1.375]])
        pentagon[:, 1] += mid
        walls.append(PolytopeRegion.convex_hull(pentagon))

    # Extra distance queries only. Keep these squares beyond the right outer
    # wall and append them last so the original obstacle order is unchanged.
    for i in range(dummy_obstacles):
        row, col = divmod(i, 5)
        x, y = right + (2 + col) * s, bottom + (1 + row) * s
        walls.append(RectangleRegion(x, x + s / 2, y, y + s / 2))

    new_grid = (((left, bottom), (right, transform_y(top, 2))), cell)
    return start, goal, new_grid, walls
