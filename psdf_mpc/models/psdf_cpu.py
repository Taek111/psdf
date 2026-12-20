"""Prepare fixed convex polygon geometry for single-threaded CPU queries."""
import numpy as np


def make_cpu_scene(robot, obstacles, dtype=np.float32):
    """Return a scene whose query(poses) computes distance (B,) and gradient (B,3).

    Vertices are in counterclockwise order, without a repeated closing point.
    Obstacles may be a dense array or a list of different-sized polygons.
    An optional third coordinate is ignored. Pass a C-contiguous (B,3)
    NumPy array in the chosen precision to query, with yaw in radians.
    """
    try:
        from . import _psdf_cpu
    except ImportError as exc:
        raise ImportError(
            "Build the native CPU PSDF with this interpreter (see benchmarks/psdf_cpu/README.md)."
        ) from exc

    dtype = np.dtype(dtype)
    if dtype not in (np.float32, np.float64):
        raise ValueError("Choose np.float32 or np.float64")

    def xy(vertices, ndim):
        vertices = np.asarray(vertices)
        if vertices.ndim != ndim or vertices.shape[-1] not in (2, 3):
            raise ValueError("Expected obstacle vertices with two or three coordinates")
        return np.ascontiguousarray(vertices[..., :2], dtype=dtype)

    if isinstance(obstacles, (list, tuple)):
        polygons = [xy(p, 2) for p in obstacles]
    else:
        polygons = xy(obstacles, 3)
    scene = _psdf_cpu.Scene32 if dtype == np.float32 else _psdf_cpu.Scene64
    return scene(np.ascontiguousarray(robot, dtype=dtype), polygons)


def scene_from_edges(robot, starts, ends, mask):
    """Convert valid edge chains to vertices without closing gaps in an open chain."""
    if mask.all() and mask.size:
        if not np.array_equal(ends, np.roll(starts, -1, axis=1)):
            raise ValueError("Native CPU PSDF requires closed, ordered edges")
        polygons = starts
    else:
        counts = mask.sum(axis=1)
        counts = counts[counts > 0]
        if not len(counts):
            return None
        vertices = starts[mask]
        # Match each edge's endpoint to the next start within its own polygon.
        offsets = counts.cumsum()
        following = np.arange(1, len(vertices) + 1)
        following[offsets - 1] -= counts
        if not np.array_equal(ends[mask], vertices[following]):
            raise ValueError("Native CPU PSDF requires closed, ordered edges")
        polygons = np.split(vertices, offsets[:-1])
    return make_cpu_scene(robot, polygons, robot.dtype)
