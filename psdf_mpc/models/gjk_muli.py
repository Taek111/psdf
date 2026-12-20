"""Prepare a Muli scene once and call its native, batched distance/Jacobian query."""
from importlib import import_module

import numpy as np

DEFAULT_DTYPE = np.float32


def make_muli_scene(robot, obstacles, dtype=DEFAULT_DTYPE):
    """Build one reusable scene from a dense array or a list of CCW polygons."""
    if dtype not in (np.float32, np.float64):
        raise ValueError("Muli requires FP32 or FP64")
    bits = np.dtype(dtype).itemsize * 8
    try:
        native = import_module(f"._gjk_muli{bits}", package=__package__)
    except ImportError as exc:
        raise RuntimeError(
            f"Build the Muli FP{bits} extension with this Python interpreter "
            "(see benchmarks/gjk_muli/README.md)."
        ) from exc
    if native.scalar_bytes * 8 != bits:
        raise RuntimeError("The Muli build has the wrong scalar precision")
    if isinstance(obstacles, np.ndarray):
        polygons = np.ascontiguousarray(obstacles[..., :2], dtype=dtype)
    else:
        polygons = [np.ascontiguousarray(p, dtype=dtype) for p in obstacles]
    return native.Scene(np.ascontiguousarray(robot, dtype=dtype), polygons)


def make_muli_query(robot, obstacles, poses, dtype=DEFAULT_DTYPE):
    """Return a callable evaluating the supplied pose batch against a fixed scene."""
    scene = make_muli_scene(robot, obstacles, dtype)
    return lambda: scene.query(np.ascontiguousarray(poses, dtype=dtype))
