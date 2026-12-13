"""MPC with exhaustive CPU GJK/EPA signed-distance queries."""

from __future__ import annotations

from itertools import islice
from math import cos, sin

import casadi as ca
import numpy as np

from control.psdf_optimizer import PSDFOptimizer
from models.gjk_epa import signed_distance


class _GJKPoseDistance:
    """Provide the same first-order CasADi model as the PSDF query."""

    requires_external_shared_lib = False
    _EMPTY_DISTANCE = 1000.0  # Match the PSDF wrapper's empty-obstacle value.

    def __init__(self, robot_vertices: np.ndarray, max_edges: int, max_obstacles: int):
        self._robot_vertices = robot_vertices.copy()
        self._max_edges = max_edges
        self._max_obstacles = max_obstacles
        self._polygons: tuple[np.ndarray, ...] = ()
        # [linearization pose (3), distance (1), pose gradient (3)]
        self._params = ca.MX.sym("gjk_pose_distance", 7)

    def update_obstacles(self, obstacles_geo) -> None:
        polygons = tuple(
            np.array(obstacle.get_ccw_vertices(), dtype=float, copy=True)
            for obstacle in islice(obstacles_geo, self._max_obstacles)
        )
        for polygon in polygons:
            if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
                raise ValueError("GJK/EPA requires obstacle polygons with at least three vertices")
            if len(polygon) > self._max_edges:
                raise ValueError(f"Obstacle exceeds the edge limit ({self._max_edges})")
            if not np.isfinite(polygon).all():
                raise ValueError("Obstacle vertices must be finite")

        self._polygons = polygons

    def __call__(self, pose):
        return self._params[3] + ca.dot(self._params[4:], pose - self._params[:3])

    def get_sym_params(self):
        return self._params

    def get_params(self, poses: np.ndarray) -> np.ndarray:
        poses = np.asarray(poses, dtype=float)
        rows = np.atleast_2d(poses)
        if rows.ndim != 2 or rows.shape[1] != 3 or not np.isfinite(rows).all():
            raise ValueError("Expected finite poses with shape (3,) or (B, 3)")
        params = np.empty((len(rows), 7))
        params[:, :3] = rows
        for i, pose in enumerate(rows):
            params[i, 3], params[i, 4:] = self.query(pose)
        return params[0] if poses.ndim == 1 else params

    def query(self, pose: np.ndarray) -> tuple[float, np.ndarray]:
        if not self._polygons:
            return self._EMPTY_DISTANCE, np.zeros(3)

        origin = pose[:2]
        c, s = cos(pose[2]), sin(pose[2])
        world_vertices = self._robot_vertices @ np.array([[c, s], [-s, c]]) + origin

        polygons = iter(self._polygons)
        best_distance, best_normal, best_witness = signed_distance(world_vertices, next(polygons))
        for polygon in polygons:
            distance, normal, witness = signed_distance(world_vertices, polygon)
            if distance < best_distance:
                best_distance, best_normal, best_witness = distance, normal, witness

        offset = best_witness - origin
        # Project the witness velocity under unit yaw rate onto the normal.
        yaw_gradient = best_normal[1] * offset[0] - best_normal[0] * offset[1]
        return best_distance, np.array([best_normal[0], best_normal[1], yaw_gradient])


class GJKOptimizer(PSDFOptimizer):
    """Use GJK/EPA for the collision model of the shared PSDF-MPC OCP."""

    _codegen_name = "gjk"
    _stop_on_solver_failure = False

    @property
    def _has_obstacles(self):
        return bool(self.ped_model._polygons)

    def create_model(self, param):
        model = super().create_model(param)
        model.name = "differential_drive_gjk"
        return model

    def initialize_distance_query(self, system, obstacles, E_max=100, K_max=20, device="cpu"):
        geometry = system._geometry._geometries[0]
        vertices = np.asarray(geometry._region.get_ccw_vertices(), dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or len(vertices) < 3:
            raise ValueError("GJK/EPA requires a robot footprint with at least three vertices")
        if not np.isfinite(vertices).all():
            raise ValueError("Robot footprint vertices must be finite")
        self.ped_model = _GJKPoseDistance(vertices, E_max, K_max)

    def update_obstacles(self, obstacles_geo):
        # The simulation also calls this before the first setup.
        ped_model = getattr(self, "ped_model", None)
        if ped_model is not None:
            ped_model.update_obstacles(obstacles_geo)

    def get_current_distance(self, pose: np.ndarray) -> float:
        """Evaluate the signed distance at the actual pose for diagnostics."""
        return self.ped_model.query(np.asarray(pose, dtype=float))[0]
