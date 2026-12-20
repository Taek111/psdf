"""MPC with batched CPU GJK/EPA signed-distance queries from Muli."""

from __future__ import annotations

from itertools import islice

import casadi as ca
import numpy as np

from control.psdf_optimizer import PSDFOptimizer
from models.gjk_muli import DEFAULT_DTYPE, make_muli_scene


class _GJKPoseDistance:
    """Provide the same first-order CasADi model as the PSDF query."""

    requires_external_shared_lib = False
    backend = "muli_fp32"
    _EMPTY_DISTANCE = 1000.0  # Match the PSDF wrapper's empty-obstacle value.

    def __init__(self, robot_vertices: np.ndarray, max_edges: int, max_obstacles: int):
        self._robot_vertices = np.array(robot_vertices, dtype=DEFAULT_DTYPE, copy=True)
        self._max_edges = max_edges
        self._max_obstacles = max_obstacles
        self._scene = None
        self.active_clusters = 0
        # [linearization pose (3), distance (1), pose gradient (3)]
        self._params = ca.MX.sym("gjk_pose_distance", 7)

    @property
    def has_obstacles(self) -> bool:
        return self._scene is not None

    def update_obstacles(self, obstacles_geo) -> None:
        polygons = []
        for obstacle in islice(obstacles_geo, self._max_obstacles):
            polygon = np.asarray(obstacle.get_ccw_vertices(), dtype=DEFAULT_DTYPE)
            if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
                raise ValueError("GJK/EPA requires obstacle polygons with at least three vertices")
            if len(polygon) > self._max_edges:
                raise ValueError(f"Obstacle exceeds the edge limit ({self._max_edges})")
            polygons.append(polygon)
        # Muli owns copies of the polygons and preserves their order for ties.
        self._scene = make_muli_scene(self._robot_vertices, polygons) if polygons else None
        self.active_clusters = len(polygons)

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
        if self._scene is None:
            params[:, 3] = self._EMPTY_DISTANCE
            params[:, 4:] = 0.0
        else:
            # Keep CasADi's nominal poses in FP64 and cast only the Muli batch.
            params[:, 3], params[:, 4:] = self._scene.query(np.ascontiguousarray(rows, dtype=DEFAULT_DTYPE))
        return params[0] if poses.ndim == 1 else params

    def query(self, pose: np.ndarray) -> tuple[float, np.ndarray]:
        params = self.get_params(pose)
        return float(params[3]), params[4:]


class GJKOptimizer(PSDFOptimizer):
    """Use GJK/EPA for the collision model of the shared PSDF-MPC OCP."""

    _codegen_name = "gjk"
    _stop_on_solver_failure = False

    @property
    def _has_obstacles(self):
        return self.ped_model.has_obstacles

    def create_model(self, param):
        model = super().create_model(param)
        model.name = "differential_drive_gjk"
        return model

    def initialize_distance_query(self, system, obstacles, E_max=100, K_max=20, device="cpu"):
        geometry = system._geometry._geometries[0]
        vertices = np.asarray(geometry._region.get_ccw_vertices(), dtype=DEFAULT_DTYPE)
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
