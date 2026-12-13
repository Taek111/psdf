import math
import sys, os
import time
sys.path.append(os.path.dirname((os.path.abspath(os.path.dirname(__file__)))))
import casadi as ca
import numpy as np

from models.geometry_utils import RectangleRegion
from sim.logger import (
    ControllerLogger,
    GlobalPlannerLogger,
    LocalPlannerLogger,
    SystemLogger,
)


class System:
    def __init__(self, time=0.0, state=None, geometry=None, dynamics=None):
        self._time = time
        self._state = state
        self._geometry = geometry
        self._dynamics = dynamics


class Robot:
    def __init__(self, system, *, record_control_steps=False):
        self._system = system
        self._system_logger = SystemLogger()
        self.control_steps = [] if record_control_steps else None

    def _get_navigation_state(self):
        if hasattr(self._system, "get_true_state"):
            return self._system.get_true_state()
        return self._system.get_state()

    def set_global_planner(self, global_planner):
        self._global_planner = global_planner
        self._global_planner_logger = GlobalPlannerLogger()

    def set_local_planner(self, local_planner):
        self._local_planner = local_planner
        self._local_planner_logger = LocalPlannerLogger()

    def set_controller(self, controller):
        self._controller = controller
        self._controller_logger = ControllerLogger()

    def run_global_planner(self, sys, obstacles, goal_pos):
        # TODO: global path shall be generated with `system` and `obstacles`.
        # print(f'Generating global path to {goal_pos} with obstacles {obstacles}')
        self._global_path = self._global_planner.generate_path(sys, obstacles, goal_pos)
        self._global_planner.logging(self._global_planner_logger)

    def run_local_planner(self):
        # TODO: local path shall be generated with `obstacles`.
        self._local_trajectory = self._local_planner.generate_trajectory(self._system, self._global_path)
        if getattr(getattr(self, "_controller", None), "use_debug", True):
            self._local_planner.logging(self._local_planner_logger)

    def run_controller(self, obstacles):
        use_debug = self._controller.use_debug
        record_step = self.control_steps is not None
        start = time.perf_counter() if use_debug or record_step else None
        error = None
        try:
            self._control_action = self._controller.generate_control_input(
                self._system, self._global_path, self._local_trajectory, obstacles
            )
        except BaseException as exc:
            error = exc
            raise
        finally:
            if start is not None:
                elapsed = time.perf_counter() - start
                if use_debug:
                    self._controller_logger._computation_times.append(elapsed)
                if record_step:
                    if error is None:
                        status = self._controller.get_last_solver_status_info()
                    else:
                        status = {
                            "raw_status": f"{type(error).__name__}: {error}",
                            "status_code": None,
                            "success": False,
                        }
                    self.control_steps.append({
                        "simulation_time_s": float(self._system._time),
                        "elapsed_s": elapsed,
                        "input_returned": error is None,
                        **status,
                    })
        self._controller.logging(self._controller_logger)

    def run_system(self):
        self._system.update(self._control_action)
        self._system.logging(self._system_logger)

    def _get_goal_position(self):
        if self._global_path is None or len(self._global_path) == 0:
            return None

        goal_position = self._global_path[-1]
        planner = getattr(self, "_global_planner", None)
        if hasattr(planner, "get_path_poses"):
            poses = planner.get_path_poses()
            if poses is not None and len(poses) > 0:
                goal_position = poses[-1]
        return np.asarray(goal_position)

    def is_goal_reached(self, position_tolerance=0.02, angle_tolerance=None):
        """
        Check the L1 position error in meters and, when specified,
        the wrapped heading error in radians.
        """
        goal_pos = self._get_goal_position()
        if goal_pos is None:
            return False

        current_pos = self._get_navigation_state()  # [x, y, theta]

        current_xy = current_pos[:2]
        goal_xy = goal_pos[:2]

        distance = np.linalg.norm(current_xy - goal_xy, ord=1)

        if angle_tolerance is not None and len(goal_pos) >= 3 and len(current_pos) >= 3:
            angle_err = abs(((current_pos[2] - goal_pos[2] + math.pi) % (2 * math.pi)) - math.pi)
            return (distance <= position_tolerance) and (angle_err <= angle_tolerance)
        else:
            return distance <= position_tolerance


class SingleAgentSimulation:
    def __init__(
        self,
        robot,
        obstacles,
        goal_position,
        goal_position_tolerance=0.02,
        goal_angle_tolerance=None,
        failure_checker=None,
    ):
        self._robot = robot
        self._obstacles = obstacles
        self._goal_position = goal_position
        self._goal_position_tolerance = float(goal_position_tolerance)
        self._goal_angle_tolerance = (
            None if goal_angle_tolerance is None else float(goal_angle_tolerance)
        )
        self._failure_checker = failure_checker

    def _distance_to_goal(self):
        current_pos = self._robot._get_navigation_state()[:2]
        goal_position = self._robot._get_goal_position()
        if goal_position is None:
            return float("inf")
        return float(np.linalg.norm(current_pos - goal_position[:2], ord=1))

    def run_navigation(self, navigation_time, *, reference_path=None):
        if reference_path is None:
            self._robot.run_global_planner(
                self._robot._system, self._obstacles, self._goal_position
            )
        else:
            path = np.array(reference_path, dtype=float, copy=True)
            if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
                raise ValueError("reference_path must contain at least two finite XY points")
            self._robot._global_path = path
            self._robot._global_planner_logger._paths.append(path)

        print(f"Start position: {self._robot._get_navigation_state()[:2]}")
        print(f"Goal: {self._goal_position[:2]}")
        print(
            "Goal criterion: "
            f"position L1 <= {self._goal_position_tolerance}m"
        )
        if self._goal_angle_tolerance is not None:
            print(f"Heading criterion: angle <= {self._goal_angle_tolerance}rad")

        while self._robot._system._time < navigation_time:
            self._robot.run_local_planner()
            self._robot.run_controller(self._obstacles)
            self._robot.run_system()

            if self._robot.is_goal_reached(self._goal_position_tolerance, self._goal_angle_tolerance):
                current_pos = self._robot._get_navigation_state()[:2]
                print(f"Goal reached at: {current_pos}, time: {self._robot._system._time:.2f} s")
                return {
                    "status": "success",
                    "failure_reason": None,
                    "goal_reached": True,
                    "final_time": float(self._robot._system._time),
                    "distance_to_goal": self._distance_to_goal(),
                }

            if self._failure_checker is not None:
                failure_info = self._failure_checker(self)
                if failure_info is not None:
                    reason = failure_info.get("reason", "failure")
                    print(f"Navigation stopped: {reason}")
                    return {
                        "status": "failure",
                        "failure_reason": reason,
                        "goal_reached": False,
                        "final_time": float(self._robot._system._time),
                        "distance_to_goal": self._distance_to_goal(),
                    }
        else:
            current_pos = self._robot._get_navigation_state()[:2]
            distance_to_goal = self._distance_to_goal()
            print(f"Timed out at: {current_pos}, distance to goal: {distance_to_goal:.3f}m")
            return {
                "status": "timeout",
                "failure_reason": "timeout",
                "goal_reached": False,
                "final_time": float(self._robot._system._time),
                "distance_to_goal": float(distance_to_goal),
            }
