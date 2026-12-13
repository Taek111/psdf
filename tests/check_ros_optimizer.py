"""Check both catkin vehicle models at rest using the installed ROS optimizer."""

import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from psdf_ros.core.psdf_optimizer import PSDFOptimizer, PSDFOptimizerConfig
from psdf_ros.core.utils import AckermannSystem, DifferentialDriveSystem

CONFIG = Path(__file__).resolve().parents[1] / "psdf_ros/config"


class ROSOptimizerTest(unittest.TestCase):
    def check_vehicle(self, vehicle, device):
        folder = CONFIG / vehicle
        planner = folder / "psdf_local_planner.yaml"
        config = PSDFOptimizerConfig.from_yaml(planner)
        params = yaml.safe_load(planner.read_text())
        config.tf = config.horizon * params["dt"]
        config.mat_Q = np.diag(params["Q"])
        config.mat_R = np.diag(params["R"])
        config.device = device
        vertices = yaml.safe_load((folder / "robot_footprint.yaml").read_text())["footprint"]
        if config.vehicle_model == "ackermann":
            system = AckermannSystem(np.zeros(3), wheelbase=config.wheelbase, vertices=vertices)
        else:
            system = DifferentialDriveSystem(np.zeros(3), vertices=vertices)
        reference = np.zeros((config.horizon, 3))
        optimizer = PSDFOptimizer()
        self.addCleanup(optimizer.cleanup)
        optimizer.setup(config, system, reference, [])
        # Clockwise obstacle edges match the line-segment adapter in psdf_ros.
        edges = torch.tensor([[6., -2.], [6., 2.], [7., 2.], [7., -2.]])
        optimizer.update_edge_clusters([edges], [edges.roll(-1, dims=0)])
        params = optimizer.psdf_model.get_params(np.zeros((config.horizon + 1, 3)))
        self.assertEqual(params.shape, (config.horizon + 1, 7))
        np.testing.assert_allclose(params[:, 3], 6.0 - max(v[0] for v in vertices), atol=1e-6)
        np.testing.assert_allclose(params[:, 4], -1.0, atol=1e-6)
        for clear in (False, True):
            if clear:
                optimizer.update_edge_clusters([], [])
            success, control, states, info = optimizer.solve(system._state, reference)
            self.assertTrue(success, info)
            self.assertEqual(states.shape, (3, config.horizon + 1))
            np.testing.assert_allclose(control, [0, 0], atol=1e-6)
            self.assertTrue(np.isfinite(states).all())

    def test_vehicles(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for vehicle in ("scout", "carla"):
            for device in devices:
                with self.subTest(vehicle=vehicle, device=device):
                    self.check_vehicle(vehicle, device)


if __name__ == "__main__":
    unittest.main()
