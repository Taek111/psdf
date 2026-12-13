"""Cross-check the two self-contained packages without a running ROS master."""

import sys
import unittest
from pathlib import Path

import casadi as ca
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "psdf_mpc"), str(ROOT / "psdf_ros/src")]

from models.psdf_wrapper import PSDFWrapper as MPCWrapper
from psdf_ros.core.analytic_psdf_casadi import AnalyticPSDFCasADi
from psdf_ros.core.psdf_wrapper import PSDFWrapper as ROSWrapper


class PSDFCompatibility(unittest.TestCase):
    def setUp(self):
        self.footprint = torch.tensor(
            [[-0.5, -0.25], [0.5, -0.25], [0.5, 0.25], [-0.5, 0.25]],
            dtype=torch.float64,
        )
        self.poses = torch.tensor(
            [[0.0, 0.0, 0.0], [1.75, 0.0, 0.0], [0.2, 0.1, 0.17]],
            dtype=torch.float64,
        )

    def test_packaged_sources_match(self):
        # Keep the catkin package installable without importing the standalone simulator.
        for name in ("models/psdf.py", "models/psdf_wrapper.py", "control/analytic_psdf_casadi.py"):
            with self.subTest(name=name):
                src = ROOT / "psdf_mpc" / name
                ros = ROOT / "psdf_ros/src/psdf_ros/core" / src.name
                self.assertEqual(src.read_bytes(), ros.read_bytes())

    def test_distances_padding_and_clear(self):
        mpc = MPCWrapper(self.footprint, 3, 6)
        mpc.add_rectangle_obstacle(2, 3, -1, 1)
        ros = ROSWrapper(self.footprint, 3, 6)
        ros.update_edge_clusters(mpc.A, mpc.B, mpc.mask)
        values, gradients = ros(self.poses)
        self.assertEqual(values.shape, (3,))
        self.assertEqual(gradients.shape, (3, 3))
        np.testing.assert_allclose(values[:2], [1.5, -0.25])
        np.testing.assert_allclose(gradients[0], [-1, 0, 0], atol=1e-10)
        torch.testing.assert_close((values, gradients), mpc(self.poses))
        ros.update_edge_clusters([], [])
        distance, grad = ros(self.poses[0])
        self.assertEqual(distance.item(), 1000.0)
        torch.testing.assert_close(grad, torch.zeros_like(grad))

    def test_gradient_and_casadi_parameters(self):
        ros = ROSWrapper(self.footprint, 3, 6)
        ros.add_rectangle_obstacle(2, 3, -1, 1)
        pose = self.poses[-1]
        # Perturb a pose with a unique nearest feature, away from contact.
        delta = 1e-6 * torch.eye(3, dtype=pose.dtype)
        finite_diff = (ros(pose + delta)[0] - ros(pose - delta)[0]) / 2e-6
        bridge = AnalyticPSDFCasADi(ros)
        params = bridge.get_params(self.poses)
        self.assertEqual(params.shape, (3, 7))
        np.testing.assert_allclose(params[-1], bridge.get_params(pose))
        x = ca.MX.sym("x", 3)
        phi = bridge(x)
        evaluate = ca.Function("linearization", [x, bridge.get_sym_params()],
                               [phi, ca.gradient(phi, x)])
        value, gradient = evaluate(pose.numpy(), params[-1])
        self.assertAlmostEqual(float(value), ros(pose)[0].item())
        np.testing.assert_allclose(np.asarray(gradient).ravel(), finite_diff, atol=1e-8)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_graph_after_obstacle_update(self):
        cpu = MPCWrapper(self.footprint.float(), 3, 6)
        cuda = ROSWrapper(self.footprint.float(), 3, 6, device="cuda",
                          use_cuda_graph=True, graph_batch_size=len(self.poses))
        for offset in (2.0, 4.0):
            for model in (cpu, cuda):
                model.add_rectangle_obstacle(offset, offset + 1, -1, 1)
            actual = tuple(t.cpu() for t in cuda(self.poses))
            torch.testing.assert_close(actual, cpu(self.poses), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
