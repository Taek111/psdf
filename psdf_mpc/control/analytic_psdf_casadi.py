"""CasADi affine bridge backed by the augmented PSDF analytic gradient."""

from __future__ import annotations

from typing import Union

import casadi as ca
import numpy as np
import torch
from torch import Tensor


class AnalyticPSDFCasADi:
    """Expose ``phi_bar + g_bar.T @ (x - x_bar)`` to CasADi.

    Parameter order is ``[x_bar(3), phi_bar(1), gradient(3)]``.
    """

    parameter_dim = 7
    requires_external_shared_lib = False

    def __init__(
        self,
        model,
        device: Union[str, torch.device, None] = None,
        name: str = "analytic_psdf",
    ):
        self.model = model
        self.device = model.A.device if device is None else torch.device(device)
        self.name = str(name)

        self._x_bar = ca.MX.sym(f"{self.name}_x_bar", 3, 1)
        self._phi_bar = ca.MX.sym(f"{self.name}_phi_bar", 1, 1)
        self._gradient = ca.MX.sym(f"{self.name}_gradient", 3, 1)
        self._sym_params = ca.vertcat(self._x_bar, self._phi_bar, self._gradient)

    def __call__(self, pose):
        if not isinstance(pose, (ca.MX, ca.SX, ca.DM)):
            raise TypeError("AnalyticPSDFCasADi expects a CasADi MX, SX, or DM input")
        if int(np.prod(pose.shape)) != 3:
            raise ValueError(f"expected a three-element pose vector, got shape {pose.shape}")

        pose_vector = ca.reshape(pose, 3, 1)
        return self._phi_bar + ca.dot(self._gradient, pose_vector - self._x_bar)

    def get_sym_params(self):
        return self._sym_params

    def start_params(self, poses: np.ndarray):
        """Start a fixed CUDA horizon before the CPU prepares the solver."""
        if self.device.type == "cuda":
            submit = getattr(self.model, "start_mpc_query", None)
            if submit is not None:
                return submit(poses)
        return None

    def get_params(self, pose: Union[np.ndarray, Tensor]) -> np.ndarray:
        # The CPU MPC horizon is already a numeric NumPy batch.
        scene = None
        if (
            self.device.type == "cpu"
            and type(pose) is np.ndarray
            and pose.ndim == 2
            and pose.shape[1] == 3
            and pose.dtype.kind == "f"
        ):
            scene = getattr(self.model, "cpu_scene", None)
        if scene is not None:
            pose_array = pose
            single_pose = False
        else:
            pose_array = np.asarray(
                pose.detach().cpu().numpy() if isinstance(pose, Tensor) else pose
            )
            single_pose = pose_array.ndim == 1
            if single_pose:
                if pose_array.shape != (3,):
                    raise ValueError(f"expected pose shape (3,), got {pose_array.shape}")
                pose_array = pose_array[None, :]
            elif pose_array.ndim != 2 or pose_array.shape[1] != 3:
                raise ValueError(f"expected pose shape (B, 3), got {pose_array.shape}")
            if not np.issubdtype(pose_array.dtype, np.number):
                raise TypeError("pose values must be numeric")
            if not np.isfinite(pose_array).all():
                raise ValueError("pose values must be finite")

            pending = self.start_params(pose_array)
            if pending is not None:
                params = pending.finish()
                return params[0] if single_pose else params
            scene = getattr(self.model, "cpu_scene", None)

        if scene is not None:
            # Keep the CPU horizon in NumPy all the way to the native query.
            # Scene32 and Scene64 have distinct types. Cache only their precision,
            # never the scene itself, since an obstacle update can replace it.
            layout = getattr(self, "_cpu_layout", None)
            if layout is None or layout[0] is not type(scene):
                layout = (type(scene), self.model.A.numpy().dtype)
                self._cpu_layout = layout
            rows = np.ascontiguousarray(pose_array, dtype=layout[1])
            # Native scenes check every coordinate before evaluating the pose.
            try:
                phi, gradient = scene.query(rows)
            except ValueError:
                if not np.isfinite(pose_array).all():
                    raise ValueError("pose values must be finite") from None
                raise
            params = np.empty((len(rows), self.parameter_dim), dtype=rows.dtype)
            params[:, :3] = rows
            params[:, 3] = phi
            params[:, 4:] = gradient
            if not np.isfinite(params).all():
                raise ValueError("model phi and gradient outputs must be finite")
            return params[0] if single_pose else params

        model_dtype = self.model.A.dtype
        pose_tensor = torch.as_tensor(pose_array, dtype=model_dtype, device=self.device)
        if hasattr(self.model, "distance_and_gradient"):
            phi, gradient = self.model.distance_and_gradient(pose_tensor)
            phi = phi.squeeze(1)
        else:
            phi, gradient = self.model(pose_tensor)
        if phi.shape != (pose_tensor.shape[0],):
            raise ValueError(f"model phi must have shape (B,), got {tuple(phi.shape)}")
        if gradient.shape != (pose_tensor.shape[0], 3):
            raise ValueError(f"model gradient must have shape (B, 3), got {tuple(gradient.shape)}")
        params = torch.cat((pose_tensor, phi.unsqueeze(1), gradient), dim=1)
        params_array = params.detach().cpu().numpy()
        # acados needs host parameters anyway. Check both outputs after that
        # transfer to avoid synchronizing CUDA for two scalar truth values.
        if not np.isfinite(params_array[:, 3:]).all():
            raise ValueError("model phi and gradient outputs must be finite")
        return params_array[0] if single_pose else params_array
