"""Public polygon-set signed distance and analytical pose gradient API."""

from __future__ import annotations

import warnings

import torch
from torch import Tensor

from . import psdf_cpu, psdf_cuda
from .psdf_torch import PSDFTorch


class PSDF(PSDFTorch):
    """Compute distance [B] and world-frame pose gradient [B, 3].

    Use backend="auto" for fused CUDA or native CPU queries with a PyTorch
    fallback. "cpu" requires closed convex CCW polygons on CPU in FP32 or
    FP64. "torch" always uses tensor operations. "cuda" requires a
    nonempty CUDA FP32/FP64 query with a convex CCW footprint (at least
    three vertices) and closed convex obstacles. Edge counts may vary.
    Pass a boolean mask [K,E] for padding and optionally cluster_mask [K].
    """

    # Instances serialized before backend selection have no instance attribute.
    backend = "auto"

    def __init__(self, verts: Tensor, eps: float = 1e-8, *, backend: str = "auto"):
        if backend not in ("auto", "torch", "cuda", "cpu"):
            raise ValueError(f"Unknown PSDF backend {backend!r}. Expected auto, torch, cuda or cpu.")
        super().__init__(verts, eps)
        self.backend = backend

    def prepare_cpu_scene(self, A: Tensor, B: Tensor, mask: Tensor):
        """Prepare a native scene once per obstacle update in the MPC wrapper."""
        if self.backend not in ("cpu", "auto"):
            return None
        if self.V.device.type != "cpu" or self.V.dtype not in (torch.float32, torch.float64):
            if self.backend == "cpu":
                raise ValueError("PSDF backend='cpu' requires CPU FP32 or FP64 tensors")
            return None
        try:
            return psdf_cpu.scene_from_edges(
                self.V.detach().numpy(), A.detach().numpy(), B.detach().numpy(), mask.numpy()
            )
        except ImportError as exc:
            if self.backend == "cpu":
                raise
            warnings.warn(f"{exc} Using PyTorch.", RuntimeWarning, stacklevel=2)
        except ValueError:
            # Open segments and degenerate edges are supported only by PyTorch.
            if self.backend == "cpu":
                raise
        return None

    @staticmethod
    def query_cpu(scene, poses: Tensor) -> tuple[Tensor, Tensor]:
        distance, gradient = scene.query(poses.detach().contiguous().numpy())
        return torch.from_numpy(distance), torch.from_numpy(gradient)

    @torch.no_grad()
    def forward(self, A: Tensor, B: Tensor, mask: Tensor, poses: Tensor, *,
                cluster_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.backend == "cpu" or (self.backend == "auto" and A.device.type == "cpu"):
            valid = mask if cluster_mask is None else mask & cluster_mask[:, None]
            scene = self.prepare_cpu_scene(A, B, valid)
            if scene is not None:
                return self.query_cpu(scene, poses)
            if not valid.any():
                distance = poses.new_full((poses.size(0),), 1e6)
                if cluster_mask is not None and not cluster_mask.any():
                    distance.fill_(torch.inf)
                return distance, torch.zeros_like(poses)
        elif self.backend != "torch":
            required = self.backend == "cuda"
            if psdf_cuda.supports_cuda(self.V, A, poses):
                valid = mask if cluster_mask is None else mask & cluster_mask[:, None]
                result = psdf_cuda.evaluate(self, A, B, valid, poses, required=required)
                if result is not None:
                    if cluster_mask is None:
                        return result
                    # Preserve the original all-clusters-disabled convention.
                    distance, gradient = result
                    return distance.masked_fill(~cluster_mask.any(), torch.inf), gradient
            elif required:
                raise ValueError("PSDF backend='cuda' requires nonempty CUDA FP32/FP64 inputs, "
                                 "at least three footprint vertices and autocast disabled.")
        return super().forward(A, B, mask, poses, cluster_mask=cluster_mask)
