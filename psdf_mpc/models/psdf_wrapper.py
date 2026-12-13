from __future__ import annotations

import torch
import torch.nn as nn
from .psdf import PSDF


class PSDFWrapper(nn.Module):
    """Evaluate exact PSDF values and pose gradients with optional CUDA Graph replay."""

    def __init__(
        self,
        verts: torch.Tensor,
        K_max: int,
        E_max: int,
        device: str | torch.device = "cpu",
        *,
        use_cuda_graph: bool = False,
        graph_batch_size: int | None = None,
    ):
        super().__init__()
        self.psdf = PSDF(verts).to(device)
        self.device = self.psdf.V.device

        self.K_max = K_max
        self.E_max = E_max

        # Padded edge cluster buffers (K_max, E_max, 2)
        self.register_buffer("A", self.psdf.V.new_zeros((K_max, E_max, 2)))
        self.register_buffer("B", self.psdf.V.new_zeros((K_max, E_max, 2)))
        self.register_buffer("mask", torch.zeros(K_max, E_max, dtype=torch.bool, device=self.device))

        self.active_clusters: int = 0           # Clusters in the current region of interest
        if use_cuda_graph and (
            self.device.type != "cuda" or graph_batch_size is None or graph_batch_size <= 0
        ):
            raise ValueError("CUDA Graph requires a CUDA device and a positive batch size")
        self.register_buffer(
            "_cluster_mask",
            torch.zeros(K_max, dtype=torch.bool, device=self.device) if use_cuda_graph else None,
            persistent=False,
        )
        self._graph_batch_size = graph_batch_size if use_cuda_graph else None
        self._graph = None
        self._static_poses = None
        self._graph_output = None

    @torch.no_grad()
    def update_edge_clusters(self, clusters_A, clusters_B, clusters_mask=None):
        """
        clusters_A, clusters_B : list of tensors or (K_roi, E_roi, 2) tensor
        clusters_mask : (K_roi, E_roi) tensor (optional)

        Each update replaces the region of interest, with up to K_max clusters
        and E_max edges per cluster.
        """
        if isinstance(clusters_A, list):
            # List of tensors - convert to padded tensor
            K_roi = len(clusters_A)
            assert K_roi <= self.K_max, f"ROI clusters ({K_roi}) exceeds K_max ({self.K_max})"

            # Reset buffers
            self.A.zero_()
            self.B.zero_()
            self.mask.zero_()

            for k in range(K_roi):
                E_k = clusters_A[k].shape[0]
                assert E_k <= self.E_max, f"Cluster {k} edge count ({E_k}) exceeds E_max ({self.E_max})"

                # Copy cluster data
                self.A[k, :E_k].copy_(clusters_A[k].to(self.device))
                self.B[k, :E_k].copy_(clusters_B[k].to(self.device))
                self.mask[k, :E_k] = True
                # print(f"A: {self.A[k, :E_k]}, B: {self.B[k, :E_k]}, mask: {self.mask[k, :E_k]}")
            self.active_clusters = K_roi

        else:
            # Tensor input - assume already padded
            K_roi, E_roi = clusters_A.shape[:2]
            assert K_roi <= self.K_max, f"ROI clusters ({K_roi}) exceeds K_max ({self.K_max})"
            assert E_roi <= self.E_max, f"ROI edges per cluster ({E_roi}) exceeds E_max ({self.E_max})"

            self.clear_clusters()

            # Copy data
            self.A[:K_roi, :E_roi].copy_(clusters_A.to(self.device))
            self.B[:K_roi, :E_roi].copy_(clusters_B.to(self.device))

            if clusters_mask is not None:
                self.mask[:K_roi, :E_roi].copy_(clusters_mask.to(self.device))
            else:
                # Only all-zero endpoint pairs represent implicit padding.
                edge_valid = ((clusters_A != 0) | (clusters_B != 0)).any(dim=-1)
                self.mask[:K_roi, :E_roi].copy_(edge_valid.to(self.device))
            self.active_clusters = K_roi

        if self._cluster_mask is not None:
            self._cluster_mask.zero_()
            self._cluster_mask[:self.active_clusters] = True

    def _normalize_pose(self, pose: torch.Tensor) -> torch.Tensor:
        pose_t = pose.to(self.device)
        if pose_t.ndim == 1:
            pose_t = pose_t.unsqueeze(0)
        elif pose_t.shape == (3, 1):
            pose_t = pose_t.T
        if pose_t.ndim != 2 or pose_t.size(-1) != 3:
            raise ValueError(f"Expected pose shape [B, 3] or [3], got {pose_t.shape}")
        return pose_t

    def _active_edges(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        active = self.active_clusters
        return self.A[:active], self.B[:active], self.mask[:active]

    def add_rectangle_obstacle(self, left, right, down, up):
        """
        Replace the active clusters with one rectangular obstacle.
        """
        vertices = torch.tensor([
            [left, down],    # bottom-left
            [right, down],   # bottom-right
            [right, up],     # top-right
            [left, up]       # top-left
        ], dtype=torch.float32, device=self.device)

        # Create edges from vertices (CCW)
        num_vertices = vertices.shape[0]
        edges_A = []
        edges_B = []

        for i in range(num_vertices):
            start_point = vertices[i]
            end_point = vertices[(i + 1) % num_vertices]
            edges_A.append(start_point)
            edges_B.append(end_point)

        edges_A = torch.stack(edges_A)  # (4, 2)
        edges_B = torch.stack(edges_B)  # (4, 2)

        # Add as single cluster
        self.update_edge_clusters([edges_A], [edges_B])

    def clear_clusters(self):
        """Remove all edge clusters."""
        self.A.zero_()
        self.B.zero_()
        self.mask.zero_()
        self.active_clusters = 0

    def get_cluster_info(self):
        """Return counts for the active clusters and edges."""
        info = {
            'active_clusters': self.active_clusters,
            'K_max': self.K_max,
            'E_max': self.E_max,
            'total_active_edges': self.mask[:self.active_clusters].sum().item()
        }

        for k in range(self.active_clusters):
            active_edges_k = self.mask[k].sum().item()
            info[f'cluster_{k}_edges'] = active_edges_k

        return info

    @torch.no_grad()
    def forward(self, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pose_t = self._normalize_pose(pose).to(dtype=self.A.dtype)
        if self.active_clusters == 0:
            return pose_t.new_full((pose_t.shape[0],), 1000.0), torch.zeros_like(pose_t)
        if pose_t.shape[0] != self._graph_batch_size:
            return self.psdf(*self._active_edges(), pose_t)

        if self._graph is None:
            self._capture_graph(pose_t)
        else:
            self._static_poses.copy_(pose_t)
        self._graph.replay()
        # The CasADi bridge consumes the static outputs before the next replay.
        return self._graph_output

    def _capture_graph(self, pose: torch.Tensor) -> None:
        static_poses = pose.clone(memory_format=torch.contiguous_format)
        inputs = (self.A, self.B, self.mask, static_poses)
        with torch.cuda.device(self.device):
            current_stream = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(current_stream)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.psdf(*inputs, cluster_mask=self._cluster_mask)
            current_stream.wait_stream(stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.psdf(*inputs, cluster_mask=self._cluster_mask)

        self._static_poses = static_poses
        self._graph_output = output
        self._graph = graph
