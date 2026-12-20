"""Buffered PSDF queries for the MPC and distance-only PyTorch interfaces."""

from __future__ import annotations

from threading import Lock

import numpy as np
import torch
from torch import Tensor, nn

from .psdf import PSDF


_CUDA_GRAPH_LOCK = Lock()


class _CudaGraphEvaluation:
    def __init__(self, psdf, inputs, poses, stream):
        self.stream = stream
        with torch.inference_mode(False), torch.no_grad():
            self.poses = torch.empty(poses.shape, dtype=poses.dtype, device=poses.device)
            self.poses.copy_(poses)
            warmup = torch.cuda.Stream(device=poses.device)
            warmup.wait_stream(stream)
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    psdf(*inputs, self.poses)
            stream.wait_stream(warmup)

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=warmup):
                self.distance, self.gradient = psdf(*inputs, self.poses)

    def replay(self, poses):
        self.poses.copy_(poses)
        self.graph.replay()
        # Callers can keep the returned tensors across replays and for backward.
        return self.distance.clone(), self.gradient.clone()


class _CudaMPCGraph:
    """One fixed horizon, including both host transfers and parameter packing."""

    def __init__(self, psdf, inputs, batch_size, stream):
        self.stream = stream
        self.pending = False
        with torch.inference_mode(False), torch.no_grad():
            dtype = inputs[0].dtype
            self.host_in = torch.zeros((batch_size, 3), dtype=dtype, device="cpu", pin_memory=True)
            self.host_out = torch.empty((batch_size, 7), dtype=dtype, device="cpu", pin_memory=True)
            self.src = self.host_in.numpy()
            self.dst = self.host_out.numpy()
            self.poses = inputs[0].new_empty((batch_size, 3))

            def evaluate():
                self.poses.copy_(self.host_in, non_blocking=True)
                distance, gradient = psdf(*inputs, self.poses)
                params = torch.cat((self.poses, distance[:, None], gradient), dim=1)
                self.host_out.copy_(params, non_blocking=True)

            # Load the extension and warm up on a side stream before capture.
            warmup = torch.cuda.Stream(device=self.poses.device)
            warmup.wait_stream(stream)
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    evaluate()
            warmup.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=warmup):
                evaluate()

    def start(self, poses):
        if self.pending:
            raise RuntimeError("The previous PSDF horizon is still in flight")
        np.copyto(self.src, poses)
        if not np.isfinite(self.src).all():
            raise ValueError("pose values must be finite")
        self.graph.replay()
        self.pending = True

    def finish(self, dtype=None):
        """Drain the replay before reusing either pinned buffer."""
        if not self.pending:
            raise RuntimeError("No PSDF horizon is in flight")
        try:
            self.stream.synchronize()
            if not np.isfinite(self.dst[:, 3:]).all():
                raise ValueError("model phi and gradient outputs must be finite")
            # The solver tightens distances in place. Never expose the DMA buffer.
            return self.dst.copy() if dtype is None else self.dst.astype(dtype)
        finally:
            self.pending = False


class psdfWrapper(nn.Module):
    """Distance-only [B, 1] interface with a first-order pose derivative.

    With device="auto", prefer CUDA when available. The default backend
    uses fused CUDA or native CPU queries with a PyTorch fallback.
    """

    def __init__(
        self,
        verts: Tensor,
        K_max: int,
        E_max: int,
        device: str | torch.device = "auto",
        *,
        use_cuda_graph: bool = True,
        backend: str = "auto",
    ):
        super().__init__()
        if device == "auto" and backend == "cpu":
            device = "cpu"
        elif device == "auto":
            device = verts.device if verts.is_cuda or not torch.cuda.is_available() else "cuda"
        self.psdf = PSDF(verts, backend=backend).to(device)
        self._cpu_scene = None
        self._polygon_key = None
        self.use_cuda_graph = use_cuda_graph
        self._graph_batch_size = None
        self._graph = None
        self._graph_key = None

        self.K_max = K_max
        self.E_max = E_max
        self.register_buffer("A", self.psdf.V.new_zeros((K_max, E_max, 2)))
        self.register_buffer("B", self.psdf.V.new_zeros((K_max, E_max, 2)))
        self.register_buffer("mask", torch.zeros(K_max, E_max, dtype=torch.bool, device=self.device))
        self.active_clusters = 0
        self._edge_slots = 0

    @property
    def device(self) -> torch.device:
        return self.A.device

    @property
    def cpu_scene(self):
        """Native geometry shared by the MPC horizon and diagnostic queries."""
        return self._cpu_scene if self.psdf.backend in ("cpu", "auto") else None

    def _reset_cuda_graph(self):
        if self._graph is not None:
            self._graph.stream.synchronize()
            self._graph = None
            self._graph_key = None

    def _apply(self, fn, recurse=True):
        self._reset_cuda_graph()
        self._cpu_scene = None
        self._polygon_key = None
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._reset_cuda_graph()
        self._cpu_scene = None
        self._polygon_key = None
        return super()._load_from_state_dict(*args, **kwargs)

    def __getstate__(self):
        state = super().__getstate__()
        state["_graph"] = None
        state["_graph_key"] = None
        state["_cpu_scene"] = None
        state["_polygon_key"] = None
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.__dict__.setdefault("_graph_batch_size", None)
        self.__dict__.setdefault("use_cuda_graph", self._graph_batch_size is not None)
        self.__dict__.setdefault("_edge_slots", self.E_max)
        self._cpu_scene = None
        self._polygon_key = None
        self._graph = self._graph_key = None

    def update_polygons(self, polygons):
        """Reuse the CPU scene or device buffers for unchanged host polygons."""
        dtype = np.float64 if self.A.dtype == torch.float64 else np.float32
        vertices = [np.ascontiguousarray(p, dtype=dtype) for p in polygons]
        if any(p.ndim != 2 or p.shape[1] != 2 for p in vertices):
            raise ValueError("Expected obstacle polygons with shape (E, 2)")
        # Compare coordinates, since a caller may move an obstacle in place.
        key = tuple(p.tobytes() for p in vertices)
        if self._polygon_key == key:
            return
        starts = [torch.from_numpy(p) for p in vertices]
        self.update_edge_clusters(starts, [p.roll(-1, 0) for p in starts])
        self._polygon_key = key

    # Retain the original CPU entry point for callers outside the optimizer.
    update_cpu_polygons = update_polygons

    @torch.no_grad()
    def update_edge_clusters(self, clusters_A, clusters_B, clusters_mask=None):
        """Replace the ROI with lists of edges or padded [K, E, 2] tensors."""
        is_list = isinstance(clusters_A, list)
        count = len(clusters_A)
        if len(clusters_B) != count:
            raise ValueError("Expected matching start and end clusters")
        slots = max((len(a) for a in clusters_A), default=0) if is_list else clusters_A.size(1)
        if count > self.K_max or slots > self.E_max:
            raise ValueError(f"ROI ({count}, {slots}) exceeds capacity ({self.K_max}, {self.E_max})")

        self.clear_clusters()
        if is_list:
            for k, (a, b) in enumerate(zip(clusters_A, clusters_B)):
                n = len(a)
                self.A[k, :n].copy_(a)
                self.B[k, :n].copy_(b)
                if clusters_mask is None:
                    self.mask[k, :n] = True
                else:
                    self.mask[k, :n].copy_(clusters_mask[k][:n])
        else:
            self.A[:count, :slots].copy_(clusters_A)
            self.B[:count, :slots].copy_(clusters_B)
            if clusters_mask is None:
                # Only all-zero endpoint pairs represent implicit padding.
                clusters_mask = ((clusters_A != 0) | (clusters_B != 0)).any(dim=-1)
            self.mask[:count, :slots].copy_(clusters_mask)

        self.active_clusters = count
        # E_max is storage capacity. Dispatch on the width of the current input.
        self._edge_slots = slots
        if count and self.device.type == "cpu":
            self._cpu_scene = self.psdf.prepare_cpu_scene(
                self.A[:count, :slots], self.B[:count, :slots], self.mask[:count, :slots]
            )

    def add_rectangle_obstacle(self, left, right, down, up):
        vertices = self.A.new_tensor([[left, down], [right, down], [right, up], [left, up]])
        self.update_edge_clusters([vertices], [vertices.roll(-1, 0)])

    def clear_clusters(self):
        self._cpu_scene = None
        self._polygon_key = None
        self.A.zero_()
        self.B.zero_()
        self.mask.zero_()
        self.active_clusters = 0
        self._edge_slots = 0

    def get_cluster_info(self):
        counts = self.mask[:self.active_clusters].sum(1).tolist()
        return {
            "active_clusters": self.active_clusters,
            "K_max": self.K_max,
            "E_max": self.E_max,
            "total_active_edges": sum(counts),
            **{f"cluster_{k}_edges": n for k, n in enumerate(counts)},
        }

    def forward(self, pose: Tensor) -> Tensor:
        distance, gradient = self.distance_and_gradient(pose)
        if torch.is_grad_enabled() and pose.requires_grad:
            pose_t = pose.reshape(-1, 3).to(distance)
            distance = distance + ((pose_t - pose_t.detach()) * gradient).sum(dim=1, keepdim=True)
        return distance

    @torch.no_grad()
    def distance_and_gradient(self, pose: Tensor) -> tuple[Tensor, Tensor]:
        """Return signed distances [B, 1] and world-frame pose gradients [B, 3]."""
        poses = pose.to(self.A)
        if poses.shape in ((3,), (3, 1)):
            poses = poses.reshape(1, 3)
        elif poses.ndim != 2 or poses.size(-1) != 3:
            raise ValueError(f"Expected pose shape (B, 3), (3,), or (3, 1), got {poses.shape}")

        if self.active_clusters == 0:
            return poses.new_full((poses.size(0), 1), 1000.0), torch.zeros_like(poses)

        scene = self.cpu_scene
        if scene is not None:
            distance, gradient = self.psdf.query_cpu(scene, poses)
            return distance.unsqueeze(1), gradient

        capture = poses.is_cuda and self.use_cuda_graph and (
            self._graph_batch_size is None or poses.size(0) == self._graph_batch_size
        )
        # A fixed MPC graph can replay across ROI changes. clear_clusters()
        # masks all unused rows, including after the obstacle count decreases.
        k = self.K_max if capture and self._graph_batch_size is not None else self.active_clusters
        e = self._edge_slots
        inputs = self.A[:k, :e], self.B[:k, :e], self.mask[:k, :e]
        if capture:
            distance, gradient = self._cuda_distance_and_gradient(poses, inputs)
        else:
            distance, gradient = self.psdf(*inputs, poses)
        return distance.unsqueeze(1), gradient

    def _cuda_distance_and_gradient(self, poses, inputs):
        with torch.cuda.device(poses.device):
            if torch.cuda.is_current_stream_capturing():
                return self.psdf(*inputs, poses)

            stream = torch.cuda.current_stream()
            autocast = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else None
            key = (poses.shape, poses.dtype, inputs[0].shape, stream, autocast,
                   torch.get_float32_matmul_precision(), self.psdf.backend)
            with _CUDA_GRAPH_LOCK:
                if self._graph_key != key:
                    self._reset_cuda_graph()
                    self._graph = _CudaGraphEvaluation(self.psdf, inputs, poses, stream)
                    self._graph_key = key
                return self._graph.replay(poses)


class PSDFWrapper(psdfWrapper):
    """MPC interface returning (distance [B], pose gradient [B, 3])."""

    def __init__(
        self,
        verts: Tensor,
        K_max: int,
        E_max: int,
        device: str | torch.device = "auto",
        *,
        use_cuda_graph: bool | None = False,
        graph_batch_size: int | None = None,
        backend: str = "auto",
    ):
        super().__init__(verts, K_max, E_max, device, use_cuda_graph=use_cuda_graph, backend=backend)
        if use_cuda_graph is None:
            self.use_cuda_graph = self.device.type == "cuda" and graph_batch_size is not None
        if self.use_cuda_graph:
            if self.device.type != "cuda" or graph_batch_size is None or graph_batch_size <= 0:
                raise ValueError("CUDA Graph requires a CUDA device and a positive batch size")
            self._graph_batch_size = graph_batch_size

    def start_mpc_query(self, poses: np.ndarray) -> _CudaMPCGraph | None:
        """Submit a host horizon, or leave non-MPC queries to the regular API."""
        if (not self.use_cuda_graph or self.device.type != "cuda" or not self.active_clusters
                or poses.shape != (self._graph_batch_size, 3)
                or self.A.dtype not in (torch.float32, torch.float64)):
            return None
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled():
                return None
            stream = torch.cuda.current_stream()
            # Fixed storage and masks allow changed polygons and fewer clusters
            # without recapture. A different edge width changes the kernel inputs.
            key = ("mpc", poses.shape, self.A.dtype, self._edge_slots, stream,
                   self.psdf.backend, torch.get_float32_matmul_precision())
            with _CUDA_GRAPH_LOCK:
                if self._graph_key != key:
                    self._reset_cuda_graph()
                    e = self._edge_slots
                    inputs = self.A[:, :e], self.B[:, :e], self.mask[:, :e]
                    self._graph = _CudaMPCGraph(self.psdf, inputs, len(poses), stream)
                    self._graph_key = key
                self._graph.start(poses)
                return self._graph

    def forward(self, pose: Tensor) -> tuple[Tensor, Tensor]:
        distance, gradient = self.distance_and_gradient(pose)
        return distance.squeeze(1), gradient
