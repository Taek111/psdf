"""One lazy CUDA extension for PSDF tensor batches and static MPC horizons."""

from functools import lru_cache
from pathlib import Path
import sys
import warnings

import numpy as np
import torch


def _supports_scene(verts, edges):
    return (
        edges.is_cuda and verts.ndim == 2 and verts.size(0) >= 3 and verts.size(1) == 2
        and edges.ndim == 3 and edges.size(0) > 0 and edges.size(1) > 0 and edges.size(2) == 2
        and edges.dtype in (torch.float32, torch.float64)
        and not torch.is_autocast_enabled()
    )


def supports_cuda(verts, edges, poses):
    return poses.size(0) > 0 and _supports_scene(verts, edges)


@lru_cache(maxsize=1)
def _extension():
    """Build once before graph capture. CPU and torch-only calls skip JIT."""
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("cuda") / "psdf.cu"
    return load(name="psdf_witness_2d", sources=[str(source)],
                extra_cuda_cflags=["-O3", "--fmad=false"])


@lru_cache(maxsize=1)
def _optional_extension():
    try:
        return _extension()
    except (ImportError, OSError, RuntimeError) as exc:
        warnings.warn(f"PSDF CUDA extension unavailable, using PyTorch: {exc}",
                      RuntimeWarning, stacklevel=3)
        return None


@lru_cache(maxsize=1)
def load_kernel():
    """Return the registered tensor operator, including for direct callers."""
    _extension()
    return torch.ops.psdf_witness_2d.evaluate.default


def _buffers(model, A, B, mask):
    return (A.contiguous(), B.contiguous(), mask.contiguous(), model.V,
            model.n, model._lengths, model.poly_min, model.poly_max)


def evaluate(model, A, B, mask, poses, *, required):
    # Only loading failures may fall back. Running kernels must surface errors.
    if not required and _optional_extension() is None:
        return None
    kernel = load_kernel()
    a, b, valid, *footprint = _buffers(model, A, B, mask)
    return kernel(a, b, valid, poses.contiguous(), *footprint)


class PersistentMPC:
    """Keep a static scene resident and allow one outstanding horizon request."""

    @classmethod
    def try_create(cls, wrapper):
        if (wrapper is None or not sys.platform.startswith("linux")
                or wrapper.device.type != "cuda" or not wrapper.use_cuda_graph
                or wrapper._graph_batch_size != 15 or not wrapper.active_clusters
                or wrapper.psdf.backend not in ("auto", "cuda")
                or wrapper.A.dtype != torch.float32):
            return None
        k, e = wrapper.active_clusters, wrapper._edge_slots
        model = wrapper.psdf
        if not (0 < k <= wrapper.K_max and 1 <= e <= wrapper.E_max
                and _supports_scene(model.V, wrapper.A[:k, :e])):
            return None
        with torch.cuda.device(wrapper.device):
            props = torch.cuda.get_device_properties(wrapper.device)
            if (props.major < 7 or props.multi_processor_count < 16
                    or torch.cuda.is_current_stream_capturing()):
                return None
            module = _extension() if model.backend == "cuda" else _optional_extension()
            if module is None:
                return None
            # Compact unused capacity once. The engine retains the tensors until
            # its dedicated stream has stopped using the captured addresses.
            buffers = _buffers(model, wrapper.A[:k, :e], wrapper.B[:k, :e], wrapper.mask[:k, :e])
            torch.cuda.current_stream().synchronize()
            engine = module.create_mpc(buffers)
            return cls(engine, wrapper.device) if engine is not None else None

    def __init__(self, engine, device):
        self._engine = engine
        self._device = device

    @property
    def pending(self):
        return self._engine is not None and self._engine.pending

    def start(self, poses):
        if self._engine is None or self.pending:
            raise RuntimeError("Persistent PSDF query is closed or already in flight")
        poses = np.require(poses, dtype=np.float64, requirements=["C", "A"])
        try:
            self._engine.start(poses)
        except RuntimeError:
            self.close()
            raise
        return self

    def finish(self, dtype=None):
        if not self.pending:
            raise RuntimeError("No persistent PSDF query is in flight")
        try:
            result = self._engine.finish()
        except (RuntimeError, ValueError, TimeoutError):
            self.close()
            raise
        return result if dtype is float else result.astype(np.float32 if dtype is None else dtype, copy=False)

    def close(self):
        if self._engine is not None:
            with torch.cuda.device(self._device):
                self._engine = None

    def __del__(self):
        self.close()
