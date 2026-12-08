"""Triton kernels of the NeuronSpark operators (Triton 3.5.1).

Shared pieces: :mod:`neuronspark.ops.triton._ptx` (inline-PTX round-to-nearest helpers that pin the rounding of the
kernels to the reference arithmetic) and the device queries below.

Launch configurations are fixed constants at the top of each kernel module (no autotuning at run time).  Kernels that
use tcgen05 or tensor memory call :func:`require_sm100` and raise on other GPUs; nothing falls back silently.  The
operators also run on the GB10 (compute capability 12.1, no tcgen05 / tensor memory): where an operator's datacenter
kernel needs those, the operator launches a plain Triton kernel of the same expressions there (:func:`is_sm100` and
:func:`is_gb10` select; :func:`require_training_gpu` and :func:`require_inference_gpu` state the supported set).  In a
process whose CUDA devices are all datacenter Blackwell GPUs, which is found once, the two selectors answer without a
look at their device: the dispatch costs these GPUs a function call.

The assembler.  The ptxas bundled with Triton 3.5.1 (CUDA 12.8) knows neither ``sm_103a`` (GB300) nor ``sm_121a``
(GB10).  The package requires the ``nvidia-cuda-nvcc`` wheel on aarch64, the architecture of these two GPUs' hosts,
and when this module is imported there without ``TRITON_PTXAS_PATH``, it names the wheel's ptxas in that variable:
Triton reads it at every compilation, so whichever operator is called first is assembled by it.  A
``TRITON_PTXAS_PATH`` that is set is left as it is.  On the GB10 the kernels need the ptxas of CUDA 13.1 or later (the
one of CUDA 13.0 fuses packed fp32 multiply-adds into FMAs for that target whatever ``--fmad`` says, which moves the
rounding of the kernels off their references): the first query of the device's compute capability raises when Triton
would assemble with an older one.
"""
from __future__ import annotations

import functools
import importlib.metadata
import os
import platform
from typing import Optional, Tuple, Union

import torch

__all__ = ["device_capability", "is_gb10", "is_sm100", "num_sms", "require_cuda", "require_inference_gpu",
           "require_no_grad", "require_sm100", "require_training_gpu", "GB10", "PTXAS_MIN_SM12X", "SM100"]

SM100 = (10, 0)
GB10 = (12, 1)
#: the oldest CUDA release whose ptxas assembles the kernels for the GB10 with their arithmetic
PTXAS_MIN_SM12X = (13, 1)

_Device = Union[torch.device, str, int, torch.Tensor]


def _as_device(dev: _Device) -> torch.device:
    if isinstance(dev, torch.Tensor):
        dev = dev.device
    d = torch.device(dev) if not isinstance(dev, int) else torch.device("cuda", dev)
    if d.type != "cuda":
        return d
    return torch.device("cuda", torch.cuda.current_device() if d.index is None else d.index)


@functools.lru_cache(maxsize=None)
def _capability(index: int) -> Tuple[int, int]:
    cap = tuple(torch.cuda.get_device_capability(index))
    if cap == GB10:
        _require_ptxas_gb10()                    # (a refusal is not cached: checked again at the next query)
    return cap


@functools.lru_cache(maxsize=None)
def _sm_count(index: int) -> int:
    return int(torch.cuda.get_device_properties(index).multi_processor_count)


_DATACENTER, _OTHER = "datacenter", "other"
#: what the CUDA devices of this process are, found at the first call of a selector: ``_DATACENTER`` when every one
#: is of compute capability 10.x, else ``_OTHER``
_kind: Optional[str] = None


def _device_kind() -> str:
    global _kind
    caps = [_capability(i) for i in range(torch.cuda.device_count())]
    _kind = _DATACENTER if caps and all(c[0] == SM100[0] for c in caps) else _OTHER
    return _kind


def _wheel_ptxas() -> Optional[str]:
    """The ptxas of the ``nvidia-cuda-nvcc`` wheel installed in this environment, or ``None``."""
    try:
        files = importlib.metadata.files("nvidia-cuda-nvcc") or ()
    except importlib.metadata.PackageNotFoundError:
        return None
    for f in files:
        if f.name == "ptxas" and "nvidia" in f.parts:
            path = str(f.locate())
            return path if os.access(path, os.X_OK) else None
    return None


def _name_wheel_ptxas() -> None:
    """On an aarch64 host without ``TRITON_PTXAS_PATH``: names the ptxas of the ``nvidia-cuda-nvcc`` wheel of this
    environment in that variable (nothing when the environment has no such wheel).  Called when this module is
    imported, which precedes every kernel of the package; no device is queried."""
    if platform.machine() != "aarch64" or os.environ.get("TRITON_PTXAS_PATH"):
        return
    path = _wheel_ptxas()
    if path is not None:
        os.environ["TRITON_PTXAS_PATH"] = path


_name_wheel_ptxas()


def _ptxas_release(tool) -> Tuple[int, ...]:
    return tuple(int(v) for v in tool.version.split(".")[:2])


def _require_ptxas_gb10() -> None:
    """Raises unless Triton assembles with a ptxas of CUDA ``PTXAS_MIN_SM12X`` or later (the GB10's kernels)."""
    import triton
    tool = triton.knobs.nvidia.ptxas
    if _ptxas_release(tool) < PTXAS_MIN_SM12X:
        raise RuntimeError(
            f"neuronspark: the kernels for the GB10 (compute capability {GB10[0]}.{GB10[1]}) are assembled by the "
            f"ptxas of CUDA {PTXAS_MIN_SM12X[0]}.{PTXAS_MIN_SM12X[1]} or later, and Triton uses {tool.path} (CUDA "
            f"{tool.version}); install the nvidia-cuda-nvcc wheel (pip install 'nvidia-cuda-nvcc>="
            f"{PTXAS_MIN_SM12X[0]}.{PTXAS_MIN_SM12X[1]}') or set TRITON_PTXAS_PATH to a newer ptxas")


def device_capability(dev: _Device) -> Tuple[int, int]:
    """(major, minor) compute capability of a CUDA device (cached per device: a documented first-call cache)."""
    d = _as_device(dev)
    if d.type != "cuda":
        raise RuntimeError(f"neuronspark: a CUDA device is required, got {d}")
    return _capability(d.index)


def num_sms(dev: _Device) -> int:
    """Streaming-multiprocessor count of a CUDA device (cached per device)."""
    d = _as_device(dev)
    if d.type != "cuda":
        raise RuntimeError(f"neuronspark: a CUDA device is required, got {d}")
    return _sm_count(d.index)


def require_cuda(t: torch.Tensor, what: str) -> None:
    """Raise unless ``t`` is a CUDA tensor."""
    if not isinstance(t, torch.Tensor) or not t.is_cuda:
        raise RuntimeError(f"neuronspark.{what}: CUDA tensors are required")


def require_no_grad(what: str, *tensors) -> None:
    """Raise if grad mode is on and an operand (``None`` skipped) requires grad: the inference operator ``what`` has no
    backward, so its result would silently carry no gradient."""
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors):
        raise RuntimeError(f"neuronspark.{what}: an inference operator (no autograd): call it under torch.no_grad()")


def require_sm100(dev: _Device, what: str) -> None:
    """Raise unless the device is a datacenter Blackwell GPU (compute capability 10.x: B200 / GB200 10.0, B300 / GB300
    10.3): TMA / tcgen05 / TMEM / Gluon kernels.  Compute capability 12.x (RTX 50, RTX PRO 6000 Blackwell, GB10) has
    no tcgen05 or tensor memory."""
    cap = device_capability(dev)
    if cap[0] != SM100[0]:
        raise RuntimeError(f"neuronspark.{what}: requires a datacenter Blackwell GPU (compute capability 10.x; the "
                           f"supported models are NVIDIA B200 and GB300), got {cap[0]}.{cap[1]}")


def is_sm100(dev: _Device) -> bool:
    """Whether the device is a datacenter Blackwell GPU (compute capability 10.x).  ``True`` without a look at ``dev``
    in a process whose CUDA devices are all of them."""
    if (_kind or _device_kind()) is _DATACENTER:
        return True
    return device_capability(dev)[0] == SM100[0]


def is_gb10(dev: _Device) -> bool:
    """Whether the device is the GB10 (compute capability 12.1).  ``False`` without a look at ``dev`` in a process
    whose CUDA devices are all datacenter Blackwell GPUs."""
    if (_kind or _device_kind()) is _DATACENTER:
        return False
    return device_capability(dev) == GB10


def require_training_gpu(dev: _Device, what: str) -> None:
    """Raise unless the device is one the training operators run on: a datacenter Blackwell GPU (compute capability
    10.x: B200, GB300) or the GB10 (compute capability 12.1)."""
    cap = device_capability(dev)
    if cap[0] != SM100[0] and cap != GB10:
        raise RuntimeError(f"neuronspark.{what}: requires a datacenter Blackwell GPU (compute capability 10.x: NVIDIA "
                           f"B200, GB300) or the GB10 (compute capability 12.1), got {cap[0]}.{cap[1]}")


def require_inference_gpu(dev: _Device, what: str) -> None:
    """Raise unless the device is one the inference operators run on: a datacenter Blackwell GPU (compute capability
    10.x: B200, GB300) or the GB10 (compute capability 12.1)."""
    cap = device_capability(dev)
    if cap[0] != SM100[0] and cap != GB10:
        raise RuntimeError(f"neuronspark.{what}: requires a datacenter Blackwell GPU (compute capability 10.x: NVIDIA "
                           f"B200, GB300) or the GB10 (compute capability 12.1), got {cap[0]}.{cap[1]}")
