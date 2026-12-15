"""Device and dtype policy for the whole project.

Device order (Phase 0 decision): CUDA -> Apple MPS -> CPU. Every tensor that enters
the model pipeline is float32 (AGENTS.md §1.2 rule 4); float64 is never placed on an
accelerator. NumPy preprocessing in ``src/data`` may use float64 for exact arithmetic
on the raw amounts and casts to float32 at the tensor boundary.
"""

from __future__ import annotations

import torch

DTYPE: torch.dtype = torch.float32
_VALID = ("auto", "cuda", "mps", "cpu")


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def select_device(preference: str = "auto") -> torch.device:
    """Return the compute device.

    ``auto`` picks the first available of cuda -> mps -> cpu. An explicit preference
    that is not available raises instead of silently falling back, so a run never
    reports results from a device other than the one its config names.
    """
    pref = preference.lower()
    if pref not in _VALID:
        raise ValueError(f"device preference must be one of {_VALID}, got {preference!r}")
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if mps_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but CUDA is not available")
    if pref == "mps" and not mps_available():
        raise RuntimeError("device 'mps' requested but MPS is not available")
    return torch.device(pref)


def configure_torch_defaults() -> None:
    """Make float32 the default floating dtype for tensors created without a dtype."""
    torch.set_default_dtype(DTYPE)


def to_device(x, device: torch.device) -> torch.Tensor:
    """Move array-like data to ``device`` as float32 (never float64)."""
    t = torch.as_tensor(x)
    if t.is_floating_point() or t.dtype in (torch.float64, torch.float16, torch.bfloat16):
        t = t.to(DTYPE)
    return t.to(device)


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    return device.type
