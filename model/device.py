"""Pick a torch device: CUDA (cloud) > MPS (Apple Silicon) > CPU.

Override with ``REWARD_DEVICE=cpu|mps|cuda|cuda:1``. Existing trainers keep their own
CUDA/CPU logic; new code should call :func:`select_device`.
"""

from __future__ import annotations

import os

import torch


def select_device(prefer: str | None = None) -> torch.device:
    """Return the requested device if available, else the best available one."""
    want = prefer or os.environ.get("REWARD_DEVICE")
    if want:
        dev = torch.device(want)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested {want}, but CUDA is not available.")
        if dev.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError(f"Requested {want}, but MPS is not available.")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
