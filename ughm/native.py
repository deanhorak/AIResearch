"""Prerequisite checks for the post-G7 native/SNNFrame validation phase."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Dict

import torch

from .advanced import EventControlPlane


def select_events_reference(utility: torch.Tensor, uncertainty: torch.Tensor,
                            failure: torch.Tensor, write: torch.Tensor,
                            threshold: float = 0.72) -> tuple[torch.Tensor, ...]:
    """Scalar-priority reference for the CUDA/SNNFrame control selector."""
    active = torch.zeros_like(utility, dtype=torch.bool)
    kind = torch.zeros_like(utility, dtype=torch.uint8)
    score = torch.zeros_like(utility)
    for event_kind, signal in ((2, failure), (3, write), (1, uncertainty), (0, utility)):
        selected = (~active) & (signal > threshold)
        kind = torch.where(selected, torch.full_like(kind, event_kind), kind)
        score = torch.where(selected, signal, score)
        active = active | selected
    return kind, active.to(torch.uint8), score


def load_cuda_control_extension(verbose: bool = False):
    """Build/load the native CUDA control selector used by the G8 probe."""
    from torch.utils.cpp_extension import load

    root = Path(__file__).resolve().parent.parent / "native"
    return load(
        name="ughm_control_plane",
        sources=[str(root / "ughm_control_plane.cpp"),
                 str(root / "ughm_control_plane.cu")],
        extra_cflags=["-O3"], extra_cuda_cflags=["-O3"],
        with_cuda=True, verbose=verbose)


def native_status() -> Dict[str, object]:
    configured = os.environ.get("SNNFRAME_ROOT")
    configured_root = Path(configured) if configured else None
    source_available = bool(configured_root and (configured_root / "include/snnfw/EventObject.h").exists())
    library_available = bool(configured_root and (configured_root / "build/src/libsnnfw.a").exists())
    live_bridge_source = Path(__file__).resolve().parent.parent / "native" / "snnframe_live_bridge.hpp"
    cuda_control_source = Path(__file__).resolve().parent.parent / "native" / "cuda_control_plane.cu"
    cuda_extension_sources = (Path(__file__).resolve().parent.parent / "native" /
                              "ughm_control_plane.cu").exists()
    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    python_module = importlib.util.find_spec("snnframe") is not None
    return {"cuda_available": torch.cuda.is_available(), "snnframe_source_available": source_available,
            "snnframe_static_library_available": library_available,
            "live_bridge_source_available": live_bridge_source.exists(),
            "cuda_control_source_available": cuda_control_source.exists(),
            "cuda_compiler_available": (cuda_home / "bin" / "nvcc").exists(),
            "snnframe_python_module": python_module,
            "reference_control_plane": True, "native_extension": False,
            "cuda_extension_sources_available": cuda_extension_sources,
            "reason": "the live C++ bridge and native CUDA control selector are available; the complete-model G8 probe must still establish matched capability and profiled work/memory benefit"}


def reference_equivalence(seed: int = 1, width: int = 32) -> Dict[str, float]:
    """Reference determinism check used before replacing the control plane."""
    torch.manual_seed(seed)
    x = torch.randn(2, 8, width)
    first = EventControlPlane(width)(x)
    torch.manual_seed(seed)
    second = EventControlPlane(width)(x)
    error = float((first["event"] - second["event"]).abs().max())
    return {"max_event_error": error, "matched": float(error == 0.0)}
