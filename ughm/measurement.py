"""Automated measurements required by Gate G0 and later Pareto analysis."""

from __future__ import annotations

import time
import subprocess
from typing import Dict
import torch
from torch import nn

from .models import parameter_count


def gpu_power_watts() -> float | None:
    """Best-effort instantaneous power sample from nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=2)
        return float(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, subprocess.SubprocessError, IndexError):
        return None


def measure_model(model: nn.Module, input_ids: torch.Tensor, warmup: int = 2, repeats: int = 5,
                  inner_repeats: int = 1) -> Dict[str, float]:
    if inner_repeats < 1:
        raise ValueError("inner_repeats must be positive")
    model.eval()
    cudagraph_step = getattr(torch.compiler, "cudagraph_mark_step_begin", None) if input_ids.is_cuda else None

    def run_once() -> None:
        if cudagraph_step is not None:
            cudagraph_step()
        model(input_ids)

    power_before = gpu_power_watts() if input_ids.is_cuda else None
    with torch.no_grad():
        for _ in range(warmup): run_once()
        if input_ids.is_cuda: torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            if input_ids.is_cuda:
                # CUDA events measure device execution without contaminating
                # batch-one results with host scheduling jitter.  This is the
                # timing basis required for the plan's repeatability gate.
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                for _ in range(inner_repeats):
                    run_once()
                end_event.record()
                end_event.synchronize()
                samples.append(float(start_event.elapsed_time(end_event)) / inner_repeats)
            else:
                start = time.perf_counter()
                for _ in range(inner_repeats):
                    run_once()
                samples.append((time.perf_counter() - start) * 1000 / inner_repeats)
    out = {
        "parameters": float(parameter_count(model)),
        "batch": float(input_ids.size(0)),
        "sequence_length": float(input_ids.size(1)),
        "latency_ms_mean": sum(samples) / len(samples),
        "latency_ms_min": min(samples),
        "latency_ms_max": max(samples),
        "latency_ms_relative_range": (max(samples) - min(samples)) / max(sum(samples) / len(samples), 1e-9),
        "timing_method": "cuda_events" if input_ids.is_cuda else "host_perf_counter",
        "inner_repeats": float(inner_repeats),
    }
    if input_ids.is_cuda:
        out["peak_vram_bytes"] = float(torch.cuda.max_memory_allocated(input_ids.device))
        power_after = gpu_power_watts()
        if power_before is not None: out["power_watts_before"] = power_before
        if power_after is not None:
            out["power_watts_after"] = power_after
            if power_before is not None:
                elapsed_s = sum(samples) * inner_repeats / 1000.0
                out["estimated_joules"] = ((power_before + power_after) / 2.0) * elapsed_s
                out["estimated_joules_per_token"] = out["estimated_joules"] / max(
                    input_ids.size(1) * repeats * inner_repeats, 1)
    return out


def persistent_memory_bytes(model: nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def causal_loss(model: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    result = model(tokens[:, :-1], tokens[:, 1:])
    return result["ntp_loss"]
