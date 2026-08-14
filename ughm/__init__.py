"""Utility-Gated Heterogeneous Memory research prototype."""

from .config import ModelConfig
from .models import (
    CausalTransformerLM,
    SlidingWindowTransformerLM,
    GatedRecurrentLM,
    UtilityGatedMemoryLM,
)

__all__ = [
    "ModelConfig",
    "CausalTransformerLM",
    "SlidingWindowTransformerLM",
    "GatedRecurrentLM",
    "UtilityGatedMemoryLM",
]
