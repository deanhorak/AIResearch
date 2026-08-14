from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ModelConfig:
    """Shared settings keep baselines parameter-comparable."""

    vocab_size: int = 8192
    width: int = 256
    layers: int = 6
    heads: int = 4
    ff_width: int = 1024
    local_window: int = 128
    recurrent_state: int = 64
    recurrent_intervals: Tuple[int, int, int] = (1, 8, 64)
    decoded_state_slots: int = 4
    episodic_slots: int = 0
    episodic_top_k: int = 4
    differentiable_episodic: bool = True
    fast_weight_rank: int = 0
    fast_weight_episodes: int = 1
    episodic_read_scale: float = 1.0
    episodic_logit_scale: float = 0.0
    associative_state: bool = False
    associative_learned_gate: bool = True
    associative_fast_path: bool = False
    associative_read_scale: float = 1.0
    associative_logit_scale: float = 0.0
    controller_cue_offset: int = 0
    max_seq_len: int = 2048
    dropout: float = 0.0
    tie_embeddings: bool = True
    learned_position: bool = True

    def __post_init__(self) -> None:
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if self.local_window < 1:
            raise ValueError("local_window must be positive")
        if len(self.recurrent_intervals) != 3:
            raise ValueError("three recurrent intervals are required")
        if any(x < 1 for x in self.recurrent_intervals):
            raise ValueError("recurrent intervals must be positive")
        if self.fast_weight_episodes < 1:
            raise ValueError("fast_weight_episodes must be positive")
        if self.controller_cue_offset < 0:
            raise ValueError("controller_cue_offset must be nonnegative")


@dataclass
class TrainConfig:
    batch_size: int = 8
    sequence_length: int = 512
    learning_rate: float = 3e-4
    steps: int = 1000
    grad_accumulation: int = 1
    mixed_precision: bool = True
    activation_checkpointing: bool = False
    seed: int = 1
    device: str = "auto"
    aux_teacher_weight: float = 0.0
    aux_horizon_weight: float = 0.0
    budget_weight: float = 0.0


def resolve_device(requested: str) -> str:
    if requested == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return requested
