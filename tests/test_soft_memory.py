import torch

from ughm.config import ModelConfig
from ughm.memory import SoftEpisodicMemory
from ughm.models import build_model


def test_soft_episodic_memory_is_differentiable_and_bounded():
    memory = SoftEpisodicMemory(8, 4)
    sequence = torch.randn(2, 12, 8, requires_grad=True)
    read, writes, occupancy = memory(sequence)
    (read.pow(2).mean() + writes.mean()).backward()
    assert sequence.grad is not None
    assert read.shape == sequence.shape
    assert occupancy.max() <= 4


def test_hybrid_episodic_path_reports_soft_writes():
    cfg = ModelConfig(vocab_size=97, width=16, layers=1, heads=4, ff_width=32,
                      local_window=4, recurrent_intervals=(1, 2, 4), episodic_slots=4, max_seq_len=16)
    result = build_model("hybrid", cfg)(torch.randint(0, 97, (1, 8)))
    assert result["memory_writes"].shape == (1, 8)
    assert result["episodic_occupancy"].max() <= 4


def test_hybrid_episodic_controller_gradient_is_finite():
    cfg = ModelConfig(vocab_size=41, width=16, layers=1, heads=4, ff_width=32,
                      local_window=4, recurrent_intervals=(1, 2, 4), episodic_slots=4, max_seq_len=16)
    model = build_model("hybrid", cfg)
    tokens = torch.randint(0, 41, (2, 8))
    output = model(tokens, reset_memory=True)
    (output["action_logits"].square().mean() + output["utility"].square().mean()).backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
               if parameter.grad is not None)


def test_hybrid_supports_hard_causal_key_value_memory():
    cfg = ModelConfig(vocab_size=41, width=16, layers=1, heads=4, ff_width=32,
                      local_window=4, recurrent_intervals=(1, 2, 4), episodic_slots=4,
                      differentiable_episodic=False, max_seq_len=16)
    model = build_model("hybrid", cfg)
    result = model(torch.randint(0, 41, (1, 8)))
    assert result["memory_writes"].shape == (1, 8)
    assert result["episodic_occupancy"].max() <= 4
