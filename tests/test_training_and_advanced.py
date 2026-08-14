import torch

from ughm.advanced import (AdaptiveComputeGate, EventControlPlane, NeuralRelationalMemory,
                           StateBankPredictor, StructuredMemory)
from ughm.config import ModelConfig, TrainConfig
from ughm.models import build_model
from ughm.training import train_probe


def test_training_probe_updates_a_small_model():
    cfg = ModelConfig(vocab_size=41, width=16, layers=1, heads=4, ff_width=32, local_window=4, max_seq_len=16)
    result = train_probe(build_model("recurrent", cfg), 41, TrainConfig(batch_size=2, sequence_length=8, steps=2, mixed_precision=False))
    assert result["steps"] == 2
    assert result["final_loss"] > 0


def test_later_primitives_have_explicit_control_signals():
    x = torch.randn(2, 4, 16)
    gate = AdaptiveComputeGate(16)
    assert gate(x)["compute"].shape == (2, 4)
    assert EventControlPlane(16)(x)["event"].shape == (2, 4)
    memory = StructuredMemory(16, 4)
    memory.bind(0, 3, 1, x[0, 0], x[0, 1])
    assert torch.allclose(memory.retrieve(0, 3), x[0, 1])


def test_neural_relational_memory_has_bounded_path_api():
    memory = NeuralRelationalMemory(8, 3)
    state = torch.eye(8)[:1]
    result = memory.path(state, (1, 1))
    assert result.shape == state.shape


def test_state_bank_predictor_has_explicit_layouts():
    inputs = torch.randn(2, 16, 8)
    one = StateBankPredictor(8, (24,), (1,))
    three = StateBankPredictor(8, (8, 8, 8), (1, 2, 4))
    assert one(inputs)["predictions"].shape == (2, 16, 3, 8)
    assert three(inputs)["state"].shape == (2, 16, 24)
