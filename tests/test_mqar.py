import torch

from ughm.benchmarks.mqar import MQAR, evaluate_mqar
from ughm.experiments import phase1_mqar_report
from ughm.models import build_model
from ughm.config import ModelConfig


def test_mqar_generator_is_delayed_and_evaluable():
    example = MQAR(vocab_size=128, sequence_length=64, pairs=4, queries=4, seed=3).sample()
    assert example.queries
    assert example.write_positions
    assert all(position >= 32 for position, _, _ in example.queries)
    assert all(example.tokens[position] == key for position, key, _ in example.queries)


def test_mqar_evaluation_smoke():
    cfg = ModelConfig(vocab_size=128, width=16, layers=1, heads=4, ff_width=64,
                      local_window=8, recurrent_intervals=(1, 4, 8), max_seq_len=64)
    model = build_model("transformer", cfg)
    generator = MQAR(vocab_size=128, sequence_length=64, pairs=4, queries=4, seed=4)
    result = evaluate_mqar(model, [generator.sample()], "cpu")
    assert 0.0 <= result["recall"] <= 1.0


def test_mqar_evaluation_restores_training_mode():
    cfg = ModelConfig(vocab_size=128, width=16, layers=1, heads=4, ff_width=64,
                      local_window=8, recurrent_intervals=(1, 4, 8), max_seq_len=64)
    model = build_model("recurrent", cfg).train()
    generator = MQAR(vocab_size=128, sequence_length=64, pairs=4, queries=4, seed=5)
    evaluate_mqar(model, [generator.sample()], "cpu")
    assert model.training


def test_phase1_mqar_report_is_runnable_on_cpu():
    result = phase1_mqar_report(steps=1, seed=1, device="cpu")
    assert set(result["models"]) == {"transformer", "sliding", "recurrent", "hybrid"}
    assert "gate_g1" in result
