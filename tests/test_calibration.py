from ughm.calibration import calibrate_configs, calibrate_to_target, budget_report
from ughm.config import ModelConfig


def test_gate_g0_calibration_is_within_two_percent_for_tiny_models():
    base = ModelConfig(vocab_size=97, width=16, layers=1, heads=4, ff_width=64, local_window=8, max_seq_len=128)
    configs, counts = calibrate_configs(base)
    ratios = budget_report(counts)
    assert set(configs) == {"transformer", "sliding", "recurrent", "hybrid"}
    assert all(abs(r - 1.0) <= 0.02 for r in ratios.values())


def test_inverse_calibration_can_target_the_hybrid_budget():
    base = ModelConfig(vocab_size=97, width=16, layers=1, heads=4, ff_width=64, local_window=8, max_seq_len=128)
    configs, counts = calibrate_to_target(base, target_name="hybrid")
    assert set(configs) == {"transformer", "sliding", "recurrent", "hybrid"}
    assert max(abs(count / counts["hybrid"] - 1.0) for count in counts.values()) <= 0.10
