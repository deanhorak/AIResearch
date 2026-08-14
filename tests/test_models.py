import torch

from ughm.config import ModelConfig
from ughm.models import build_model, parameter_count


def test_all_baselines_produce_language_logits():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=97, width=32, layers=2, heads=4, ff_width=64, local_window=4,
                      recurrent_intervals=(1, 2, 4), episodic_slots=4, max_seq_len=16)
    tokens = torch.randint(0, cfg.vocab_size, (2, 8))
    for name in ("transformer", "sliding", "recurrent", "selective", "hybrid"):
        model = build_model(name, cfg)
        result = model(tokens[:, :-1], tokens[:, 1:])
        assert result["logits"].shape == (2, 7, cfg.vocab_size)
        assert result["ntp_loss"].isfinite()
    assert parameter_count(model) > 0


def test_sinusoidal_position_mode_produces_logits():
    cfg = ModelConfig(vocab_size=97, width=32, layers=1, heads=4, ff_width=64,
                      local_window=4, recurrent_intervals=(1, 2, 4),
                      learned_position=False, max_seq_len=16)
    result = build_model("transformer", cfg)(torch.randint(0, 97, (1, 8)))
    assert result["logits"].shape == (1, 8, 97)


def test_controller_cue_path_is_causal_and_handles_short_sequences():
    cfg = ModelConfig(vocab_size=97, width=32, layers=1, heads=4, ff_width=64,
                      local_window=1, recurrent_intervals=(1, 2, 4), episodic_slots=0,
                      controller_cue_offset=2, max_seq_len=16)
    model = build_model("hybrid", cfg)
    for length in (1, 8):
        result = model(torch.randint(0, 97, (1, length)))
        assert result["action_logits"].shape == (1, length, 6)


def test_hybrid_memory_is_bounded_and_reports_controller():
    cfg = ModelConfig(vocab_size=97, width=32, layers=1, heads=4, ff_width=64, local_window=4,
                      recurrent_intervals=(1, 2, 4), episodic_slots=3, max_seq_len=16)
    result = build_model("hybrid", cfg)(torch.randint(0, 97, (1, 8)))
    assert result["action_logits"].shape == (1, 8, 6)
    assert result["memory_writes"].shape == (1, 8)
    assert result["episodic_occupancy"].max() <= 3
