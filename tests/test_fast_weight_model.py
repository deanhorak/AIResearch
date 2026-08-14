import torch

from ughm.config import ModelConfig
from ughm.models import build_model


def test_hybrid_model_exposes_episode_fast_weight_adaptation():
    cfg = ModelConfig(vocab_size=64, width=16, layers=1, heads=4, ff_width=32,
                      local_window=4, recurrent_intervals=(1, 2, 4), fast_weight_rank=2,
                      max_seq_len=16)
    model = build_model("hybrid", cfg)
    tokens = torch.randint(0, 64, (1, 8))
    loss = model.adapt_fast_weight_episode(tokens[:, :-1], tokens[:, 1:], steps=1, lr=1e-3)
    assert loss >= 0
    assert model(tokens[:, :-1])["pre_fast_hidden"].shape == (1, 7, 16)


def test_fast_weight_no_episodic_path_is_vectorized_shape_compatible():
    cfg = ModelConfig(vocab_size=32, width=16, layers=1, heads=4, ff_width=32,
                      local_window=4, recurrent_intervals=(1, 2, 4), fast_weight_rank=2,
                      max_seq_len=16)
    model = build_model("hybrid", cfg)
    output = model(torch.randint(0, 32, (2, 8)))
    assert output["hidden"].shape == (2, 8, 16)
    assert output["pre_fast_hidden"].shape == (2, 8, 16)


def test_hybrid_can_use_episode_indexed_fast_weight_slots():
    cfg = ModelConfig(vocab_size=32, width=16, layers=1, heads=4, ff_width=32,
                      local_window=4, recurrent_intervals=(1, 2, 4),
                      fast_weight_rank=2, fast_weight_episodes=2, max_seq_len=16)
    model = build_model("hybrid", cfg)
    tokens = torch.randint(0, 32, (1, 8))
    model.adapt_fast_weight_episode(tokens[:, :-1], tokens[:, 1:], steps=1,
                                    lr=1e-3, episode_id=1)
    output = model(tokens[:, :-1], fast_weight_episode=1)
    assert output["logits"].shape == (1, 7, 32)
