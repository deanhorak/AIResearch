import torch

from ughm.memory import EpisodeFastWeightBank, FastWeightLinear
from ughm.experiments import phase5_replay_report


def test_fast_weight_episode_adapts_and_resets():
    torch.manual_seed(0)
    layer = FastWeightLinear(4, 4, rank=2)
    x = torch.randn(8, 4)
    target = x[:, :2].matmul(torch.randn(2, 4))
    before = float((layer(x) - target).pow(2).mean())
    layer.adapt_batch(x, target, steps=3, lr=0.01)
    after = float((layer(x) - target).pow(2).mean())
    layer.reset()
    reset = float((layer(x) - target).pow(2).mean())
    assert after < before
    assert abs(reset - before) < 1e-5


def test_episode_fast_weight_bank_preserves_independent_slots():
    torch.manual_seed(1)
    bank = EpisodeFastWeightBank(4, 4, rank=2, episodes=2)
    x = torch.randn(8, 4)
    rule_a = torch.randn(2, 4)
    rule_b = torch.randn(2, 4)
    target_a = x[:, :2] @ rule_a
    target_b = x[:, :2] @ rule_b
    bank.adapt_batch(x, target_a, episode_id=0, steps=8, lr=0.02)
    slot_a_before = bank(x, 0).detach().clone()
    bank.adapt_batch(x, target_b, episode_id=1, steps=8, lr=0.02)
    slot_a_after = bank(x, 0).detach()
    assert torch.allclose(slot_a_before, slot_a_after)
    bank.reset_episode(0)
    reset_a = float((bank(x, 0) - target_a).pow(2).mean())
    assert reset_a > 0.0


def test_replay_report_consolidates_after_reset():
    result = phase5_replay_report(seed=1)
    assert result["consolidation_improvement"] > 0
