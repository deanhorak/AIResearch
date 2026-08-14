import torch

from ughm.memory import EpisodeReplayBuffer, FastWeightLinear


def test_replay_consolidates_and_is_bounded():
    torch.manual_seed(0)
    layer = FastWeightLinear(4, 4, 2)
    buffer = EpisodeReplayBuffer(capacity=2)
    for episode in range(3):
        x = torch.randn(4, 4)
        buffer.add(x, x, episode)
    assert len(buffer) == 2
    result = buffer.replay(layer, steps=1, lr=1e-3)
    assert result["episodes"] == 2
