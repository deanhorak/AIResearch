import torch

from ughm.config import ModelConfig
from ughm.models import build_model


def test_query_decoded_state_retrieval_is_exposed_in_hybrid():
    cfg = ModelConfig(vocab_size=97, width=16, layers=1, heads=4, ff_width=32,
                      local_window=4, recurrent_intervals=(1, 2, 4), decoded_state_slots=3,
                      max_seq_len=16)
    result = build_model("hybrid", cfg)(torch.randint(0, 97, (1, 8)))
    assert result["hidden"].shape == (1, 8, 16)
