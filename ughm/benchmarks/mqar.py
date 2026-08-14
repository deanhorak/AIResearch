"""Small in-context associative-recall benchmark for the Phase-1 gate.

The generator intentionally keeps the key/value mapping random per example.
Successful recall therefore requires retaining information from the current
sequence, rather than memorizing a fixed vocabulary mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable, List


@dataclass(frozen=True)
class MQARExample:
    tokens: List[int]
    queries: List[tuple[int, int, int]]
    # Input positions at which the current token completes an association
    # whose key is the preceding token.  This is a training-only transition
    # label; evaluation never supplies it to the model.
    write_positions: tuple[int, ...] = ()


class MQAR:
    """Generate delayed key/value associations and multi-query probes."""

    def __init__(self, vocab_size: int = 512, sequence_length: int = 128,
                 pairs: int = 8, queries: int = 8, seed: int = 1):
        if vocab_size < 64 or sequence_length < 32:
            raise ValueError("vocab_size and sequence_length are too small")
        if pairs < 1 or queries < 1:
            raise ValueError("pairs and queries must be positive")
        if 2 * pairs + 2 * queries + 8 > sequence_length:
            raise ValueError("sequence_length cannot fit associations and queries")
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.pairs = pairs
        self.queries = queries
        self.rng = random.Random(seed)

    def sample(self) -> MQARExample:
        r = self.rng
        tokens = [r.randrange(16, self.vocab_size) for _ in range(self.sequence_length)]
        # Keep keys and values disjoint so an accidental copied key cannot be
        # counted as a correct value prediction.
        keys = r.sample(range(1, self.vocab_size // 3), self.pairs)
        values = r.sample(range(self.vocab_size // 2, self.vocab_size), self.pairs)
        mapping = list(zip(keys, values))
        pair_stride = max(2, (self.sequence_length // 2 - 4) // self.pairs)
        pair_positions = [2 + i * pair_stride for i in range(self.pairs)]
        for (key, value), position in zip(mapping, pair_positions):
            tokens[position] = key
            tokens[position + 1] = value
        query_start = self.sequence_length // 2
        query_stride = max(2, (self.sequence_length - query_start - 2) // self.queries)
        query_positions = [query_start + i * query_stride for i in range(self.queries)]
        sampled = [mapping[r.randrange(len(mapping))] for _ in range(self.queries)]
        query_rows = []
        write_positions = [position + 1 for _, position in zip(mapping, pair_positions)]
        for (key, value), position in zip(sampled, query_positions):
            if position + 1 >= self.sequence_length:
                break
            tokens[position] = key
            tokens[position + 1] = value
            query_rows.append((position, key, value))
        write_positions.extend(position + 1 for _, position in zip(sampled, query_positions)
                               if position + 1 < self.sequence_length)
        return MQARExample(tokens, query_rows, tuple(write_positions))


def evaluate_mqar(model, examples: Iterable[MQARExample], device: str) -> dict[str, float]:
    """Measure exact value recall at the delayed query positions."""
    import torch

    was_training = model.training
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for example in examples:
            tokens = torch.tensor([example.tokens], dtype=torch.long, device=device)
            output = model(tokens[:, :-1], reset_memory=True)
            positions = torch.tensor([q[0] for q in example.queries], device=device)
            targets = torch.tensor([q[2] for q in example.queries], device=device)
            predictions = output["logits"][0, positions].argmax(-1)
            correct += int((predictions == targets).sum())
            total += targets.numel()
    if was_training:
        model.train()
    return {"recall": correct / max(total, 1), "queries": float(total)}
