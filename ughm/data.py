"""Dependency-light corpus adapters for the fixed-token budget experiments."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Sequence

import torch
from torch import Tensor


@dataclass
class Vocabulary:
    token_to_id: dict[str, int]
    id_to_token: list[str]

    @classmethod
    def build(cls, texts: Iterable[str], size: int = 8192) -> "Vocabulary":
        counts = Counter(tok for text in texts for tok in text.split())
        words = ["<pad>", "<unk>"] + [w for w, _ in counts.most_common(max(0, size - 2))]
        return cls({w: i for i, w in enumerate(words)}, words)

    def encode(self, text: str) -> List[int]:
        unknown = self.token_to_id["<unk>"]
        return [self.token_to_id.get(tok, unknown) for tok in text.split()]

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.id_to_token[i] if 0 <= i < len(self.id_to_token) else "<unk>" for i in ids)


class TextStream:
    """Streaming text source; accepts TinyStories/WikiText-style plain files."""

    def __init__(self, path: str | Path, vocabulary: Vocabulary, sequence_length: int = 512):
        self.path, self.vocabulary, self.sequence_length = Path(path), vocabulary, sequence_length

    def token_ids(self) -> Iterator[int]:
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                yield from self.vocabulary.encode(line)

    def batches(self, batch_size: int, device: str = "cpu") -> Iterator[Tensor]:
        buffer: list[int] = []
        for token in self.token_ids():
            buffer.append(token)
            if len(buffer) >= batch_size * self.sequence_length:
                batch = torch.tensor(buffer[: batch_size * self.sequence_length], dtype=torch.long, device=device)
                yield batch.view(batch_size, self.sequence_length)
                buffer = buffer[batch_size * self.sequence_length:]
