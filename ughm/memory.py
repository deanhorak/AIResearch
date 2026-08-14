"""Memory substrates and routing primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class UtilityController(nn.Module):
    """Small controller; it cannot dominate the language model by construction."""

    def __init__(self, input_dim: int, state_dim: int, actions: int, hidden: Optional[int] = None):
        super().__init__()
        hidden = hidden or max(16, input_dim // 4)
        self.net = nn.Sequential(nn.Linear(input_dim + state_dim + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.action = nn.Linear(hidden, actions)
        self.utility = nn.Linear(hidden, 1)

    def forward(self, z: Tensor, state: Tensor, retrieval_diagnostic: Tensor) -> Dict[str, Tensor]:
        h = self.net(torch.cat((z, state, retrieval_diagnostic.unsqueeze(-1)), dim=-1))
        logits = self.action(h)
        return {"action_logits": logits, "action_probs": logits.softmax(-1), "utility": self.utility(h).squeeze(-1)}


class LinearAssociativeMemory(nn.Module):
    """Causal, bounded key/value state for selective recurrent experiments.

    The state is a normalized linear-attention accumulator.  At time ``t`` it
    can read associations formed by the adjacent ``(token[t-1], token[t])``
    pair, but it cannot read the current token's future value.  A learned
    transition gate suppresses ordinary neighboring text, while the state
    itself is a fixed ``width x width`` matrix rather than a token cache.
    """

    def __init__(self, width: int, hidden: int | None = None,
                 learned_gate: bool = True):
        super().__init__()
        hidden = hidden or max(8, width // 2)
        self.width = width
        self.learned_gate = learned_gate
        self.write_gate = (nn.Sequential(
            nn.Linear(2 * width, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        ) if learned_gate else None)

    def forward(self, token_embeddings: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if token_embeddings.ndim != 3 or token_embeddings.size(-1) != self.width:
            raise ValueError("token_embeddings must have shape [batch, time, width]")
        b, t, d = token_embeddings.shape
        previous = torch.cat((token_embeddings.new_zeros((b, 1, d)),
                              token_embeddings[:, :-1]), dim=1)
        if self.write_gate is None:
            gate = token_embeddings.new_ones((b, t))
        else:
            gate = self.write_gate(torch.cat((previous, token_embeddings), dim=-1)).squeeze(-1).sigmoid()
        gate = gate * torch.arange(t, device=token_embeddings.device, dtype=gate.dtype).gt(0)

        # Signed normalized features preserve content discrimination between
        # random keys.  Positive-only kernels make unrelated embeddings look
        # artificially similar, which is especially damaging on MQAR.
        key = F.normalize(previous, dim=-1)
        query = F.normalize(token_embeddings, dim=-1)
        updates = (gate[..., None, None] * key[..., :, None] *
                   token_embeddings[..., None, :])
        state = torch.cumsum(updates, dim=1)
        write_count = torch.cumsum(gate, dim=1)
        numerator = torch.einsum("btd,btdv->btv", query, state)
        read = numerator / write_count[..., None].clamp_min(1.0)
        return read, gate, write_count


class EpisodicMemory(nn.Module):
    """Fixed-capacity exact-ish records with top-k query reads and explicit eviction."""

    def __init__(self, key_dim: int, value_dim: int, slots: int, top_k: int = 4):
        super().__init__()
        self.key_dim, self.value_dim, self.slots, self.top_k = key_dim, value_dim, slots, min(top_k, max(slots, 1))
        self.register_buffer("keys", torch.zeros(1, max(slots, 1), key_dim), persistent=False)
        self.register_buffer("values", torch.zeros(1, max(slots, 1), value_dim), persistent=False)
        self.register_buffer("utilities", torch.zeros(1, max(slots, 1)), persistent=False)
        self.register_buffer("ages", torch.zeros(1, max(slots, 1), dtype=torch.long), persistent=False)
        self.register_buffer("valid", torch.zeros(1, max(slots, 1), dtype=torch.bool), persistent=False)
        self.clock = 0

    def _ensure_batch(self, batch: int, device: torch.device, dtype: torch.dtype) -> None:
        if self.slots == 0:
            return
        if self.keys.size(0) != batch or self.keys.device != device:
            self.keys = torch.zeros(batch, self.slots, self.key_dim, device=device, dtype=dtype)
            self.values = torch.zeros(batch, self.slots, self.value_dim, device=device, dtype=dtype)
            self.utilities = torch.zeros(batch, self.slots, device=device, dtype=dtype)
            self.ages = torch.zeros(batch, self.slots, device=device, dtype=torch.long)
            self.valid = torch.zeros(batch, self.slots, device=device, dtype=torch.bool)

    def reset(self) -> None:
        if self.slots:
            self.valid.zero_(); self.utilities.zero_(); self.ages.zero_()
        self.clock = 0

    def read(self, query: Tensor) -> Tuple[Tensor, Tensor]:
        b, d = query.shape
        if self.slots == 0:
            return torch.zeros_like(query), query.new_zeros(b)
        self._ensure_batch(b, query.device, query.dtype)
        # Episodic records are explicit runtime state, not trainable tensors.
        # Detaching the lookup also permits safe in-forward writes/evictions.
        scores = torch.einsum("bd,bsd->bs", query.detach(), self.keys) / max(d, 1) ** 0.5
        scores = scores.masked_fill(~self.valid, float("-inf"))
        k = min(self.top_k, self.slots)
        vals, idx = scores.topk(k, dim=-1)
        selected_valid = self.valid.gather(1, idx)
        safe_vals = vals.masked_fill(~selected_valid, 0)
        weights = safe_vals.softmax(-1) * selected_valid.to(safe_vals.dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-9)
        # Writes happen during the same forward pass. Clone the non-gradient
        # store before gathering so later eviction cannot invalidate autograd's
        # saved tensor versions for the language-model loss.
        gathered = self.values.detach().clone().gather(1, idx[..., None].expand(-1, -1, self.value_dim))
        diagnostic = torch.where(self.valid.any(-1), vals.masked_fill(~selected_valid, float("-inf")).max(-1).values, vals.new_zeros(b)).detach()
        return (weights[..., None] * gathered).sum(1), diagnostic

    @torch.no_grad()
    def write(self, key: Tensor, value: Tensor, utility: Tensor, threshold: float = 0.0) -> Tensor:
        b = key.size(0)
        if self.slots == 0:
            return key.new_zeros(b)
        self._ensure_batch(b, key.device, key.dtype)
        should_write = utility > threshold
        if not should_write.any():
            return should_write.to(key.dtype)
        self.clock += 1
        invalid = ~self.valid
        # Evict the lowest utility, breaking ties by oldest age.
        score = self.utilities + self.valid.to(self.utilities.dtype) * 1e-6 * self.ages.to(self.utilities.dtype)
        victim = torch.where(invalid.any(-1), invalid.to(torch.int64).argmax(-1), score.argmin(-1))
        batch = torch.arange(b, device=key.device)
        selected = batch[should_write]
        selected_victim = victim[should_write]
        self.keys[selected, selected_victim] = key.detach()[should_write]
        self.values[selected, selected_victim] = value.detach()[should_write]
        self.utilities[selected, selected_victim] = utility.detach()[should_write]
        self.ages[selected, selected_victim] = self.clock
        self.valid[selected, selected_victim] = True
        return should_write.to(key.dtype)

    def occupancy(self) -> Tensor:
        return self.valid.float().sum(-1).mean() if self.slots else torch.tensor(0.0)


class SoftEpisodicMemory(nn.Module):
    """Differentiable fixed-slot memory for end-to-end Phase-3 training.

    Each item is softly assigned to one of M slots. Reads are query-conditioned
    attention over those slots; writes are gated and therefore receive a
    learning signal through future prediction loss. This is intentionally a
    discovery implementation, not the final hard-budget inference kernel.
    """

    def __init__(self, width: int, slots: int):
        super().__init__()
        if slots < 1:
            raise ValueError("soft episodic memory requires at least one slot")
        self.width, self.slots = width, slots
        self.router = nn.Linear(width, slots)
        self.write_gate = nn.Linear(width, 1)
        nn.init.constant_(self.write_gate.bias, -1.0)

    def forward(self, sequence: Tensor, write_signal: Tensor | None = None,
                keys: Tensor | None = None, values: Tensor | None = None,
                queries: Tensor | None = None) -> Tuple[Tensor, Tensor, Tensor]:
        b, t, d = sequence.shape
        key_stream = sequence if keys is None else keys
        value_stream = sequence if values is None else values
        query_stream = sequence if queries is None else queries
        if key_stream.shape != sequence.shape or value_stream.shape != sequence.shape or query_stream.shape != sequence.shape:
            raise ValueError("soft-memory streams must all have shape [batch, time, width]")
        memory_keys = sequence.new_zeros((b, self.slots, d))
        memory_values = sequence.new_zeros((b, self.slots, d))
        valid = sequence.new_zeros((b, self.slots))
        reads, writes, occupancies = [], [], []
        for i in range(t):
            z = sequence[:, i]
            query = query_stream[:, i]
            scores = torch.einsum("bd,bsd->bs", query, memory_keys) / max(d, 1) ** 0.5
            weights = scores.softmax(-1) * valid
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
            read = torch.einsum("bs,bsd->bd", weights, memory_values)
            write = (self.write_gate(z).sigmoid().squeeze(-1) if write_signal is None else write_signal[:, i])
            write = write.clamp(0.0, 1.0)
            key = key_stream[:, i]
            value = value_stream[:, i]
            assignment = self.router(z).softmax(-1) * write[:, None]
            new_valid = (valid + assignment).clamp(max=1.0)
            # Store normalized weighted averages.  Without this normalization,
            # a low-probability but correct write leaves a proportionally tiny
            # value that cannot influence the tied language head at retrieval.
            memory_keys = ((valid[..., None] * memory_keys) +
                           assignment[..., None] * key[:, None, :]) / new_valid[..., None].clamp_min(1e-6)
            memory_values = ((valid[..., None] * memory_values) +
                             assignment[..., None] * value[:, None, :]) / new_valid[..., None].clamp_min(1e-6)
            valid = new_valid
            reads.append(read)
            writes.append(write)
            occupancies.append(valid.sum(-1))
        return torch.stack(reads, 1), torch.stack(writes, 1), torch.stack(occupancies, 1)


class FastWeightLinear(nn.Module):
    """Low-rank episode-local adaptation; reset is explicit by design."""

    def __init__(self, in_features: int, out_features: int, rank: int):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base = nn.Linear(in_features, out_features)
        self.down = nn.Parameter(torch.randn(rank, in_features) * 0.02)
        self.up = nn.Parameter(torch.zeros(out_features, rank))
        self.register_buffer("episode_down", torch.zeros_like(self.down), persistent=False)
        self.register_buffer("episode_up", torch.zeros_like(self.up), persistent=False)

    def reset(self) -> None:
        self.episode_down.zero_(); self.episode_up.zero_()

    @torch.no_grad()
    def adapt(self, input_gradient: Tensor, output_gradient: Tensor, lr: float = 1e-3) -> None:
        if input_gradient.shape != self.down.shape or output_gradient.shape != self.up.shape:
            raise ValueError("fast-weight gradients must match low-rank factors")
        self.episode_down.add_(input_gradient, alpha=-lr)
        self.episode_up.add_(output_gradient, alpha=-lr)

    def forward(self, x: Tensor) -> Tensor:
        base = self.base(x)
        delta = (x @ (self.down + self.episode_down).t()) @ (self.up + self.episode_up).t()
        return base + delta

    def adapt_batch(self, inputs: Tensor, targets: Tensor, steps: int = 4, lr: float = 1e-2) -> float:
        """Perform explicit episode-local gradient updates on the low-rank factors."""
        down = self.episode_down.detach().clone().requires_grad_(True)
        up = self.episode_up.detach().clone().requires_grad_(True)
        for _ in range(steps):
            weight_delta = (self.up.detach() + up) @ (self.down.detach() + down)
            prediction = inputs @ (self.base.weight.detach() + weight_delta).t() + self.base.bias.detach()
            loss = (prediction - targets).pow(2).mean()
            grad_down, grad_up = torch.autograd.grad(loss, (down, up), allow_unused=False)
            down = (down - lr * grad_down).detach().requires_grad_(True)
            up = (up - lr * grad_up).detach().requires_grad_(True)
        with torch.no_grad():
            self.episode_down.copy_(down.detach())
            self.episode_up.copy_(up.detach())
        with torch.no_grad():
            return float((self(inputs) - targets).pow(2).mean())

    def consolidate_batch(self, inputs: Tensor, targets: Tensor, steps: int = 4, lr: float = 1e-3) -> float:
        """Offline consolidation of an episode into the slow base matrix."""
        was_training = self.training
        self.train()
        optimizer = torch.optim.SGD(self.base.parameters(), lr=lr)
        for _ in range(steps):
            loss = (self.base(inputs) - targets).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        self.eval() if not was_training else None
        return float((self.base(inputs) - targets).pow(2).mean().detach())


class EpisodeFastWeightBank(nn.Module):
    """Bounded episode-indexed fast-weight slots sharing one slow base map.

    A single low-rank episode factor is intentionally interference-prone.  This
    bank keeps the same low-rank update rule while giving each active episode a
    bounded namespace, making correction and reset explicit instead of relying
    on an optimizer to separate incompatible tasks.
    """

    def __init__(self, in_features: int, out_features: int, rank: int,
                 episodes: int = 4):
        super().__init__()
        if rank < 1 or episodes < 1:
            raise ValueError("rank and episodes must be positive")
        self.in_features, self.out_features = in_features, out_features
        self.rank, self.episodes = rank, episodes
        self.base = nn.Linear(in_features, out_features)
        self.down = nn.Parameter(torch.randn(rank, in_features) * 0.02)
        self.up = nn.Parameter(torch.zeros(out_features, rank))
        self.register_buffer("episode_down", torch.zeros(episodes, rank, in_features), persistent=False)
        self.register_buffer("episode_up", torch.zeros(episodes, out_features, rank), persistent=False)

    def _check_episode(self, episode_id: int) -> int:
        episode_id = int(episode_id)
        if episode_id < 0 or episode_id >= self.episodes:
            raise IndexError("episode id outside fast-weight bank capacity")
        return episode_id

    def reset(self) -> None:
        self.episode_down.zero_()
        self.episode_up.zero_()

    def reset_episode(self, episode_id: int) -> None:
        episode_id = self._check_episode(episode_id)
        self.episode_down[episode_id].zero_()
        self.episode_up[episode_id].zero_()

    def forward(self, x: Tensor, episode_id: int = 0) -> Tensor:
        episode_id = self._check_episode(episode_id)
        weight_delta = (self.up + self.episode_up[episode_id]) @ (
            self.down + self.episode_down[episode_id])
        return self.base(x) + x @ weight_delta.t()

    def adapt_batch(self, inputs: Tensor, targets: Tensor, episode_id: int = 0,
                    steps: int = 4, lr: float = 1e-2) -> float:
        """Adapt one slot while leaving all other episode slots untouched."""
        episode_id = self._check_episode(episode_id)
        down = self.episode_down[episode_id].detach().clone().requires_grad_(True)
        up = self.episode_up[episode_id].detach().clone().requires_grad_(True)
        for _ in range(steps):
            weight_delta = (self.up.detach() + up) @ (self.down.detach() + down)
            prediction = inputs @ (self.base.weight.detach() + weight_delta).t()
            prediction = prediction + self.base.bias.detach()
            loss = (prediction - targets).pow(2).mean()
            grad_down, grad_up = torch.autograd.grad(loss, (down, up), allow_unused=False)
            down = (down - lr * grad_down).detach().requires_grad_(True)
            up = (up - lr * grad_up).detach().requires_grad_(True)
        with torch.no_grad():
            self.episode_down[episode_id].copy_(down)
            self.episode_up[episode_id].copy_(up)
        with torch.no_grad():
            return float((self(inputs, episode_id) - targets).pow(2).mean())

    def episode_memory_bytes(self) -> int:
        return int((self.episode_down.numel() + self.episode_up.numel()) *
                   self.episode_down.element_size())


@dataclass
class EpisodeRecord:
    inputs: Tensor
    targets: Tensor
    episode_id: int


class EpisodeReplayBuffer:
    """Bounded replay records for explicit offline consolidation."""

    def __init__(self, capacity: int = 16):
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = capacity
        self.records: List[EpisodeRecord] = []

    def add(self, inputs: Tensor, targets: Tensor, episode_id: int) -> None:
        self.records.append(EpisodeRecord(inputs.detach().cpu(), targets.detach().cpu(), episode_id))
        if len(self.records) > self.capacity:
            self.records.pop(0)

    def __len__(self) -> int:
        return len(self.records)

    def replay(self, layer: FastWeightLinear, steps: int = 1, lr: float = 1e-3) -> Dict[str, float]:
        if not self.records:
            return {"episodes": 0.0, "mean_loss": 0.0}
        losses = []
        for record in self.records:
            layer.consolidate_batch(record.inputs.to(layer.base.weight.device),
                                     record.targets.to(layer.base.weight.device), steps, lr)
            with torch.no_grad():
                losses.append(float((layer.base(record.inputs.to(layer.base.weight.device)) -
                                     record.targets.to(layer.base.weight.device)).pow(2).mean()))
        return {"episodes": float(len(self.records)), "mean_loss": sum(losses) / len(losses)}
