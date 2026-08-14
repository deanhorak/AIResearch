"""Later-plan primitives kept separate from the Phase 0/1 discovery backbone."""

from __future__ import annotations

from typing import Dict, Optional, Tuple
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class AdaptiveComputeGate(nn.Module):
    """Chunk-level regular routing for prediction-error-gated computation."""

    def __init__(self, width: int, threshold: float = 0.0):
        super().__init__()
        self.predict = nn.Linear(width, width)
        self.uncertainty = nn.Linear(width, 1)
        self.utility = nn.Linear(width, 1)
        self.threshold = threshold

    def forward(self, chunk: Tensor, predicted: Optional[Tensor] = None) -> Dict[str, Tensor]:
        estimate = self.predict(chunk)
        innovation = (chunk - estimate if predicted is None else chunk - predicted).pow(2).mean(-1)
        uncertainty = F.softplus(self.uncertainty(chunk).squeeze(-1))
        utility = self.utility(chunk).squeeze(-1).sigmoid()
        score = innovation + uncertainty + utility
        return {"prediction": estimate, "innovation": innovation, "uncertainty": uncertainty,
                "utility": utility, "compute": (score > self.threshold).float(), "score": score}


class StructuredMemory(nn.Module):
    """Small dynamic graph/VSA-style branch for binding and relational tests."""

    def __init__(self, width: int, max_nodes: int = 128):
        super().__init__()
        self.width, self.max_nodes = width, max_nodes
        self.register_buffer("nodes", torch.zeros(max_nodes, width), persistent=False)
        self.register_buffer("active", torch.zeros(max_nodes, dtype=torch.bool), persistent=False)
        self.register_buffer("edges", torch.zeros(max_nodes, max_nodes), persistent=False)

    def reset(self) -> None:
        self.nodes.zero_(); self.active.zero_(); self.edges.zero_()

    @torch.no_grad()
    def bind(self, subject: int, relation: int, object_: int, subject_value: Tensor, object_value: Tensor) -> None:
        if max(subject, object_) >= self.max_nodes or min(subject, object_) < 0:
            raise IndexError("structured-memory node id outside capacity")
        self.nodes[subject] = subject_value.detach(); self.nodes[object_] = object_value.detach()
        self.active[subject] = self.active[object_] = True
        self.edges[subject, object_] = float(relation)

    def retrieve(self, subject: int, relation: int) -> Tensor:
        if subject >= self.max_nodes or not self.active[subject]:
            return self.nodes.new_zeros(self.width)
        candidates = self.edges[subject] == float(relation)
        if not candidates.any():
            return self.nodes.new_zeros(self.width)
        return self.nodes[candidates].mean(0)

    def retrieve_path(self, subject: int, relations: Tuple[int, ...]) -> Tensor:
        """Follow a relation path without a parser or learned depth limit."""
        if subject < 0 or subject >= self.max_nodes or not self.active[subject]:
            return self.nodes.new_zeros(self.width)
        current = subject
        for relation in relations:
            if current < 0 or current >= self.max_nodes or not self.active[current]:
                return self.nodes.new_zeros(self.width)
            candidates = (self.edges[current] == float(relation)) & self.active
            if not candidates.any():
                return self.nodes.new_zeros(self.width)
            current = int(candidates.nonzero(as_tuple=False)[0, 0])
        return self.nodes[current]


class NeuralRelationalMemory(nn.Module):
    """Trainable relation operators with bounded vector state.

    The branch learns reusable relation transforms from one-step bindings and
    applies them repeatedly for multi-hop retrieval.  It stores no source
    token sequence and has no parser-specific node parameters.
    """

    def __init__(self, width: int, relations: int = 4):
        super().__init__()
        self.width, self.relations = width, relations
        self.operators = nn.Parameter(torch.randn(relations, width, width) * 0.02)

    def transition(self, state: Tensor, relation: Tensor | int) -> Tensor:
        if isinstance(relation, int):
            operator = self.operators[relation]
            return state @ operator
        operator = self.operators[relation]
        return torch.einsum("bd,bdh->bh", state, operator)

    def path(self, state: Tensor, relations: Tuple[int, ...]) -> Tensor:
        for relation in relations:
            state = self.transition(state, relation).softmax(-1)
        return state

    def edge_loss(self, subjects: Tensor, relations: Tensor, targets: Tensor) -> Tensor:
        logits = self.transition(subjects, relations)
        return F.cross_entropy(logits, targets.argmax(-1))


class StateBankPredictor(nn.Module):
    """Predict future observations from one large or several timed state banks."""

    def __init__(self, width: int, bank_widths: Tuple[int, ...],
                 intervals: Tuple[int, ...], horizons: Tuple[int, ...] = (1, 8, 32)):
        super().__init__()
        if not bank_widths or len(bank_widths) != len(intervals):
            raise ValueError("bank widths and intervals must have equal nonzero length")
        if any(width_i < 1 or interval < 1 for width_i, interval in zip(bank_widths, intervals)):
            raise ValueError("state bank widths and intervals must be positive")
        self.width = width
        self.bank_widths = tuple(bank_widths)
        self.intervals = tuple(intervals)
        self.horizons = tuple(horizons)
        self.banks = nn.ModuleList(nn.GRU(width, bank_width, batch_first=True)
                                   for bank_width in bank_widths)
        state_width = sum(bank_widths)
        self.heads = nn.ModuleList(nn.Linear(state_width, width) for _ in horizons)

    def forward(self, inputs: Tensor) -> Dict[str, Tensor]:
        states = []
        for bank, interval in zip(self.banks, self.intervals):
            sampled, _ = bank(inputs[:, ::interval])
            expanded = sampled.repeat_interleave(interval, dim=1)[:, :inputs.size(1)]
            states.append(expanded)
        state = torch.cat(states, dim=-1)
        predictions = torch.stack([head(state) for head in self.heads], dim=2)
        return {"state": state, "predictions": predictions}


class EventControlPlane(nn.Module):
    """Dense representations with sparse event signals for a future SNNFrame adapter."""

    def __init__(self, width: int, threshold: float = 0.5):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.threshold = threshold

    def forward(self, representation: Tensor, previous: Optional[Tensor] = None) -> Dict[str, Tensor]:
        innovation = representation if previous is None else representation - previous
        utility = self.score(representation).squeeze(-1).sigmoid()
        event = (innovation.pow(2).mean(-1).sqrt() + utility > self.threshold).to(representation.dtype)
        return {"utility": utility, "innovation": innovation, "event": event,
                "write": event * utility, "state_boundary": event}


class RegularRefinementStack(nn.Module):
    """Regular block stack with chunk-level conditional execution.

    Active chunks are compacted into one tensor for each block, then scattered
    back. This is intentionally coarse and regular so a real GPU can benefit;
    it avoids per-neuron sparse kernels and CPU decisions in the token loop.
    """

    def __init__(self, width: int, blocks: int = 4):
        super().__init__()
        self.blocks = nn.ModuleList(
            (nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 4), nn.GELU(),
                           nn.Linear(width * 4, width)) for _ in range(blocks))
        )

    def forward(self, x: Tensor, active: Tensor | None = None,
                active_blocks: Tensor | None = None) -> Tensor:
        if active is None and active_blocks is None:
            for block in self.blocks:
                x = x + block(x)
            return x
        if active_blocks is not None:
            if active_blocks.dtype != torch.bool or active_blocks.numel() != len(self.blocks):
                raise ValueError("active_blocks must be a boolean mask with one value per block")
            for enabled, block in zip(active_blocks.tolist(), self.blocks):
                if enabled:
                    x = x + block(x)
            return x
        if active.dtype != torch.bool or active.shape != x.shape[:-1]:
            raise ValueError("active mask must be boolean with shape [batch, chunks]")
        for block in self.blocks:
            flat = x.reshape(-1, x.size(-1))
            selected = active.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
            if selected.numel():
                updated = flat.index_select(0, selected)
                updated = updated + block(updated)
                flat = flat.index_copy(0, selected, updated)
                x = flat.view_as(x)
        return x
