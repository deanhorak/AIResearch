"""Small, inspectable language models used by the measurement foundation."""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import ModelConfig
from .memory import (EpisodeFastWeightBank, EpisodicMemory, FastWeightLinear,
                     LinearAssociativeMemory, SoftEpisodicMemory,
                     UtilityController)


class FeedForward(nn.Module):
    def __init__(self, width: int, ff_width: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width, ff_width), nn.GELU(), nn.Linear(ff_width, width), nn.Dropout(dropout)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int, window: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.width, self.heads, self.window = width, heads, window
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.dropout = dropout

    def forward(self, x: Tensor) -> Tensor:
        b, t, c = x.shape
        if self.window == 1:
            # A one-token causal workspace has an exact attention result: the
            # value is the only visible key.  Keep the q/k parameters for
            # budget matching, but skip their projections, mask construction,
            # and SDPA launch on the latency-critical bounded-workspace path.
            value_weight = self.qkv.weight[2 * c:]
            value_bias = self.qkv.bias[2 * c:] if self.qkv.bias is not None else None
            return self.out(F.linear(x, value_weight, value_bias))
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        h = self.heads
        d = c // h
        q, k, v = (z.view(b, t, h, d).transpose(1, 2) for z in (q, k, v))
        mask = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
        if self.window is not None:
            idx = torch.arange(t, device=x.device)
            mask |= (idx[None, :] < idx[:, None] - self.window + 1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask, dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, c))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, window: Optional[int]):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(cfg.width), nn.LayerNorm(cfg.width)
        self.attn = CausalSelfAttention(cfg.width, cfg.heads, window, cfg.dropout)
        self.ff = FeedForward(cfg.width, cfg.ff_width, cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.n1(x))
        return x + self.ff(self.n2(x))


class BaseLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.width)
        if cfg.learned_position:
            self.position = nn.Embedding(cfg.max_seq_len, cfg.width)
        else:
            positions = torch.arange(cfg.max_seq_len, dtype=torch.float32)[:, None]
            div = torch.exp(torch.arange(0, cfg.width, 2, dtype=torch.float32) *
                            (-torch.log(torch.tensor(10000.0)) / cfg.width))
            sinusoidal = torch.zeros(cfg.max_seq_len, cfg.width)
            sinusoidal[:, 0::2] = torch.sin(positions * div)
            sinusoidal[:, 1::2] = torch.cos(positions * div[:sinusoidal[:, 1::2].shape[1]])
            self.register_buffer("position", sinusoidal, persistent=False)
        self.norm = nn.LayerNorm(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

    def logits(self, x: Tensor) -> Tensor:
        return self.lm_head(self.norm(x))

    def position_embeddings(self, positions: Tensor) -> Tensor:
        return self.position(positions) if isinstance(self.position, nn.Embedding) else self.position[positions]

    def ntp_loss(self, logits: Tensor, targets: Tensor) -> Tensor:
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


class CausalTransformerLM(BaseLM):
    """Full causal-attention baseline."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.blocks = nn.ModuleList(TransformerBlock(cfg, None) for _ in range(cfg.layers))

    def forward(self, input_ids: Tensor, targets: Optional[Tensor] = None, **_) -> Dict[str, Tensor]:
        _, t = input_ids.shape
        pos = torch.arange(t, device=input_ids.device)
        x = self.embedding(input_ids) + self.position_embeddings(pos)[None]
        for block in self.blocks:
            x = block(x)
        out = {"logits": self.logits(x), "hidden": x}
        if targets is not None:
            out["ntp_loss"] = self.ntp_loss(out["logits"], targets)
        return out


class SlidingWindowTransformerLM(CausalTransformerLM):
    """Parameter-matched local-attention baseline."""

    def __init__(self, cfg: ModelConfig):
        BaseLM.__init__(self, cfg)
        self.blocks = nn.ModuleList(TransformerBlock(cfg, cfg.local_window) for _ in range(cfg.layers))


class GatedRecurrentLM(BaseLM):
    """Bounded-state baseline with no exact long-term memory."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.cell = nn.GRUCell(cfg.width, cfg.width)
        self.input = nn.Sequential(nn.LayerNorm(cfg.width), FeedForward(cfg.width, cfg.ff_width, cfg.dropout))

    def forward(self, input_ids: Tensor, targets: Optional[Tensor] = None, **_) -> Dict[str, Tensor]:
        b, t = input_ids.shape
        state = input_ids.new_zeros((b, self.cfg.width), dtype=self.embedding.weight.dtype)
        xs = self.embedding(input_ids)
        outputs = []
        for i in range(t):
            state = self.cell(self.input(xs[:, i]), state)
            outputs.append(state)
        hidden = torch.stack(outputs, dim=1)
        out = {"logits": self.logits(hidden), "hidden": hidden, "state": state}
        if targets is not None:
            out["ntp_loss"] = self.ntp_loss(out["logits"], targets)
        return out


class SelectiveRecurrentLM(BaseLM):
    """Input-dependent bounded recurrence used for the Phase-1 ablation.

    This is deliberately a small Mamba-like selective state update rather than
    a second full language-model family: the update gate depends on both the
    current token representation and the previous state, and only one fixed
    state vector is retained at inference.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.input_norm = nn.LayerNorm(cfg.width)
        self.input_proj = nn.Linear(cfg.width, cfg.width)
        self.state_scale = nn.Parameter(torch.ones(cfg.width))
        self.selective_input = nn.Linear(cfg.width, cfg.width)
        self.selective_state = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, input_ids: Tensor, targets: Optional[Tensor] = None, **_) -> Dict[str, Tensor]:
        b, t = input_ids.shape
        state = input_ids.new_zeros((b, self.cfg.width), dtype=self.embedding.weight.dtype)
        xs = self.input_norm(self.embedding(input_ids))
        outputs = []
        for i in range(t):
            token = xs[:, i]
            gate = torch.sigmoid(self.selective_input(token) + self.selective_state(state))
            candidate = torch.tanh(self.input_proj(token) + self.state_scale * state)
            state = (1.0 - gate) * state + gate * candidate
            outputs.append(state)
        hidden = torch.stack(outputs, dim=1)
        out = {"logits": self.logits(hidden), "hidden": hidden, "state": state}
        if targets is not None:
            out["ntp_loss"] = self.ntp_loss(out["logits"], targets)
        return out


class UtilityGatedMemoryLM(BaseLM):
    """Local workspace + three explicit state horizons + episodic retrieval.

    The controller is exposed in the output so synthetic utility labels and
    future-prediction auxiliaries can be added without changing the backbone.
    """

    ACTIONS = ("drop", "fast_state", "medium_state", "slow_state", "episodic", "fast_weight")

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.workspace = nn.ModuleList(TransformerBlock(cfg, cfg.local_window) for _ in range(cfg.layers))
        # Full-sequence GRUs are the default research backend.  The explicit
        # associative fast path uses fused pooled updates instead; it retains
        # three bounded timescales without launching three cuDNN recurrent
        # kernels for every batch-one query.
        if cfg.associative_fast_path:
            self.state_banks = nn.ModuleList(nn.Identity() for _ in range(3))
            self.fast_state_projections = None
        else:
            self.state_banks = nn.ModuleList(
                nn.GRU(cfg.width, cfg.width, batch_first=True) for _ in range(3))
            self.fast_state_projections = None
        self.state_projection = nn.Linear(3 * cfg.width, cfg.width)
        self.decoded_state_keys = nn.Linear(3 * cfg.width, cfg.decoded_state_slots * cfg.width)
        self.decoded_state_values = nn.Linear(3 * cfg.width, cfg.decoded_state_slots * cfg.width)
        self.decoded_state_query = nn.Linear(cfg.width, cfg.width)
        self.controller = UtilityController(cfg.width, 3 * cfg.width, len(self.ACTIONS))
        self.controller_cue = (nn.Linear(cfg.width, cfg.width, bias=False)
                               if cfg.controller_cue_offset else None)
        self.episodic = EpisodicMemory(cfg.width, cfg.width, cfg.episodic_slots, cfg.episodic_top_k)
        self.soft_episodic = (SoftEpisodicMemory(cfg.width, cfg.episodic_slots)
                              if cfg.episodic_slots and cfg.differentiable_episodic else None)
        self.associative = (LinearAssociativeMemory(
            cfg.width, learned_gate=cfg.associative_learned_gate)
            if cfg.associative_state else None)
        if cfg.fast_weight_rank:
            self.fast_weight = (EpisodeFastWeightBank(
                cfg.width, cfg.width, cfg.fast_weight_rank, cfg.fast_weight_episodes)
                if cfg.fast_weight_episodes > 1 else
                FastWeightLinear(cfg.width, cfg.width, cfg.fast_weight_rank))
        else:
            self.fast_weight = None

    def forward(self, input_ids: Tensor, targets: Optional[Tensor] = None, reset_memory: bool = True,
                memory_write_signal: Optional[Tensor] = None, fast_weight_episode: int = 0,
                **_) -> Dict[str, Tensor]:
        b, t = input_ids.shape
        if t > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {t} exceeds max_seq_len={self.cfg.max_seq_len}")
        pos = torch.arange(t, device=input_ids.device)
        x = self.embedding(input_ids) + self.position_embeddings(pos)[None]
        for block in self.workspace:
            x = block(x)
        if self.controller_cue is not None:
            offset = self.cfg.controller_cue_offset
            shift = min(offset, t)
            cue_ids = input_ids.new_zeros((b, t))
            if shift < t:
                cue_ids[:, shift:] = input_ids[:, :-shift]
            controller_x = x + self.controller_cue(self.embedding(cue_ids))
        else:
            controller_x = x
        bank_states = []
        if self.cfg.associative_fast_path:
            for interval in self.cfg.recurrent_intervals:
                if interval == 1:
                    expanded = x
                else:
                    pooled = F.avg_pool1d(
                        x.transpose(1, 2), kernel_size=interval, stride=interval,
                        ceil_mode=True).transpose(1, 2)
                    expanded = pooled.repeat_interleave(interval, dim=1)[:, :t]
                bank_states.append(expanded)
        else:
            for bank, interval in zip(self.state_banks, self.cfg.recurrent_intervals):
                sampled, _ = bank(x[:, ::interval])
                expanded = sampled.repeat_interleave(interval, dim=1)[:, :t]
                bank_states.append(expanded)
        state_sequence = torch.cat(bank_states, dim=-1)
        final_states = torch.stack([states[:, -1] for states in bank_states], dim=1)
        if self.cfg.associative_fast_path and self.cfg.episodic_slots == 0:
            # Keep the three scheduled GRU horizons but omit the auxiliary
            # decoded-state attention read on the Phase-1 associative path.
            decoded_read = x.new_zeros((b, t, self.cfg.width))
        else:
            decoded_keys = self.decoded_state_keys(state_sequence).view(
                b, t, self.cfg.decoded_state_slots, self.cfg.width)
            decoded_values = self.decoded_state_values(state_sequence).view(
                b, t, self.cfg.decoded_state_slots, self.cfg.width)
            decoded_query = self.decoded_state_query(x).unsqueeze(2)
            decoded_attention = (decoded_query * decoded_keys).sum(-1) / max(self.cfg.width, 1) ** 0.5
            decoded_read = (decoded_attention.softmax(-1).unsqueeze(-1) * decoded_values).sum(2)
        outputs, pre_fast_inputs, actions, utilities, writes, occupancies = [], [], [], [], [], []
        episodic_reads, episodic_retrievals = [], []
        if reset_memory:
            self.episodic.reset()
            if self.fast_weight is not None:
                self.fast_weight.reset()
        if self.cfg.episodic_slots == 0:
            state_read = (x.new_zeros((b, t, self.cfg.width))
                          if self.cfg.associative_fast_path and self.cfg.local_window == 1
                          else self.state_projection(state_sequence))
            associative_read = x.new_zeros((b, t, self.cfg.width))
            associative_writes = x.new_zeros((b, t))
            associative_diagnostic = x.new_zeros((b, t))
            if self.associative is not None:
                associative_read, associative_writes, associative_diagnostic = self.associative(
                    self.embedding(input_ids))
            fused = x + state_read + decoded_read + self.cfg.associative_read_scale * associative_read
            if self.cfg.associative_fast_path:
                ctrl = {"action_logits": x.new_zeros((b, t, len(self.ACTIONS))),
                        "utility": x.new_zeros((b, t))}
            else:
                ctrl = self.controller(controller_x, state_sequence, x.new_zeros((b, t)))
            pre_fast = fused
            if self.fast_weight is not None:
                fused = (self.fast_weight(fused, fast_weight_episode)
                         if isinstance(self.fast_weight, EpisodeFastWeightBank)
                         else self.fast_weight(fused))
            logits = self.logits(fused)
            if self.associative is not None and self.cfg.associative_logit_scale:
                logits = logits + self.cfg.associative_logit_scale * self.logits(associative_read)
            result = {
                "logits": logits,
                "hidden": fused,
                "pre_fast_hidden": pre_fast,
                "episodic_read": x.new_zeros((b, t, self.cfg.width)),
                "episodic_retrieval": x.new_zeros((b, t)),
                "state_sequence": state_sequence,
                "state": final_states,
                "action_logits": ctrl["action_logits"],
                "utility": ctrl["utility"],
                "memory_writes": x.new_zeros((b, t)),
                "episodic_occupancy": x.new_zeros((b, t)),
                "associative_read": associative_read,
                "associative_writes": associative_writes,
                "associative_diagnostic": associative_diagnostic,
            }
            if targets is not None:
                result["ntp_loss"] = self.ntp_loss(result["logits"], targets)
            return result
        if self.soft_episodic is not None and self.fast_weight is None:
            state_read = self.state_projection(state_sequence)
            query = x + state_read + decoded_read
            preliminary = self.controller(controller_x + state_read, state_sequence, x.new_zeros((b, t)))
            write_signal = (preliminary["action_probs"][..., 4] * preliminary["utility"].sigmoid()
                            if memory_write_signal is None else memory_write_signal)
            # FUR-style causal key/value events arrive as key at t-1 and value
            # at t.  Keep separate streams so a later key can address the
            # stored value; ordinary sequence memory still defaults to query.
            token_keys = torch.cat((x.new_zeros((b, 1, self.cfg.width)),
                                    self.embedding(input_ids[:, :-1])), dim=1)
            token_values = self.embedding(input_ids)
            token_queries = self.embedding(input_ids)
            episodic_read, soft_writes, soft_occupancy = self.soft_episodic(
                query, write_signal, keys=token_keys, values=token_values, queries=token_queries)
            retrieval_diagnostic = episodic_read.pow(2).mean(-1).clamp_min(1e-8).sqrt()
            ctrl = self.controller(controller_x + state_read, state_sequence, retrieval_diagnostic)
            fused = query + self.cfg.episodic_read_scale * episodic_read
            logits = self.logits(fused)
            if self.cfg.episodic_logit_scale:
                confidence = (retrieval_diagnostic - 3.0).sigmoid().unsqueeze(-1)
                logits = logits + self.cfg.episodic_logit_scale * confidence * self.logits(episodic_read)
            result = {
                "logits": logits,
                "hidden": fused,
                "episodic_read": episodic_read,
                "episodic_retrieval": retrieval_diagnostic,
                "state_sequence": state_sequence,
                "state": final_states,
                "action_logits": ctrl["action_logits"],
                "utility": ctrl["utility"],
                "memory_writes": soft_writes,
                "episodic_occupancy": soft_occupancy,
            }
            if targets is not None:
                result["ntp_loss"] = self.ntp_loss(result["logits"], targets)
            return result
        token_keys = torch.cat((x.new_zeros((b, 1, self.cfg.width)),
                                self.embedding(input_ids[:, :-1])), dim=1)
        token_values = self.embedding(input_ids)
        token_queries = self.embedding(input_ids)
        for i in range(t):
            z = x[:, i]
            state = state_sequence[:, i]
            state_read = self.state_projection(state)
            query = z + state_read + decoded_read[:, i]
            episodic_read, retrieval = self.episodic.read(token_queries[:, i])
            ctrl = self.controller(controller_x[:, i], state, retrieval)
            episodic_reads.append(episodic_read)
            episodic_retrievals.append(retrieval)
            fused = query + self.cfg.episodic_read_scale * episodic_read
            if self.fast_weight is not None:
                pre_fast_inputs.append(fused)
                fused = (self.fast_weight(fused, fast_weight_episode)
                         if isinstance(self.fast_weight, EpisodeFastWeightBank)
                         else self.fast_weight(fused))
            outputs.append(fused)
            actions.append(ctrl["action_logits"])
            utilities.append(ctrl["utility"])
            if self.cfg.episodic_slots:
                # Soft utility gating during training; the store itself is bounded.
                write_score = (ctrl["action_probs"][:, 4] * ctrl["utility"].sigmoid()
                               if memory_write_signal is None else memory_write_signal[:, i])
                did_write = self.episodic.write(token_keys[:, i], token_values[:, i].detach(),
                                                write_score.detach(), threshold=0.05)
                writes.append(did_write)
                occupancies.append(self.episodic.occupancy().expand(b))
        hidden = torch.stack(outputs, dim=1)
        episodic_read = torch.stack(episodic_reads, dim=1)
        episodic_retrieval = torch.stack(episodic_retrievals, dim=1)
        logits = self.logits(hidden)
        if self.cfg.episodic_logit_scale:
            confidence = (episodic_retrieval - 3.0).sigmoid().unsqueeze(-1)
            logits = logits + self.cfg.episodic_logit_scale * confidence * self.logits(episodic_read)
        result = {
            "logits": logits,
            "hidden": hidden,
            "pre_fast_hidden": torch.stack(pre_fast_inputs, dim=1) if pre_fast_inputs else hidden,
            "episodic_read": episodic_read,
            "episodic_retrieval": episodic_retrieval,
            "state_sequence": state_sequence,
            "state": final_states,
            "action_logits": torch.stack(actions, dim=1),
            "utility": torch.stack(utilities, dim=1),
            "memory_writes": torch.stack(writes, dim=1) if writes else x.new_zeros((b, t)),
            "episodic_occupancy": torch.stack(occupancies, dim=1) if occupancies else x.new_zeros((b, t)),
        }
        if targets is not None:
            result["ntp_loss"] = self.ntp_loss(result["logits"], targets)
        return result

    def adapt_fast_weight_episode(self, input_ids: Tensor, target_ids: Tensor,
                                  steps: int = 4, lr: float = 1e-2,
                                  reset_episode: bool = True, episode_id: int = 0) -> float:
        """Adapt episode-local factors against the actual next-token objective.

        The backbone and slow language-model parameters remain fixed.  Only the
        non-persistent low-rank episode factors receive updates, and the
        adaptation objective is the same cross-entropy used for evaluation.
        """
        if self.fast_weight is None:
            raise RuntimeError("fast_weight_rank must be positive for episode adaptation")
        if input_ids.shape != target_ids.shape:
            raise ValueError("input and target episode shapes must match")
        result = self(input_ids, reset_memory=reset_episode)
        pre_fast = result["pre_fast_hidden"].detach().reshape(-1, self.cfg.width)
        flat_targets = target_ids.reshape(-1)
        bank = isinstance(self.fast_weight, EpisodeFastWeightBank)
        if bank:
            episode_id = self.fast_weight._check_episode(episode_id)
            down = self.fast_weight.episode_down[episode_id].detach().clone().requires_grad_(True)
            up = self.fast_weight.episode_up[episode_id].detach().clone().requires_grad_(True)
            base_down, base_up = self.fast_weight.down.detach(), self.fast_weight.up.detach()
            base_layer = self.fast_weight.base
        else:
            down = self.fast_weight.episode_down.detach().clone().requires_grad_(True)
            up = self.fast_weight.episode_up.detach().clone().requires_grad_(True)
            base_down, base_up = self.fast_weight.down.detach(), self.fast_weight.up.detach()
            base_layer = self.fast_weight.base
        for _ in range(steps):
            weight_delta = (base_up + up) @ (base_down + down)
            hidden = base_layer(pre_fast.detach())
            hidden = hidden + pre_fast @ weight_delta.t()
            logits = self.logits(hidden)
            loss = F.cross_entropy(logits, flat_targets)
            grad_down, grad_up = torch.autograd.grad(loss, (down, up), allow_unused=False)
            down = (down - lr * grad_down).detach().requires_grad_(True)
            up = (up - lr * grad_up).detach().requires_grad_(True)
        with torch.no_grad():
            if bank:
                self.fast_weight.episode_down[episode_id].copy_(down.detach())
                self.fast_weight.episode_up[episode_id].copy_(up.detach())
            else:
                self.fast_weight.episode_down.copy_(down.detach())
                self.fast_weight.episode_up.copy_(up.detach())
        with torch.no_grad():
            adapted = self(input_ids, target_ids, reset_memory=False,
                           fast_weight_episode=episode_id)
            return float(adapted["ntp_loss"])


def build_model(name: str, cfg: ModelConfig) -> nn.Module:
    models = {
        "transformer": CausalTransformerLM,
        "sliding": SlidingWindowTransformerLM,
        "recurrent": GatedRecurrentLM,
        "selective": SelectiveRecurrentLM,
        "hybrid": UtilityGatedMemoryLM,
    }
    if name not in models:
        raise ValueError(f"unknown model {name!r}; choose from {', '.join(models)}")
    return models[name](cfg)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
