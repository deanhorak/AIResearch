"""Minimal training utilities for matched, repeatable mechanism experiments."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .config import TrainConfig, resolve_device
from .tasks import ControllerBatch, make_controller_batch
from .benchmarks.future_utility_recall import FutureUtilityRecall
from .data import TextStream


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_language_batch(batch_size: int, sequence_length: int, vocab_size: int, device: str) -> Tensor:
    """Deterministic-shape fallback data source used before real corpora are wired in."""
    return torch.randint(0, vocab_size, (batch_size, sequence_length), device=device)


@dataclass
class ObjectiveWeights:
    teacher: float = 0.0
    horizon: float = 0.0
    retrieval: float = 0.0
    budget: float = 0.0
    controller: float = 0.0


def objective(
    output: Dict[str, Tensor],
    targets: Tensor,
    weights: ObjectiveWeights = ObjectiveWeights(),
    action_targets: Optional[Tensor] = None,
    utility_targets: Optional[Tensor] = None,
    teacher_logits: Optional[Tensor] = None,
    future_states: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    """Compose NTP with optional plan objectives without hiding their costs."""
    terms: Dict[str, Tensor] = {"ntp": F.cross_entropy(output["logits"].reshape(-1, output["logits"].size(-1)), targets.reshape(-1))}
    if teacher_logits is not None and weights.teacher:
        terms["teacher"] = F.kl_div(output["logits"].log_softmax(-1), teacher_logits.detach().softmax(-1), reduction="batchmean")
    if future_states is not None and weights.horizon and "state" in output:
        terms["horizon"] = F.smooth_l1_loss(output["state"], future_states.detach())
    if "memory_writes" in output and weights.budget:
        terms["budget"] = output["memory_writes"].mean()
    if action_targets is not None and weights.controller and "action_logits" in output:
        terms["controller"] = F.cross_entropy(output["action_logits"].reshape(-1, output["action_logits"].size(-1)), action_targets.reshape(-1))
    if utility_targets is not None and weights.controller and "utility" in output:
        terms["utility"] = F.smooth_l1_loss(output["utility"], utility_targets)
    total = terms["ntp"]
    total = total + weights.teacher * terms.get("teacher", total.new_zeros(()))
    total = total + weights.horizon * terms.get("horizon", total.new_zeros(()))
    total = total + weights.budget * terms.get("budget", total.new_zeros(()))
    total = total + weights.controller * (terms.get("controller", total.new_zeros(())) + terms.get("utility", total.new_zeros(())))
    terms["total"] = total
    return terms


def train_probe(model: nn.Module, vocab_size: int, config: TrainConfig, steps: Optional[int] = None) -> Dict[str, float]:
    """Run a small smoke training loop, suitable for Gate G0 plumbing checks."""
    set_seed(config.seed)
    device = resolve_device(config.device)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    count = steps if steps is not None else config.steps
    first = last = 0.0
    for step in range(count):
        tokens = random_language_batch(config.batch_size, config.sequence_length, vocab_size, device)
        output = model(tokens[:, :-1], tokens[:, 1:])
        loss = output["ntp_loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        first = value if step == 0 else first
        last = value
    return {"initial_loss": first, "final_loss": last, "steps": float(count)}


def train_controller_probe(model: nn.Module, generator: FutureUtilityRecall, batch_size: int = 2,
                           steps: int = 10, learning_rate: float = 3e-4, device: str = "cpu",
                           exact_all_useful: bool = False) -> Dict[str, float]:
    """Distill hindsight labels into the small utility controller on FUR."""
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    before = after = 0.0
    for step in range(steps):
        batch: ControllerBatch = make_controller_batch(generator, batch_size, device,
                                                       exact_all_useful=exact_all_useful)
        output = model(batch.tokens, reset_memory=True)
        terms = objective(output, batch.tokens, ObjectiveWeights(controller=1.0, budget=0.01),
                          action_targets=batch.action_targets, utility_targets=batch.utility_targets)
        # The language loss is intentionally not included in this isolated
        # controller-distillation experiment; otherwise a large vocabulary
        # loss overwhelms the hindsight routing signal. Joint training is a
        # separate Phase-3 ablation.
        # Utility annotations are nonzero for every event, including a
        # deliberately low-utility event whose action label is ``drop``.
        event_mask = batch.utility_targets > 0
        if event_mask.any():
            # The isolated controller probe is a write-boundary experiment:
            # non-event positions are not routing decisions.  Training on
            # every background token overwhelms the sparse event signal and
            # encourages a layout-specific all-drop solution.
            action_loss = F.cross_entropy(
                output["action_logits"][event_mask], batch.action_targets[event_mask])
            utility_loss = F.smooth_l1_loss(
                output["utility"][event_mask], batch.utility_targets[event_mask])
        else:
            action_loss = output["action_logits"].sum() * 0.0
            utility_loss = output["utility"].sum() * 0.0
        loss = action_loss + utility_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        predictions = output["action_logits"].argmax(-1)
        accuracy = float((predictions[event_mask] == batch.action_targets[event_mask]).float().mean().detach()) if event_mask.any() else 0.0
        before = accuracy if step == 0 else before
        after = accuracy
    return {"initial_action_accuracy": before, "final_action_accuracy": after, "steps": float(steps)}


def train_text_stream(model: nn.Module, stream: TextStream, config: TrainConfig,
                      steps: Optional[int] = None) -> Dict[str, float]:
    """Train/evaluate a model on a local token stream with fixed token budgets."""
    device = resolve_device(config.device)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    iterator = iter(stream.batches(config.batch_size, device))
    count = steps if steps is not None else config.steps
    first = last = 0.0
    seen_tokens = 0
    for step in range(count):
        try:
            tokens = next(iterator)
        except StopIteration:
            iterator = iter(stream.batches(config.batch_size, device))
            tokens = next(iterator)
        output = model(tokens[:, :-1], tokens[:, 1:])
        optimizer.zero_grad(set_to_none=True)
        output["ntp_loss"].backward()
        optimizer.step()
        value = float(output["ntp_loss"].detach())
        first = value if step == 0 else first
        last = value
        seen_tokens += tokens.numel()
    return {"initial_loss": first, "final_loss": last, "steps": float(count), "tokens": float(seen_tokens)}


def train_teacher_student(teacher: nn.Module, student: nn.Module, vocab_size: int,
                          sequence_length: int = 128, batch_size: int = 4, steps: int = 20,
                          teacher_weight: float = 1.0, hidden_weight: float = 0.25,
                          learning_rate: float = 3e-4, device: str = "cpu") -> Dict[str, float]:
    """Distill full-history teacher predictive states into a bounded student."""
    teacher.to(device).eval()
    student.to(device).train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate)
    first = last = 0.0
    for step in range(steps):
        tokens = random_language_batch(batch_size, sequence_length, vocab_size, device)
        with torch.no_grad():
            teacher_output = teacher(tokens[:, :-1])
        student_output = student(tokens[:, :-1], tokens[:, 1:])
        kl = F.kl_div(student_output["logits"].log_softmax(-1),
                      teacher_output["logits"].softmax(-1), reduction="batchmean")
        hidden = F.smooth_l1_loss(student_output["hidden"], teacher_output["hidden"].detach())
        loss = student_output["ntp_loss"] + teacher_weight * kl + hidden_weight * hidden
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        first = value if step == 0 else first
        last = value
    return {"initial_loss": first, "final_loss": last, "steps": float(steps)}


def train_text_teacher_student(teacher: nn.Module, student: nn.Module,
                               stream: TextStream, config: TrainConfig,
                               steps: Optional[int] = None,
                               teacher_weight: float = 0.5,
                               hidden_weight: float = 0.25) -> Dict[str, float]:
    """Distill full-history teacher states into a bounded student on real text.

    Unlike ``train_teacher_student``, this consumes the same fixed-token local
    corpus stream used by the matched language-model suite.  The teacher is
    frozen; the student receives ordinary NTP loss plus teacher predictive
    distribution and hidden-state discrepancies.
    """
    device = resolve_device(config.device)
    teacher.to(device).eval()
    student.to(device).train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
    iterator = iter(stream.batches(config.batch_size, device))
    count = steps if steps is not None else config.steps
    first = last = 0.0
    for step in range(count):
        try:
            tokens = next(iterator)
        except StopIteration:
            iterator = iter(stream.batches(config.batch_size, device))
            tokens = next(iterator)
        with torch.no_grad():
            teacher_output = teacher(tokens[:, :-1])
        student_output = student(tokens[:, :-1], tokens[:, 1:], reset_memory=True)
        distill_kl = F.kl_div(
            student_output["logits"].log_softmax(-1),
            teacher_output["logits"].softmax(-1),
            reduction="none").sum(-1).mean()
        hidden = F.smooth_l1_loss(student_output["hidden"], teacher_output["hidden"].detach())
        loss = student_output["ntp_loss"] + teacher_weight * distill_kl + hidden_weight * hidden
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        value = float(loss.detach())
        first = value if step == 0 else first
        last = value
    return {"initial_loss": first, "final_loss": last, "steps": float(count)}


@torch.no_grad()
def evaluate_text_stream(model: nn.Module, stream: TextStream, batches: int = 1,
                         device: str = "cpu") -> Dict[str, float]:
    model.to(device).eval()
    losses = []
    iterator = iter(stream.batches(1, device))
    for _ in range(batches):
        try:
            tokens = next(iterator)
        except StopIteration:
            break
        losses.append(float(model(tokens[:, :-1], tokens[:, 1:])["ntp_loss"]))
    mean = sum(losses) / max(len(losses), 1)
    return {"loss": mean, "perplexity": float(torch.exp(torch.tensor(mean))), "batches": float(len(losses))}


def train_corpus_suite(path: str, model_names: tuple[str, ...] = ("transformer", "sliding", "recurrent", "hybrid"),
                       vocab_size: int = 8192, width: int = 256, layers: int = 6,
                       sequence_length: int = 128, batch_size: int = 2, steps: int = 10,
                       eval_batches: int = 1, device: str = "auto") -> Dict[str, object]:
    """Run matched baseline training/evaluation on one local text corpus."""
    from .calibration import calibrate_configs, budget_report
    from .measurement import measure_model
    from .models import build_model, parameter_count
    from .data import Vocabulary, TextStream
    from .config import ModelConfig
    from pathlib import Path
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    vocabulary = Vocabulary.build([text], vocab_size)
    device = resolve_device(device)
    base = ModelConfig(vocab_size=len(vocabulary.id_to_token), width=width, layers=layers,
                       heads=4, ff_width=width * 4, local_window=min(128, sequence_length),
                       max_seq_len=max(sequence_length, 128))
    configs, counts = calibrate_configs(base, model_names)
    rows = {}
    for name in model_names:
        model = build_model(name, configs[name]).to(device)
        stream = TextStream(path, vocabulary, sequence_length)
        train = train_text_stream(model, stream, TrainConfig(batch_size=batch_size,
            sequence_length=sequence_length, steps=steps, mixed_precision=False, device=device), steps)
        evaluation = evaluate_text_stream(model, stream, eval_batches, device=device)
        sample = next(iter(stream.batches(1, device)))
        measurement = measure_model(model, sample, warmup=1, repeats=3)
        rows[name] = {"parameters": parameter_count(model),
                      "parameter_ratio": counts[name] / counts["transformer"],
                      "train": train, "evaluation": evaluation,
                      "measurement": measurement, "device": device}
    return {"path": str(path), "vocabulary": len(vocabulary.id_to_token),
            "target_parameters": counts["transformer"], "parameter_ratios": budget_report(counts),
            "models": rows, "device": device}
