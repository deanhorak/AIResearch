"""GPU-backed mechanism experiments on randomized Future Utility Recall."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .benchmarks.future_utility_recall import FutureUtilityRecall, SequenceExample
from .calibration import calibrate_configs
from .config import ModelConfig, resolve_device
from .measurement import measure_model, persistent_memory_bytes
from .models import build_model, parameter_count
from .training import set_seed, train_controller_probe
from .gates import gate_g7


@dataclass
class FURRunConfig:
    vocab_size: int = 512
    train_length: int = 128
    eval_lengths: Tuple[int, ...] = (128, 256, 512)
    width: int = 64
    layers: int = 2
    heads: int = 4
    ff_width: int = 256
    local_window: int = 32
    episodic_slots: int = 16
    batch_size: int = 8
    steps: int = 100
    eval_examples: int = 32
    query_weight: float = 4.0
    ntp_weight: float = 0.25
    hindsight_write_weight: float = 0.0
    retrieval_weight: float = 0.0
    controller_weight: float = 0.0
    horizon_weight: float = 0.0
    oracle_memory_eval: bool = False
    controller_train_length: int | None = None
    hard_episodic: bool = False
    exact_all_useful: bool = False
    learning_rate: float = 3e-4
    seed: int = 1
    device: str = "auto"


def _batch(examples: List[SequenceExample], device: str) -> Tuple[Tensor, Tensor, Tensor]:
    tokens = torch.tensor([e.tokens for e in examples], dtype=torch.long, device=device)
    positions = torch.tensor([[q[0] for q in e.queries] for e in examples], dtype=torch.long, device=device)
    values = torch.tensor([[q[2] for q in e.queries] for e in examples], dtype=torch.long, device=device)
    return tokens, positions, values


def _hindsight_write_targets(examples: List[SequenceExample], device: str) -> Tensor:
    """Mark useful event values, the causal positions where key/value writes occur."""
    targets = torch.zeros((len(examples), len(examples[0].tokens)), dtype=torch.float32, device=device)
    for row, example in enumerate(examples):
        for event in example.events:
            if event.future_utility > 0.5 and event.position < targets.size(1):
                targets[row, event.position] = 1.0
    return targets


def _hindsight_utility_targets(examples: List[SequenceExample], device: str) -> Tensor:
    targets = torch.zeros((len(examples), len(examples[0].tokens)), dtype=torch.float32, device=device)
    for row, example in enumerate(examples):
        for event in example.events:
            if event.position < targets.size(1):
                targets[row, event.position] = float(event.future_utility)
    return targets


@torch.no_grad()
def evaluate_fur(model: nn.Module, examples: Iterable[SequenceExample], device: str,
                 oracle_writes: bool = False) -> Dict[str, float]:
    model.eval()
    total, correct, query_loss = 0, 0, 0.0
    read_correct, useful_read_correct = 0, 0
    useful_total, useful_correct = 0, 0
    class_total: Dict[str, int] = {}
    class_correct: Dict[str, int] = {}
    examples = list(examples)
    for example in examples:
        tokens, positions, values = _batch([example], device)
        write_signal = None
        if oracle_writes:
            write_signal = torch.zeros_like(tokens, dtype=torch.float32)
            for event in example.events:
                if event.future_utility > 0.5 and event.position < write_signal.size(1):
                    write_signal[0, event.position] = 1.0
        output = model(tokens[:, :-1], reset_memory=True,
                       memory_write_signal=write_signal[:, :-1] if write_signal is not None else None)
        logits = output["logits"][0, positions[0]]
        predictions = logits.argmax(-1)
        if "episodic_read" in output:
            read_logits = output["episodic_read"][0, positions[0]] @ model.embedding.weight.detach().t()
            read_predictions = read_logits.argmax(-1)
        else:
            read_predictions = values[0].new_full(values[0].shape, -1)
        correct += int((predictions == values[0]).sum())
        read_correct += int((read_predictions == values[0]).sum())
        total += values.numel()
        query_loss += float(F.cross_entropy(logits, values[0]))
        event_at = {e.query_position: e.event_type for e in example.events if e.query_position is not None}
        for position, prediction, target in zip(positions[0].tolist(), predictions.tolist(), values[0].tolist()):
            kind = event_at.get(position, "unknown")
            class_total[kind] = class_total.get(kind, 0) + 1
            class_correct[kind] = class_correct.get(kind, 0) + int(prediction == target)
        for (query_position, key, _), prediction, read_prediction, target in zip(
                example.queries, predictions.tolist(), read_predictions.tolist(), values[0].tolist()):
            useful = any(e.key == key and e.future_utility > 0.5 and e.position < query_position
                         for e in example.events)
            useful_total += int(useful)
            useful_correct += int(useful and prediction == target)
            useful_read_correct += int(useful and read_prediction == target)
    result = {"recall": correct / max(total, 1), "query_loss": query_loss / max(len(examples), 1),
              "useful_recall": useful_correct / max(useful_total, 1),
              "memory_read_recall": read_correct / max(total, 1),
              "memory_read_useful_recall": useful_read_correct / max(useful_total, 1),
              "useful_queries": float(useful_total), "queries": float(total)}
    if "memory_writes" in output:
        result["memory_write_rate"] = float(output["memory_writes"].mean())
        result["mean_memory_occupancy"] = float(output.get("episodic_occupancy", output["memory_writes"]).mean())
    for kind in sorted(class_total):
        result[f"recall_{kind}"] = class_correct[kind] / class_total[kind]
    return result


def train_fur_model(name: str, cfg: ModelConfig, run: FURRunConfig, device: str,
                    return_model: bool = False, controller_pretrain_steps: int = 0) -> Dict:
    set_seed(run.seed)
    model = build_model(name, cfg).to(device)
    generator = FutureUtilityRecall(run.vocab_size, run.train_length, run.seed)
    controller_result = None
    if controller_pretrain_steps:
        controller_generator = FutureUtilityRecall(
            run.vocab_size, run.controller_train_length or run.train_length, run.seed + 17)
        controller_result = train_controller_probe(
            model, controller_generator, batch_size=run.batch_size, steps=controller_pretrain_steps,
            learning_rate=1e-2, device=device, exact_all_useful=run.exact_all_useful)
    optimizer = torch.optim.AdamW(model.parameters(), lr=run.learning_rate)
    first = last = 0.0
    last_ntp = last_query = 0.0
    write_loss = retrieval_loss = controller_loss = horizon_loss = torch.tensor(0.0, device=device)
    model.train()
    for step in range(run.steps):
        examples = [generator.sample() for _ in range(run.batch_size)]
        tokens, positions, values = _batch(examples, device)
        output = model(tokens[:, :-1], tokens[:, 1:], reset_memory=True)
        ntp = output["ntp_loss"]
        batch_indices = torch.arange(tokens.size(0), device=device)[:, None]
        query_logits = output["logits"][batch_indices, positions]
        query_loss = F.cross_entropy(query_logits.reshape(-1, query_logits.size(-1)), values.reshape(-1))
        loss = run.ntp_weight * ntp + run.query_weight * query_loss
        write_loss = output["logits"].new_zeros(())
        if (run.hindsight_write_weight and "memory_writes" in output and
                output["memory_writes"].requires_grad):
            write_targets = _hindsight_write_targets(examples, device)[:, :-1]
            write_loss = F.binary_cross_entropy(output["memory_writes"].clamp(1e-6, 1.0 - 1e-6), write_targets)
            loss = loss + run.hindsight_write_weight * write_loss
        retrieval_loss = output["logits"].new_zeros(())
        if run.retrieval_weight and "episodic_read" in output and run.episodic_slots:
            retrieved = output["episodic_read"][batch_indices, positions]
            target_values = model.embedding(values).detach()
            retrieval_loss = F.smooth_l1_loss(retrieved, target_values)
            loss = loss + run.retrieval_weight * retrieval_loss
        controller_loss = output["logits"].new_zeros(())
        if run.controller_weight and "action_logits" in output:
            action_targets = (_hindsight_write_targets(examples, device)[:, :-1] * 4).long()
            controller_loss = F.cross_entropy(
                output["action_logits"].reshape(-1, output["action_logits"].size(-1)),
                action_targets.reshape(-1))
            utility_targets = _hindsight_utility_targets(examples, device)[:, :-1]
            controller_loss = controller_loss + F.smooth_l1_loss(
                output["utility"], utility_targets)
            loss = loss + run.controller_weight * controller_loss
        horizon_loss = output["logits"].new_zeros(())
        if run.horizon_weight and "state_sequence" in output:
            state_sequence = output["state_sequence"]
            horizon_terms = []
            token_count = state_sequence.size(1)
            offsets = (1, 8, 32)
            target_embeddings = model.embedding(tokens[:, :-1]).detach()
            for bank, offset in enumerate(offsets):
                if offset >= token_count:
                    continue
                predictions = state_sequence[:, :-offset, bank * model.cfg.width:(bank + 1) * model.cfg.width]
                targets_at_horizon = target_embeddings[:, offset:]
                horizon_terms.append(F.smooth_l1_loss(predictions, targets_at_horizon))
            if horizon_terms:
                horizon_loss = torch.stack(horizon_terms).mean()
                loss = loss + run.horizon_weight * horizon_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        value = float(loss.detach())
        first = value if step == 0 else first
        last = value
        last_ntp = float(ntp.detach())
        last_query = float(query_loss.detach())
    evaluations = {}
    for length in run.eval_lengths:
        evaluator = FutureUtilityRecall(run.vocab_size, length, run.seed + length)
        evaluations[str(length)] = evaluate_fur(model, [evaluator.sample() for _ in range(run.eval_examples)], device)
    oracle_evaluation = None
    if run.oracle_memory_eval and run.episodic_slots:
        oracle_length = max(run.eval_lengths)
        evaluator = FutureUtilityRecall(run.vocab_size, oracle_length, run.seed + oracle_length + 991)
        oracle_evaluation = evaluate_fur(
            model, [evaluator.sample() for _ in range(run.eval_examples)], device, oracle_writes=True)
    measurement_tokens = torch.randint(0, run.vocab_size, (1, min(run.train_length, 128)), device=device)
    measured = measure_model(model, measurement_tokens, warmup=2, repeats=5)
    result = {"model": name, "parameters": parameter_count(model),
            "persistent_parameter_bytes": persistent_memory_bytes(model),
            "initial_train_loss": first, "final_train_loss": last,
            "final_ntp_loss": last_ntp, "final_query_loss": last_query,
            "hindsight_write_loss": float(write_loss.detach()),
            "retrieval_loss": float(retrieval_loss.detach()),
            "controller_loss": float(controller_loss.detach()),
            "horizon_loss": float(horizon_loss.detach()),
            "evaluations": evaluations, "measurement": measured}
    if controller_result is not None:
        result["controller_pretrain"] = controller_result
    if oracle_evaluation is not None:
        result["oracle_evaluation"] = oracle_evaluation
    if return_model:
        result["trained_model"] = model
    return result


def run_fur_suite(run: FURRunConfig, names: Tuple[str, ...] = ("transformer", "sliding", "recurrent", "hybrid")) -> Dict:
    device = resolve_device(run.device)
    base = ModelConfig(vocab_size=run.vocab_size, width=run.width, layers=run.layers,
                       heads=run.heads, ff_width=run.ff_width, local_window=run.local_window,
                       recurrent_intervals=(1, 8, 64), episodic_slots=run.episodic_slots,
                       differentiable_episodic=not run.hard_episodic,
                       max_seq_len=max(run.eval_lengths))
    configs, counts = calibrate_configs(base, names)
    results = {name: train_fur_model(name, configs[name], run, device) for name in names}
    target_length = str(max(run.eval_lengths))
    pareto = {}
    for name in names:
        evaluation = results[name]["evaluations"][target_length]
        pareto[name] = {"capability": evaluation["recall"],
                        "persistent_bytes": float(results[name]["persistent_parameter_bytes"]),
                        "latency_ms": results[name]["measurement"]["latency_ms_mean"],
                        "memory_writes": evaluation.get("memory_write_rate", 0.0)}
    dominance = 0
    if "hybrid" in pareto:
        h = pareto["hybrid"]
        for name, row in pareto.items():
            if name == "hybrid":
                continue
            no_worse = h["capability"] >= row["capability"] and h["persistent_bytes"] <= row["persistent_bytes"] and h["latency_ms"] <= row["latency_ms"]
            strict = h["capability"] > row["capability"] or h["persistent_bytes"] < row["persistent_bytes"] or h["latency_ms"] < row["latency_ms"]
            dominance += int(no_worse and strict)
    pareto_dimensions = 0
    if "hybrid" in pareto:
        for name, row in pareto.items():
            if name == "hybrid":
                continue
            h = pareto["hybrid"]
            pareto_dimensions = max(pareto_dimensions, sum((h["capability"] >= row["capability"],
                                                             h["persistent_bytes"] <= row["persistent_bytes"],
                                                             h["latency_ms"] <= row["latency_ms"])))
    return {"device": device, "target_parameters": counts["transformer"],
            "parameter_ratios": {name: counts[name] / counts["transformer"] for name in names},
            "config": run.__dict__, "results": results,
            "pareto_context_length": int(target_length), "pareto": pareto,
            "hybrid_dominated_baselines": dominance,
            "gate_g7": gate_g7(pareto_dimensions, 1, False)}


def run_fur_multiseed(run: FURRunConfig, seeds: Iterable[int],
                      names: Tuple[str, ...] = ("transformer", "sliding", "recurrent", "hybrid")) -> Dict:
    """Run identical FUR budgets across seeds for variance/scaling evidence."""
    runs = []
    for seed in seeds:
        seeded = FURRunConfig(**{**run.__dict__, "seed": int(seed)})
        runs.append(run_fur_suite(seeded, names))
    summary = {name: {} for name in names}
    for name in names:
        for length in run.eval_lengths:
            key = str(length)
            recalls = [r["results"][name]["evaluations"][key]["recall"] for r in runs]
            summary[name][key] = {"mean_recall": sum(recalls) / len(recalls),
                                  "min_recall": min(recalls), "max_recall": max(recalls),
                                  "seed_count": len(recalls)}
    return {"seeds": list(seeds), "runs": runs, "summary": summary,
            "gate_g7": gate_g7(0, len(runs), False)}
