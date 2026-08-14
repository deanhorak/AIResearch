"""Synthetic tasks used to exercise the memory mechanisms before natural corpora."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Dict, List, Tuple

import torch
from torch import Tensor

from .benchmarks.future_utility_recall import FutureUtilityRecall, SequenceExample


@dataclass
class ControllerBatch:
    tokens: Tensor
    action_targets: Tensor
    utility_targets: Tensor


def controller_labels(example: SequenceExample, action_count: int = 6,
                      exact_all_useful: bool = False) -> Tuple[List[int], List[float]]:
    """Convert hindsight utility annotations into Phase-3 routing labels."""
    actions = [0] * len(example.tokens)
    utilities = [0.0] * len(example.tokens)
    for event in example.events:
        if exact_all_useful and event.future_utility > 0.5:
            action = 4
        elif event.event_type in {"A", "retraction", "supersession"}:
            action = 4  # exact episodic slot
        elif event.event_type == "C":
            action = 2  # compressed medium/semantic state
        else:
            action = 0  # discard
        if action >= action_count:
            raise ValueError("action label exceeds controller action count")
        actions[event.position] = action
        utilities[event.position] = event.future_utility
    return actions, utilities


def make_controller_batch(generator: FutureUtilityRecall, batch_size: int, device: str = "cpu",
                          exact_all_useful: bool = False) -> ControllerBatch:
    examples = [generator.sample() for _ in range(batch_size)]
    action_rows, utility_rows = zip(*(controller_labels(x, exact_all_useful=exact_all_useful) for x in examples))
    tokens = torch.tensor([x.tokens for x in examples], dtype=torch.long, device=device)
    actions = torch.tensor(action_rows, dtype=torch.long, device=device)
    utilities = torch.tensor(utility_rows, dtype=torch.float32, device=device)
    return ControllerBatch(tokens, actions, utilities)


def evaluate_controller_predictions(model, generator: FutureUtilityRecall, examples: int = 16,
                                    device: str = "cpu", exact_all_useful: bool = False) -> Dict[str, float]:
    """Evaluate routing only at annotated event positions on held-out streams."""
    model.eval()
    useful_total = useful_retained = retained = useful_writes = 0
    correct = total = 0
    with torch.no_grad():
        for _ in range(examples):
            example = generator.sample()
            # Use the generated example itself so event annotations and tokens
            # remain aligned; avoid reconstructing labels from a new sample.
            tokens = torch.tensor([example.tokens], dtype=torch.long, device=device)
            actions, utilities = controller_labels(example, exact_all_useful=exact_all_useful)
            output = model(tokens, reset_memory=True)
            predictions = output["action_logits"][0].argmax(-1)
            for event in example.events:
                action = int(predictions[event.position])
                keep = action != 0
                useful = event.future_utility > 0.5
                retained += int(keep)
                useful_total += int(useful)
                useful_retained += int(useful and keep)
                useful_writes += int(useful and keep)
                correct += int(action == actions[event.position])
                total += 1
    return {"event_action_accuracy": correct / max(total, 1),
            "useful_event_recall": useful_retained / max(useful_total, 1),
            "write_precision": useful_writes / max(retained, 1),
            "predicted_write_rate": retained / max(total, 1),
            "examples": float(examples)}


@dataclass
class RuleEpisode:
    """A continual stream with a temporary mapping and explicit correction."""
    inputs: Tensor
    targets: Tensor
    episode_id: int
    corrected: bool


def make_rule_episode(width: int = 8, samples: int = 16, episode_id: int = 0,
                      correction: bool = False, seed: int = 1) -> RuleEpisode:
    rng = torch.Generator().manual_seed(seed + episode_id)
    x = torch.randn(samples, width, generator=rng)
    rule = torch.randn(width, width, generator=rng)
    if correction:
        rule = -rule
    return RuleEpisode(x, x @ rule.t(), episode_id, correction)
