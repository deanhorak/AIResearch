"""Synthetic benchmark separating surprise, utility, delay, and compressibility."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List
import random


@dataclass(frozen=True)
class Event:
    key: int
    value: int
    position: int
    event_type: str
    surprise: float
    future_utility: float
    compressible: bool
    query_position: int | None = None
    corrected_value: int | None = None
    prediction_error: float = 0.0


@dataclass
class SequenceExample:
    tokens: List[int]
    events: List[Event]
    queries: List[tuple[int, int, int]]


class FutureUtilityRecall:
    """Generator for the plan's A/B/C/D quadrants and stress conditions."""

    def __init__(self, vocab_size: int = 8192, sequence_length: int = 4096, seed: int = 1,
                 profile: str = "balanced", random_layout: bool = False,
                 utility_cues: bool = True):
        if sequence_length < 64 or vocab_size < 64:
            raise ValueError("vocab_size and sequence_length are too small")
        if profile not in {"balanced", "surprise_flipped", "utility_flipped", "compressibility_flipped"}:
            raise ValueError(f"unknown utility profile: {profile}")
        self.vocab_size, self.sequence_length, self.rng = vocab_size, sequence_length, random.Random(seed)
        self.profile = profile
        self.random_layout = random_layout
        self.utility_cues = utility_cues

    def sample(self) -> SequenceExample:
        r, n = self.rng, self.sequence_length
        tokens = [r.randrange(16, self.vocab_size) for _ in range(n)]
        events: List[Event] = []
        queries: List[tuple[int, int, int]] = []
        key_pool = list(range(1, max(2, self.vocab_size // 3)))
        value_pool = list(range(max(3, self.vocab_size // 2), self.vocab_size))
        keys = r.sample(key_pool, 13)
        values = r.sample(value_pool, 13)
        # The four quadrants are deliberately mixed in one stream.
        specs = [("A", 0.95, 0.95, False), ("B", 0.95, 0.02, False), ("C", 0.08, 0.95, True), ("D", 0.08, 0.02, True)]
        if self.profile == "surprise_flipped":
            specs = [(kind, 1.0 - surprise, utility, compressible)
                     for kind, surprise, utility, compressible in specs]
        elif self.profile == "utility_flipped":
            specs = [("A", 0.95, 0.02, False), ("B", 0.95, 0.95, False),
                     ("C", 0.08, 0.02, True), ("D", 0.08, 0.95, True)]
        elif self.profile == "compressibility_flipped":
            specs = [(kind, surprise, utility, not compressible)
                     for kind, surprise, utility, compressible in specs]
        event_count = len(specs) * 3
        cue_enabled = self.utility_cues and n >= 96
        retraction_position = n // 3
        # Each event occupies [pos-3, pos] once causal cues are enabled.
        # Leave a gap around the explicit retraction pair as well, otherwise
        # a later marker can overwrite a correction token.
        def event_is_safe(position: int, chosen: List[int]) -> bool:
            event_span = set(range(position - 3, position + 1)) if cue_enabled else set(range(position - 1, position + 1))
            correction_span = set(range(retraction_position - 1, retraction_position + 3))
            return not event_span.intersection(correction_span) and all(
                abs(position - previous) >= (4 if cue_enabled else 3) for previous in chosen
            )

        event_stride = max(4 if cue_enabled else 3, (n // 4 - 6) // event_count)
        query_stride = max(1, (n // 2 - 4) // 14)
        if self.random_layout:
            candidates = list(range(4, max(5, n // 2 - 4)))
            event_positions = []
            if not cue_enabled:
                # Preserve the compact short-sequence fixture used by the
                # legacy policy tests; there is not enough prefix room for
                # twelve four-token events plus their causal cues.
                event_positions = [4 + i * event_stride for i in range(event_count)]
            else:
                # Greedy random placement can paint itself into a corner even
                # when a valid layout exists, so retry before using a safe
                # deterministic fallback.
                for _ in range(100):
                    trial = []
                    shuffled = candidates[:]
                    r.shuffle(shuffled)
                    for candidate in shuffled:
                        if event_is_safe(candidate, trial):
                            trial.append(candidate)
                            if len(trial) == event_count:
                                break
                    if len(trial) == event_count:
                        event_positions = trial
                        break
                if not event_positions:
                    for candidate in candidates:
                        if event_is_safe(candidate, event_positions):
                            event_positions.append(candidate)
                        if len(event_positions) == event_count:
                            break
            event_positions.sort()
            if cue_enabled and len(event_positions) != event_count:
                raise ValueError("random event layout cannot fit utility cues")
            query_positions = sorted(r.sample(range(n // 2, n - 2), 14))
        else:
            if cue_enabled:
                event_positions = []
                for candidate in range(4, max(5, n // 2 - 4), event_stride):
                    if event_is_safe(candidate, event_positions):
                        event_positions.append(candidate)
                    if len(event_positions) == event_count:
                        break
                if len(event_positions) != event_count:
                    raise ValueError("event layout cannot fit utility cues")
            else:
                event_positions = [4 + i * event_stride for i in range(event_count)]
            query_positions = [n // 2 + i * query_stride for i in range(14)]
        for i, (kind, surprise, utility, compressible) in enumerate(specs * 3):
            pos = event_positions[i]
            qpos = query_positions[i]
            key, value = keys[i], values[i]
            # The event always stores the actual value. Surprise is metadata
            # for controller-policy evaluation; replacing the value here
            # would make the later recall target impossible to infer.
            tokens[pos] = value
            tokens[pos - 1] = key
            if cue_enabled:
                # These are causal context features, not future utility: the
                # profile determines the observable event presentation before
                # the controller acts.  They make utility-shift generalization
                # learnable without exposing event annotations directly.
                kind_id = {"A": 0, "B": 1, "C": 2, "D": 3}[kind]
                tokens[pos - 3] = 4 + kind_id
                tokens[pos - 2] = 8 + int(utility > 0.5) + 2 * int(compressible)
            # Query is key followed by the expected value. Corrected facts query the new value.
            tokens[qpos], tokens[qpos + 1] = key, value
            queries.append((qpos, key, value))
            # This causal innovation annotation is intentionally independent
            # of the profile's surprise field, so the benchmark can separate
            # latent prediction error from token surprise under shifts.
            prediction_error = 0.92 if not compressible else 0.12
            events.append(Event(key, value, pos, kind, surprise, utility,
                                compressible, qpos, None, prediction_error))
        # One explicit retraction/supersession pair.
        pos, qpos, key = n // 3, query_positions[-1], keys[-1]
        old, new = values[-1], values[-2]
        tokens[pos - 1], tokens[pos] = key, old
        tokens[pos + 1], tokens[pos + 2] = key, new
        tokens[qpos], tokens[qpos + 1] = key, new
        events.append(Event(key, old, pos, "retraction", 0.5, 1.0, False, qpos, new, 0.5))
        events.append(Event(key, new, pos + 1, "supersession", 0.5, 1.0, False, qpos, None, 0.5))
        queries.append((qpos, key, new))
        return SequenceExample(tokens, events, sorted(queries))


def _policy_score(event: Event, policy: str, rng: random.Random) -> float:
    """Return a causal, non-future-utility score for a policy."""
    if policy == "oracle":
        return event.future_utility
    if policy == "surprise":
        return event.surprise
    if policy == "prediction_error":
        return event.prediction_error
    if policy == "compressibility":
        return 1.0 - float(event.compressible)
    if policy == "attention":
        # Attention-style proxy: salient, non-compressible items receive more
        # mass. It uses only annotations available at the write boundary.
        return event.surprise * (1.0 - float(event.compressible))
    if policy == "influence":
        # Influence-style proxy: combine novelty and non-compressibility. The
        # benchmark does not expose gradients, so this is deliberately named
        # a proxy and is never treated as a learned influence score.
        return 0.5 * event.surprise + 0.5 * (1.0 - float(event.compressible))
    if policy == "random":
        return rng.random()
    if policy == "fifo":
        return -event.position
    if policy == "lru":
        return event.position
    raise ValueError(f"unknown policy {policy}")


def _replacement(events: List[Event], capacity: int, policy: str, rng: random.Random) -> tuple[set[int], int]:
    selected: List[tuple[Event, float]] = []
    writes = 0
    for event in events:
        score = _policy_score(event, policy, rng)
        if len(selected) < capacity:
            selected.append((event, score)); writes += 1
        elif score > min((x[1] for x in selected), default=-1e9):
            victim = min(range(len(selected)), key=lambda j: selected[j][1])
            selected[victim] = (event, score); writes += 1
    return {e.key for e, _ in selected}, writes


def evaluate_policy(example: SequenceExample, capacity: int, policy: str, seed: int = 1) -> Dict[str, float]:
    retained, writes = _replacement(example.events, capacity, policy, random.Random(seed))
    answered = sum(key in retained for _, key, _ in example.queries)
    # A query is counted once even when a key appears in a supersession pair.
    utility = sum(e.future_utility for e in example.events if e.key in retained)
    total_utility = sum(e.future_utility for e in example.events)
    useful_keys = {e.key for e in example.events if e.future_utility > 0.5}
    useful_retained = len(useful_keys & retained)
    useful_total = len(useful_keys)
    return {
        "recall": answered / max(len(example.queries), 1),
        "utility_recall": utility / max(total_utility, 1e-9),
        "write_count": float(writes),
        "write_precision": useful_retained / max(len(retained), 1),
        "utility_efficiency": utility / max(writes, 1),
        "useful_event_recall": useful_retained / max(useful_total, 1),
    }


def evaluate_online_policy(example: SequenceExample, capacity: int, policy: str, seed: int = 1) -> Dict[str, float]:
    """Causal policy evaluation: only records before each query are visible."""
    rng = random.Random(seed)
    correct = useful_correct = useful_total = 0
    for query_position, key, target in example.queries:
        available = [event for event in example.events if event.position < query_position]
        scored = []
        for event in available:
            score = _policy_score(event, policy, rng)
            scored.append((score, event))
        retained = sorted(scored, key=lambda x: x[0], reverse=True)[:capacity]
        records = {event.key: event for _, event in retained}
        hit = records.get(key)
        if hit is not None and (hit.value == target or hit.corrected_value == target):
            correct += 1
        useful = next((event.future_utility > 0.5 for event in available if event.key == key), False)
        useful_total += int(useful)
        useful_correct += int(useful and hit is not None and (hit.value == target or hit.corrected_value == target))
    return {"online_recall": correct / max(len(example.queries), 1),
            "online_useful_recall": useful_correct / max(useful_total, 1),
            "queries": float(len(example.queries))}


def run_policy_suite(examples: Iterable[SequenceExample], capacity: int = 4, seed: int = 1) -> Dict[str, Dict[str, float]]:
    policies = ("oracle", "fifo", "lru", "random", "surprise", "prediction_error", "compressibility",
                "attention", "influence")
    rows: Dict[str, Dict[str, float]] = {}
    examples = list(examples)
    for policy in policies:
        metrics = [evaluate_policy(x, capacity, policy, seed + i) for i, x in enumerate(examples)]
        rows[policy] = {k: sum(m[k] for m in metrics) / max(len(metrics), 1) for k in metrics[0]}
        online = [evaluate_online_policy(x, capacity, policy, seed + i) for i, x in enumerate(examples)]
        rows[policy].update({k: sum(m[k] for m in online) / max(len(online), 1) for k in online[0]})
    return rows
