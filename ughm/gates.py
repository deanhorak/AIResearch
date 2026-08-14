"""Frozen, machine-readable continuation checks from the research plan."""

from __future__ import annotations

from typing import Mapping


def gate_g0(parameter_ratios: Mapping[str, float], latency_relative_range: float, seeds: int) -> dict:
    """Gate G0: trustworthy matched measurement foundation."""
    checks = {
        "parameter_match": max(abs(v - 1.0) for v in parameter_ratios.values()) <= 0.02,
        "latency_repeatability": latency_relative_range <= 0.05,
        "three_seed_variance_probe": seeds >= 3,
    }
    return {"checks": checks, "passed": all(checks.values())}


def gate_g1(mqar_ratio: float, loss_ratio: float, memory_reduction: float, latency_penalty: float) -> dict:
    checks = {
        "long_context_score": mqar_ratio >= 0.90,
        "next_token_loss": loss_ratio <= 1.05,
        "persistent_memory": memory_reduction >= 0.50,
        "batch_one_latency": latency_penalty <= 0.15,
    }
    return {"checks": checks, "passed": all(checks.values())}


def gate_g2(oracle_advantage_points: float, write_reduction: float) -> dict:
    checks = {"oracle_headroom_by_recall": oracle_advantage_points >= 15.0,
              "or_oracle_headroom_by_writes": write_reduction >= 0.35}
    return {"checks": checks, "passed": any(checks.values())}


def gate_g3(oracle_advantage_recovered: float, heuristic_advantage_points: float,
            write_reduction: float, language_loss_ratio: float, always_write: bool, never_write: bool) -> dict:
    checks = {
        "oracle_recovery": oracle_advantage_recovered >= 0.70,
        "heuristic_recall_or_writes": heuristic_advantage_points >= 10.0 or write_reduction >= 0.30,
        "ordinary_language_loss": language_loss_ratio <= 1.03,
        "noncollapsed_policy": not always_write and not never_write,
    }
    return {"checks": checks, "passed": all(checks.values())}


def gate_g4(active_block_reduction: float, latency_reduction: float, loss_ratio: float, rare_event_loss: float) -> dict:
    checks = {"active_blocks": active_block_reduction >= 0.25,
              "physical_latency_or_energy": latency_reduction >= 0.15,
              "language_loss": loss_ratio <= 1.01,
              "rare_events": rare_event_loss <= 0.0}
    return {"checks": checks, "passed": all(checks.values())}


def gate_g5(adaptation_gain: float, forgetting: float, correction_replaces: bool,
            reset_removes_behavior: bool, latency_overhead: float) -> dict:
    checks = {"post_shift_adaptation": adaptation_gain >= 0.15,
              "forgetting": forgetting <= 0.03,
              "correction": correction_replaces,
              "reset": reset_removes_behavior,
              "latency": latency_overhead <= 0.25}
    return {"checks": checks, "passed": all(checks.values())}


def gate_g6(exact_match_gain_points: float, distractor_robust: bool,
            memory_ratio: float, parser_free: bool) -> dict:
    checks = {"extrapolation_gain": exact_match_gain_points >= 20.0,
              "distractors": distractor_robust,
              "memory": memory_ratio <= 1.0,
              "parser_free": parser_free}
    return {"checks": checks, "passed": all(checks.values())}


def gate_g7(pareto_dimensions: int, seeds: int, scaling_stable: bool,
            dominant_baselines: int = 0) -> dict:
    checks = {"pareto_dominance": pareto_dimensions >= 3,
              "two_baselines": dominant_baselines >= 2,
              "three_seeds": seeds >= 3,
              "scaling_stability": scaling_stable}
    return {"checks": checks, "passed": all(checks.values())}


def gate_g8(numerically_matched: bool, speedup: float, capability_loss: float, profiled: bool) -> dict:
    checks = {"numerical_match": numerically_matched, "batch_one_speedup": speedup >= 1.3,
              "capability": capability_loss <= 0.0, "profiled": profiled}
    return {"checks": checks, "passed": all(checks.values())}
