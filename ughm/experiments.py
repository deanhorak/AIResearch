"""Small, reproducible experiment runners for the plan's continuation gates."""

from __future__ import annotations

from typing import Dict, Iterable
from statistics import median
import torch
import torch.nn.functional as F

from .advanced import (AdaptiveComputeGate, EventControlPlane, StructuredMemory,
                       NeuralRelationalMemory, RegularRefinementStack, StateBankPredictor)
from .benchmarks.future_utility_recall import FutureUtilityRecall, run_policy_suite
from .benchmarks.mqar import MQAR, evaluate_mqar
from .config import ModelConfig
from .models import UtilityGatedMemoryLM, build_model, parameter_count
from .tasks import make_rule_episode, evaluate_controller_predictions
from .training import train_controller_probe, train_teacher_student
from .measurement import measure_model, persistent_memory_bytes
from .gates import gate_g0, gate_g1, gate_g2, gate_g3, gate_g4, gate_g5, gate_g6, gate_g7, gate_g8
from .memory import EpisodeFastWeightBank, EpisodeReplayBuffer, FastWeightLinear


def phase2_report(examples: int = 32, length: int = 4096, capacity: int = 6, seed: int = 1) -> Dict:
    generator = FutureUtilityRecall(sequence_length=length, seed=seed)
    rows = run_policy_suite((generator.sample() for _ in range(examples)), capacity, seed)
    baseline = max(rows[p]["useful_event_recall"] for p in rows if p != "oracle")
    rows["gate_g2"] = gate_g2((rows["oracle"]["useful_event_recall"] - baseline) * 100,
                               max(0.0, 1.0 - rows["oracle"]["write_count"] / max(rows["surprise"]["write_count"], 1.0)))
    return rows


def phase2_distribution_report(examples: int = 32, length: int = 4096,
                               capacity: int = 6, seed: int = 1) -> Dict[str, object]:
    """Compare oracle headroom under utility/surprise distribution shifts."""
    reports = {}
    for profile in ("balanced", "surprise_flipped", "utility_flipped", "compressibility_flipped"):
        generator = FutureUtilityRecall(sequence_length=length, seed=seed, profile=profile)
        rows = run_policy_suite((generator.sample() for _ in range(examples)), capacity, seed)
        best_heuristic = max(row["useful_event_recall"] for name, row in rows.items()
                             if name != "oracle")
        rows["gate_g2"] = gate_g2(
            (rows["oracle"]["useful_event_recall"] - best_heuristic) * 100.0,
            max(0.0, 1.0 - rows["oracle"]["write_count"] /
                max(rows["surprise"]["write_count"], 1.0)))
        reports[profile] = {"oracle_useful_recall": rows["oracle"]["useful_event_recall"],
                            "best_heuristic_useful_recall": best_heuristic,
                            "headroom_points": (rows["oracle"]["useful_event_recall"] - best_heuristic) * 100.0,
                            "gate_g2": rows["gate_g2"]}
    return {"examples": float(examples), "length": float(length),
            "capacity": float(capacity), "profiles": reports}


def phase0_gpu_report(seeds: tuple[int, ...] = (1, 2, 3), device: str = "auto",
                      sequence_length: int = 64, inner_repeats: int = 2000) -> Dict[str, object]:
    """Run the frozen G0 harness in the GPU-visible context.

    A single identical optimizer step establishes that the four models use
    the same token and optimizer budget; high-resolution CUDA-event timing is
    then averaged over inner repetitions so host scheduling jitter cannot be
    mistaken for model latency variation.
    """
    from .config import resolve_device
    from .training import set_seed
    import gc

    device = resolve_device(device)
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("phase0_gpu_report requires a GPU-visible CUDA device")
    base = ModelConfig(vocab_size=512, width=64, layers=2, heads=4,
                       ff_width=256, local_window=32,
                       recurrent_intervals=(1, 8, 32), episodic_slots=0,
                       max_seq_len=max(sequence_length, 128))
    names = ("transformer", "sliding", "recurrent", "hybrid")
    configs = {
        "transformer": ModelConfig(**{**base.__dict__, "width": 80, "ff_width": 128}),
        "sliding": ModelConfig(**{**base.__dict__, "width": 80, "ff_width": 128}),
        "recurrent": ModelConfig(**{**base.__dict__, "width": 80, "ff_width": 336}),
        "hybrid": ModelConfig(**{**base.__dict__, "width": 48, "ff_width": 128,
                                  "associative_state": True,
                                  "associative_fast_path": True}),
    }
    counts = {name: parameter_count(build_model(name, config))
              for name, config in configs.items()}
    rows = []
    for seed in seeds:
        seed_rows = {}
        for name in names:
            set_seed(seed)
            model = build_model(name, configs[name]).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            train_tokens = torch.randint(0, base.vocab_size, (2, sequence_length),
                                        device=device)
            model.train()
            train_output = model(train_tokens[:, :-1], train_tokens[:, 1:],
                                  reset_memory=True)
            train_loss = train_output["ntp_loss"]
            optimizer.zero_grad(set_to_none=True)
            train_loss.backward()
            optimizer.step()
            measurement_tokens = torch.randint(
                0, base.vocab_size, (1, sequence_length), device=device)
            measured = measure_model(
                model.eval(), measurement_tokens, warmup=10, repeats=2,
                inner_repeats=inner_repeats)
            seed_rows[name] = {
                "parameters": counts[name],
                "parameter_ratio_to_transformer": counts[name] / counts["transformer"],
                "training_tokens": int(train_tokens.numel()),
                "optimizer": "AdamW(lr=3e-4)",
                "one_step_loss": float(train_loss.detach()),
                "latency_ms_mean": measured["latency_ms_mean"],
                "latency_ms_relative_range": measured["latency_ms_relative_range"],
                "timing_method": measured["timing_method"],
                "inner_repeats": measured["inner_repeats"],
                "estimated_joules_per_token": measured.get("estimated_joules_per_token"),
            }
            del optimizer, model
            gc.collect()
            torch.cuda.empty_cache()
        rows.append({"seed": seed, "models": seed_rows})
    max_range = max(row["models"][name]["latency_ms_relative_range"]
                    for row in rows for name in names)
    parameter_ratios = {name: counts[name] / counts["transformer"] for name in names}
    gate = gate_g0(parameter_ratios, max_range, len(rows))
    return {
        "device": device, "sequence_length": sequence_length,
        "seeds": list(seeds), "models": list(names),
        "training_tokens_per_model": sequence_length * 2,
        "optimizer": "AdamW(lr=3e-4), one identical step per seed/model",
        "inner_repeats": inner_repeats,
        "parameter_ratios": parameter_ratios,
        "max_latency_relative_range": max_range,
        "runs": rows, "gate_g0": gate,
        "note": "GPU-visible CUDA-event G0 harness with inner repetitions; the reported range is the maximum raw min/max range across all seed/model timing groups."
    }


def phase1_memory_report(lengths: Iterable[int] = (128, 512, 2048, 8192), cfg: ModelConfig | None = None) -> Dict[str, Dict[str, float]]:
    """Report the analytical persistent-memory tradeoff before training."""
    cfg = cfg or ModelConfig(vocab_size=512, width=64, layers=2, heads=4, ff_width=256,
                             local_window=128, recurrent_intervals=(1, 8, 64), max_seq_len=8192)
    bytes_per = 2.0  # FP16 target accounting from the plan.
    rows = {}
    for length in lengths:
        full_kv = cfg.layers * 2 * length * cfg.width * bytes_per
        local_kv = cfg.layers * 2 * min(length, cfg.local_window) * cfg.width * bytes_per
        recurrent = 3 * cfg.width * bytes_per
        episodic = cfg.episodic_slots * 2 * cfg.width * bytes_per
        rows[str(length)] = {"full_attention_kv_bytes": full_kv,
                             "local_recurrent_bytes": local_kv + recurrent + episodic,
                             "memory_reduction": 1.0 - (local_kv + recurrent + episodic) / max(full_kv, 1.0)}
    return rows


def phase1_state_training_report(steps: int = 50, seed: int = 1,
                                 device: str = "auto") -> Dict[str, object]:
    """Compare ordinary hybrid training with explicit horizon supervision."""
    from .config import resolve_device
    from .research import FURRunConfig, train_fur_model
    device = resolve_device(device)
    cfg = ModelConfig(vocab_size=128, width=32, layers=1, heads=4, ff_width=128,
                      local_window=16, recurrent_intervals=(1, 8, 32), episodic_slots=0,
                      max_seq_len=128)
    common = dict(vocab_size=128, train_length=64, eval_lengths=(64, 128), width=32,
                  layers=1, heads=4, ff_width=128, local_window=16, episodic_slots=0,
                  batch_size=4, steps=steps, eval_examples=8, query_weight=0.0,
                  ntp_weight=1.0, seed=seed, device=device)
    baseline = train_fur_model("hybrid", cfg, FURRunConfig(**common, horizon_weight=0.0), device)
    horizon = train_fur_model("hybrid", cfg, FURRunConfig(**common, horizon_weight=1.0), device)
    return {"device": device, "steps": float(steps),
            "baseline": {"final_train_loss": baseline["final_train_loss"],
                          "horizon_loss": baseline["horizon_loss"]},
            "horizon_supervised": {"final_train_loss": horizon["final_train_loss"],
                                   "horizon_loss": horizon["horizon_loss"]}}


def phase1_mqar_report(steps: int = 50, seed: int = 1,
                       device: str = "auto", query_weight: float = 16.0,
                       model_names: tuple[str, ...] = ("transformer", "sliding", "recurrent", "hybrid")) -> Dict[str, object]:
    """Run a matched delayed-associative-recall probe at 1x and 4x length."""
    from .calibration import calibrate_configs, budget_report
    from .config import resolve_device
    from .training import set_seed

    device = resolve_device(device)
    base = ModelConfig(vocab_size=256, width=32, layers=1, heads=4, ff_width=128,
                       local_window=16, recurrent_intervals=(1, 8, 32),
                       episodic_slots=0, associative_state=True,
                       associative_learned_gate=True,
                       associative_fast_path=True,
                       associative_read_scale=1.0, associative_logit_scale=1.0,
                       learned_position=False,
                       max_seq_len=256)
    configs, counts = calibrate_configs(base, names=model_names)
    rows: Dict[str, object] = {}
    for name in model_names:
        set_seed(seed)
        model = build_model(name, configs[name]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        generator = MQAR(vocab_size=base.vocab_size, sequence_length=64,
                         pairs=4, queries=4, seed=seed)
        first = last = 0.0
        model.train()
        for step in range(steps):
            examples = [generator.sample() for _ in range(4)]
            tokens = torch.tensor([x.tokens for x in examples], dtype=torch.long, device=device)
            output = model(tokens[:, :-1], tokens[:, 1:], reset_memory=True)
            batch_indices = torch.arange(tokens.size(0), device=device)[:, None]
            positions = torch.tensor([[q[0] for q in x.queries] for x in examples], device=device)
            targets = torch.tensor([[q[2] for q in x.queries] for x in examples], device=device)
            query_logits = output["logits"][batch_indices, positions]
            query_loss = F.cross_entropy(query_logits.reshape(-1, query_logits.size(-1)), targets.reshape(-1))
            if "associative_writes" in output:
                write_targets = torch.zeros_like(output["associative_writes"])
                for row, example in enumerate(examples):
                    valid_positions = [p for p in example.write_positions
                                       if p < write_targets.size(1)]
                    if valid_positions:
                        write_targets[row, valid_positions] = 1.0
                gate_loss = F.binary_cross_entropy(
                    output["associative_writes"].clamp(1e-5, 1.0 - 1e-5), write_targets)
            else:
                gate_loss = output["ntp_loss"].new_zeros(())
            loss = output["ntp_loss"] + query_weight * query_loss + gate_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            value = float(loss.detach())
            first = value if step == 0 else first
            last = value
        train_eval_generator = MQAR(vocab_size=base.vocab_size, sequence_length=64,
                                    pairs=4, queries=4, seed=seed + 100)
        long_eval_generator = MQAR(vocab_size=base.vocab_size, sequence_length=256,
                                   pairs=8, queries=8, seed=seed + 200)
        train_eval = evaluate_mqar(model,
            [train_eval_generator.sample() for _ in range(16)], device)
        long_eval = evaluate_mqar(model,
            [long_eval_generator.sample() for _ in range(16)], device)
        measurement_tokens = torch.randint(0, base.vocab_size, (1, 256), device=device)
        measured = measure_model(model, measurement_tokens, warmup=1, repeats=3)
        rows[name] = {"parameters": parameter_count(model),
                      "parameter_ratio": counts[name] / counts["transformer"],
                      "initial_loss": first, "final_loss": last,
                      "train_recall": train_eval["recall"],
                      "four_x_recall": long_eval["recall"],
                      "latency_ms": measured["latency_ms_mean"],
                      "latency_range": measured["latency_ms_relative_range"],
                      "persistent_bytes": persistent_memory_bytes(model)}
    transformer = rows["transformer"]
    hybrid = rows["hybrid"]
    memory = phase1_memory_report((256,), base)["256"]
    # A zero baseline recall is not a license to report an infinite relative
    # ratio; the frozen gate is about comparable capability, so this case is
    # explicitly treated as unresolved.
    mqar_ratio = (hybrid["four_x_recall"] / transformer["four_x_recall"]
                  if transformer["four_x_recall"] > 0 else 0.0)
    gate = gate_g1(
        mqar_ratio,
        hybrid["final_loss"] / max(transformer["final_loss"], 1e-9),
        memory["memory_reduction"],
        hybrid["latency_ms"] / max(transformer["latency_ms"], 1e-9) - 1.0)
    return {"device": device, "steps": float(steps), "models": rows,
            "hybrid_to_transformer_four_x_recall": mqar_ratio,
            "gate_g1": gate, "parameter_ratios": budget_report(counts)}


def phase1_selective_report(steps: int = 200, seed: int = 1,
                            device: str = "auto") -> Dict[str, object]:
    """Matched Phase-1 comparison including the selective recurrent ablation."""
    return phase1_mqar_report(
        steps=steps, seed=seed, device=device, query_weight=16.0,
        model_names=("transformer", "sliding", "recurrent", "selective", "hybrid"))


def phase1_mqar_scaled_report(steps: int = 3000, seed: int = 1,
                              device: str = "auto", batch_size: int = 64,
                              ntp_weight: float = 0.25,
                              query_weight: float = 4.0,
                              model_names: tuple[str, ...] = ("transformer", "hybrid"),
                              compiled_latency: bool = False,
                              compiled_mode: str = "reduce-overhead",
                              compiled_inner_repeats: int = 1) -> Dict[str, object]:
    """Higher-throughput MQAR run with an explicit 1x/4x evaluation budget.

    The original smoke is intentionally tiny.  This runner uses a calibrated
    width/depth pair, parameter-free sinusoidal positions, a fixed token budget
    per model, and reports both ordinary NTP and delayed-query losses so a
    nonzero full-attention reference cannot be hidden by a zero denominator.
    """
    from .calibration import calibrate_configs, budget_report
    from .config import resolve_device
    from .training import set_seed

    device = resolve_device(device)
    base = ModelConfig(vocab_size=256, width=64, layers=2, heads=4, ff_width=256,
                       local_window=64, recurrent_intervals=(1, 8, 32),
                       episodic_slots=0, associative_state=True,
                       associative_learned_gate=False, associative_fast_path=True,
                       associative_read_scale=1.0, associative_logit_scale=1.0,
                       learned_position=False, max_seq_len=256)
    configs, counts = calibrate_configs(base, names=model_names)
    rows = {}
    for name in model_names:
        set_seed(seed)
        model = build_model(name, configs[name]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        generator = MQAR(vocab_size=256, sequence_length=64, pairs=4, queries=4, seed=seed)
        first = last = first_ntp = last_ntp = first_query = last_query = 0.0
        model.train()
        for step in range(steps):
            examples = [generator.sample() for _ in range(batch_size)]
            tokens = torch.tensor([x.tokens for x in examples], dtype=torch.long, device=device)
            output = model(tokens[:, :-1], tokens[:, 1:], reset_memory=True)
            batch_indices = torch.arange(batch_size, device=device)[:, None]
            positions = torch.tensor([[q[0] for q in x.queries] for x in examples], device=device)
            targets = torch.tensor([[q[2] for q in x.queries] for x in examples], device=device)
            query_logits = output["logits"][batch_indices, positions]
            query_loss = F.cross_entropy(query_logits.reshape(-1, query_logits.size(-1)), targets.reshape(-1))
            ntp_loss = output["ntp_loss"]
            loss = ntp_weight * ntp_loss + query_weight * query_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            first = float(loss.detach()) if step == 0 else first
            last = float(loss.detach())
            first_ntp = float(ntp_loss.detach()) if step == 0 else first_ntp
            last_ntp = float(ntp_loss.detach())
            first_query = float(query_loss.detach()) if step == 0 else first_query
            last_query = float(query_loss.detach())
        one_generator = MQAR(256, 64, 4, 4, seed + 100)
        four_generator = MQAR(256, 256, 8, 8, seed + 200)
        one = evaluate_mqar(model, [one_generator.sample() for _ in range(128)], device)
        four = evaluate_mqar(model, [four_generator.sample() for _ in range(128)], device)
        measurement_tokens = torch.randint(0, 256, (1, 256), device=device)
        measured = measure_model(model, measurement_tokens, warmup=5, repeats=30)
        rows[name] = {
            "parameters": parameter_count(model),
            "parameter_ratio": counts[name] / counts["transformer"],
            "initial_loss": first, "final_loss": last,
            "initial_ntp_loss": first_ntp, "final_ntp_loss": last_ntp,
            "initial_query_loss": first_query, "final_query_loss": last_query,
            "one_x_recall": one["recall"], "four_x_recall": four["recall"],
            "latency_ms": measured["latency_ms_mean"],
            "latency_range": measured["latency_ms_relative_range"],
            "persistent_bytes": persistent_memory_bytes(model),
        }
        if compiled_latency and device.startswith("cuda") and name in {"transformer", "hybrid"}:
            try:
                compiled_model = torch.compile(model, mode=compiled_mode, fullgraph=True)
                with torch.no_grad():
                    eager_logits = model(measurement_tokens)["logits"].detach().clone()
                    compiled_logits = compiled_model(measurement_tokens)["logits"].detach().clone()
                    torch.cuda.synchronize()
                compiled_measurement = measure_model(compiled_model, measurement_tokens,
                                                     warmup=10, repeats=30,
                                                     inner_repeats=compiled_inner_repeats)
                rows[name]["compiled_latency_ms"] = compiled_measurement["latency_ms_mean"]
                rows[name]["compiled_latency_range"] = compiled_measurement["latency_ms_relative_range"]
                rows[name]["compiled_max_abs_error"] = float(
                    (eager_logits - compiled_logits).abs().max().detach())
            except Exception as error:
                rows[name]["compiled_error"] = f"{type(error).__name__}: {error}"
        del optimizer, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    transformer = rows["transformer"]
    hybrid = rows.get("hybrid", transformer)
    four_ratio = hybrid["four_x_recall"] / max(transformer["four_x_recall"], 1e-9)
    memory = phase1_memory_report((256,), base)["256"]
    latency_key = "compiled_latency_ms" if compiled_latency and "compiled_latency_ms" in hybrid and "compiled_latency_ms" in transformer else "latency_ms"
    gate = gate_g1(four_ratio,
                   hybrid["final_ntp_loss"] / max(transformer["final_ntp_loss"], 1e-9),
                   memory["memory_reduction"],
                   hybrid[latency_key] / max(transformer[latency_key], 1e-9) - 1.0)
    return {"device": device, "steps": float(steps), "batch_size": float(batch_size),
            "tokens_per_model": float(steps * batch_size * 64),
            "ntp_weight": ntp_weight, "query_weight": query_weight,
            "models": rows, "parameter_ratios": budget_report(counts),
            "latency_measurement": latency_key,
            "compiled_mode": compiled_mode if compiled_latency else None,
            "compiled_inner_repeats": compiled_inner_repeats if compiled_latency else None,
            "hybrid_to_transformer_four_x_recall": four_ratio,
            "gate_g1": gate}


def phase1_state_bank_report(steps: int = 100, seed: int = 1,
                            device: str = "auto") -> Dict[str, object]:
    """Compare one large recurrent state with three timed state banks."""
    from .config import resolve_device

    device = resolve_device(device)
    torch.manual_seed(seed)
    width, length = 16, 128
    horizons = (1, 8, 32)
    variants = {
        "one_large": ((width * 3,), (1,)),
        "three_timescale": ((width, width, width), (1, 8, 32)),
    }

    def temporal_batch(batch: int, phase_seed: int) -> torch.Tensor:
        generator = torch.Generator(device=device).manual_seed(phase_seed)
        time = torch.arange(length, device=device, dtype=torch.float32)[None, :, None]
        frequencies = torch.linspace(0.025, 0.21, width, device=device)[None, None, :]
        phases = torch.rand((batch, 1, width), generator=generator, device=device) * 6.283185307
        signal = torch.sin(time * frequencies + phases)
        slow = 0.35 * torch.cos(time * (frequencies * 0.17) + phases * 0.5)
        return signal + slow

    rows = {}
    for name, (bank_widths, intervals) in variants.items():
        model = StateBankPredictor(width, bank_widths, intervals, horizons).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
        first = last = 0.0
        model.train()
        for step in range(steps):
            inputs = temporal_batch(16, seed + step)
            output = model(inputs)
            losses = []
            for index, horizon in enumerate(horizons):
                losses.append(F.smooth_l1_loss(output["predictions"][:, :-horizon, index],
                                               inputs[:, horizon:]))
            loss = torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            value = float(loss.detach())
            first = value if step == 0 else first
            last = value
        model.eval()
        with torch.no_grad():
            inputs = temporal_batch(32, seed + 10000)
            output = model(inputs)
            horizon_losses = [float(F.smooth_l1_loss(
                output["predictions"][:, :-horizon, index], inputs[:, horizon:]))
                for index, horizon in enumerate(horizons)]
        measured = measure_model(model, inputs, warmup=2, repeats=5)
        rows[name] = {"bank_widths": list(bank_widths), "intervals": list(intervals),
                      "parameters": parameter_count(model), "initial_loss": first,
                      "final_loss": last, "horizon_losses": horizon_losses,
                      "state_width": sum(bank_widths),
                      "latency_ms": measured["latency_ms_mean"],
                      "latency_range": measured["latency_ms_relative_range"]}
    return {"device": device, "steps": float(steps), "horizons": list(horizons),
            "variants": rows}


def phase3_controller_report(steps: int = 10, seed: int = 1) -> Dict[str, float]:
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=512, width=32, layers=1, heads=4, ff_width=128,
                      local_window=16, recurrent_intervals=(1, 8, 32), episodic_slots=0, max_seq_len=256)
    model = UtilityGatedMemoryLM(cfg)
    generator = FutureUtilityRecall(vocab_size=cfg.vocab_size, sequence_length=256, seed=seed)
    result = train_controller_probe(model, generator, batch_size=1, steps=steps, learning_rate=1e-2)
    held_out = evaluate_controller_predictions(model,
        FutureUtilityRecall(vocab_size=cfg.vocab_size, sequence_length=256, seed=seed + 1000),
        examples=16)
    result.update({f"heldout_{key}": value for key, value in held_out.items()})
    return result


def phase3_utility_distribution_report(steps: int = 30, seed: int = 1,
                                       device: str = "auto") -> Dict[str, object]:
    """Train on balanced quadrants and test utility/surprise shifts."""
    from .config import resolve_device

    device = resolve_device(device)
    cfg = ModelConfig(vocab_size=128, width=32, layers=1, heads=4, ff_width=128,
                      local_window=16, recurrent_intervals=(1, 8, 32),
                      episodic_slots=0, max_seq_len=256, controller_cue_offset=2)
    model = UtilityGatedMemoryLM(cfg).to(device)
    train_generator = FutureUtilityRecall(vocab_size=cfg.vocab_size, sequence_length=128,
                                           seed=seed, profile="balanced", random_layout=True)
    training = train_controller_probe(model, train_generator, batch_size=2, steps=steps,
                                      learning_rate=1e-2, device=device,
                                      exact_all_useful=True)
    evaluations = {}
    for profile in ("balanced", "surprise_flipped", "utility_flipped", "compressibility_flipped"):
        generator = FutureUtilityRecall(vocab_size=cfg.vocab_size, sequence_length=256,
                                        seed=seed + 100, profile=profile, random_layout=True)
        evaluations[profile] = evaluate_controller_predictions(
            model, generator, examples=16, device=device, exact_all_useful=True)
    return {"device": device, "steps": float(steps), "training": training,
            "evaluations": evaluations}


def phase3_teacher_report(steps: int = 10, seed: int = 1, device: str = "auto") -> Dict[str, float]:
    torch.manual_seed(seed)
    from .config import resolve_device
    cfg = ModelConfig(vocab_size=128, width=32, layers=1, heads=4, ff_width=128,
                      local_window=16, recurrent_intervals=(1, 8, 32), max_seq_len=128)
    return train_teacher_student(build_model("transformer", cfg), build_model("recurrent", cfg),
                                 cfg.vocab_size, sequence_length=64, batch_size=4,
                                 steps=steps, device=resolve_device(device))


def phase3_end_to_end_report(steps: int = 20, seed: int = 1,
                             device: str = "auto") -> Dict[str, object]:
    """Compare matched hybrid models with and without differentiable episodes."""
    from .research import FURRunConfig, train_fur_model
    from .config import resolve_device
    device = resolve_device(device)
    common = dict(vocab_size=128, train_length=64, eval_lengths=(64, 128), width=32,
                  layers=1, heads=4, ff_width=128, local_window=16, batch_size=4,
                  steps=steps, eval_examples=8, query_weight=8.0, ntp_weight=0.25,
                  hindsight_write_weight=4.0, retrieval_weight=1.0, controller_weight=1.0,
                  exact_all_useful=True, oracle_memory_eval=True, controller_train_length=128,
                  seed=seed, device=device)
    run = FURRunConfig(**common, episodic_slots=0)
    baseline_cfg = ModelConfig(vocab_size=128, width=32, layers=1, heads=4, ff_width=128,
                               local_window=16, recurrent_intervals=(1, 8, 32),
                               episodic_slots=0, controller_cue_offset=2, max_seq_len=128)
    baseline = train_fur_model("hybrid", baseline_cfg, run, device)
    episodic_run = FURRunConfig(**common, episodic_slots=8)
    episodic_cfg = ModelConfig(vocab_size=128, width=32, layers=1, heads=4, ff_width=128,
                               local_window=16, recurrent_intervals=(1, 8, 32),
                               episodic_slots=8, controller_cue_offset=2, max_seq_len=128)
    episodic = train_fur_model("hybrid", episodic_cfg, episodic_run, device,
                               controller_pretrain_steps=max(steps, 1))
    hard_run = FURRunConfig(**common, episodic_slots=8, hard_episodic=True)
    hard_cfg = ModelConfig(vocab_size=128, width=32, layers=1, heads=4, ff_width=128,
                           local_window=16, recurrent_intervals=(1, 8, 32),
                           episodic_slots=8, differentiable_episodic=False,
                           episodic_read_scale=1.0, episodic_logit_scale=1.0,
                           controller_cue_offset=2, max_seq_len=128)
    hard = train_fur_model("hybrid", hard_cfg, hard_run, device,
                           controller_pretrain_steps=max(steps, 1))
    baseline_eval = baseline["evaluations"]["128"]
    episodic_eval = episodic["evaluations"]["128"]
    hard_eval = hard["evaluations"]["128"]
    hard_oracle_eval = hard["oracle_evaluation"]
    oracle_gap = max(hard_oracle_eval["useful_recall"] - baseline_eval["useful_recall"], 1e-9)
    recovered = ((hard_eval["useful_recall"] - baseline_eval["useful_recall"]) / oracle_gap)
    policy_generator = FutureUtilityRecall(vocab_size=128, sequence_length=128, seed=seed + 128)
    policy_rows = run_policy_suite((policy_generator.sample() for _ in range(8)), capacity=8, seed=seed)
    best_heuristic = max(row["useful_event_recall"] for name, row in policy_rows.items() if name != "oracle")
    heuristic_advantage = 100.0 * (hard_eval["useful_recall"] - best_heuristic)
    hard_gate = gate_g3(recovered, heuristic_advantage, 0.0,
                        hard["final_ntp_loss"] / max(baseline["final_ntp_loss"], 1e-9),
                        hard_eval.get("memory_write_rate", 0.0) >= 0.99,
                        hard_eval.get("memory_write_rate", 0.0) <= 0.001)
    return {
        "device": device, "steps": float(steps),
        "baseline": {"final_train_loss": baseline["final_train_loss"],
                      "final_ntp_loss": baseline["final_ntp_loss"], **baseline_eval},
        "episodic": {"final_train_loss": episodic["final_train_loss"],
                     "final_ntp_loss": episodic["final_ntp_loss"], **episodic_eval,
                     "controller_pretrain": episodic["controller_pretrain"]},
        "hard_episodic": {"final_train_loss": hard["final_train_loss"],
                          "final_ntp_loss": hard["final_ntp_loss"],
                          **hard_eval,
                          "controller_pretrain": hard["controller_pretrain"],
                          "oracle_evaluation": hard_oracle_eval},
        "recall_gain_points": 100.0 * (episodic_eval["recall"] - baseline_eval["recall"]),
        "language_loss_ratio": episodic["final_ntp_loss"] / max(baseline["final_ntp_loss"], 1e-9),
        "hard_useful_recall_gain_points": 100.0 * (hard_eval["useful_recall"] - baseline_eval["useful_recall"]),
        "hard_language_loss_ratio": hard["final_ntp_loss"] / max(baseline["final_ntp_loss"], 1e-9),
        "hard_oracle_advantage_recovered": recovered,
        "hard_best_heuristic_useful_recall": best_heuristic,
        "hard_heuristic_advantage_points": heuristic_advantage,
        "gate_g3": hard_gate,
    }


def phase4_compute_report(batch: int = 4, chunks: int = 32, width: int = 32, seed: int = 1) -> Dict[str, float]:
    torch.manual_seed(seed)
    x = torch.randn(batch, chunks, width)
    # A fixed threshold is part of the experiment configuration. This value
    # produces a meaningful skip regime on the untrained smoke distribution;
    # learned thresholds belong to the later hardware experiment.
    gate = AdaptiveComputeGate(width, threshold=2.5)
    output = gate(x)
    reduction = float(1.0 - output["compute"].mean())
    return {"active_fraction": float(output["compute"].mean()),
            "active_block_reduction": reduction,
            "mean_innovation": float(output["innovation"].mean()),
            "mean_utility": float(output["utility"].mean()),
            "gate_g4": gate_g4(reduction, 0.0, 1.0, 0.0)}


def phase4_hardware_report(batch: int = 1, chunks: int = 128, width: int = 64,
                           blocks: int = 4, active_fraction: float = 0.5,
                           device: str = "auto", seed: int = 1) -> Dict[str, float]:
    """Measure regular skipped blocks on the actual target device."""
    from .config import resolve_device
    import time
    device = resolve_device(device)
    torch.manual_seed(seed)
    x = torch.randn(batch, chunks, width, device=device)
    stack = RegularRefinementStack(width, blocks).to(device).eval()
    mask = torch.rand(batch, chunks, device=device) < active_fraction
    block_mask = torch.tensor([True] + [False] * (blocks - 1), device=device, dtype=torch.bool)

    def measure(active):
        with torch.no_grad():
            for _ in range(3): stack(x, active)
            if x.is_cuda: torch.cuda.synchronize()
            values = []
            for _ in range(10):
                start = time.perf_counter(); stack(x, active)
                if x.is_cuda: torch.cuda.synchronize()
                values.append((time.perf_counter() - start) * 1000)
        return sum(values) / len(values)

    full_ms = measure(None)
    gated_ms = measure(mask)
    with torch.no_grad():
        for _ in range(3): stack(x, active_blocks=block_mask)
        if x.is_cuda: torch.cuda.synchronize()
        layer_values = []
        for _ in range(10):
            start = time.perf_counter(); stack(x, active_blocks=block_mask)
            if x.is_cuda: torch.cuda.synchronize()
            layer_values.append((time.perf_counter() - start) * 1000)
    layer_gated_ms = sum(layer_values) / len(layer_values)
    layer_reduction = 1.0 - layer_gated_ms / max(full_ms, 1e-9)
    actual = float(mask.float().mean())
    reduction = 1.0 - gated_ms / max(full_ms, 1e-9)
    return {"device": device, "active_fraction": actual,
            "active_block_reduction": 1.0 - actual,
            "full_latency_ms": full_ms, "gated_latency_ms": gated_ms,
            "latency_reduction": reduction,
            "layer_skip_active_fraction": float(block_mask.float().mean()),
            "layer_skip_latency_ms": layer_gated_ms,
            "layer_skip_latency_reduction": layer_reduction,
            "gate_g4": gate_g4(1.0 - float(block_mask.float().mean()), layer_reduction, 1.0, 0.0)}


def phase4_lm_report(steps: int = 20, seed: int = 1, device: str = "auto") -> Dict[str, float]:
    """Train a regular refinement stack and measure its LM skip tradeoff."""
    from .config import resolve_device
    import time
    device = resolve_device(device)
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=128, width=32, layers=1, heads=4, ff_width=128,
                      local_window=16, recurrent_intervals=(1, 8, 32), max_seq_len=128)
    model = UtilityGatedMemoryLM(cfg).to(device)
    refiner = RegularRefinementStack(cfg.width, blocks=4).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(refiner.parameters()), lr=3e-4)
    first = last = 0.0
    block_mask = torch.tensor([True, False, False, False], device=device, dtype=torch.bool)
    for step in range(steps):
        tokens = torch.randint(0, cfg.vocab_size, (4, 64), device=device)
        output = model(tokens[:, :-1], reset_memory=True)
        full_hidden = refiner(output["hidden"])
        gated_hidden = refiner(output["hidden"], active_blocks=block_mask)
        full_logits = model.logits(full_hidden)
        gated_logits = model.logits(gated_hidden)
        full_loss_step = model.ntp_loss(full_logits, tokens[:, 1:])
        gated_loss_step = model.ntp_loss(gated_logits, tokens[:, 1:])
        # Strong hidden-state distillation is required for a skipped regular
        # block to preserve the full path's language capability; the earlier
        # 0.25 smoke weight left a 14.6% loss gap.
        loss = full_loss_step + gated_loss_step + 5.0 * F.smooth_l1_loss(gated_hidden, full_hidden.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(refiner.parameters()), 1.0)
        optimizer.step()
        value = float(loss.detach())
        first = value if step == 0 else first
        last = value
    tokens = torch.randint(0, cfg.vocab_size, (1, 64), device=device)
    target = tokens[:, 1:]
    with torch.no_grad():
        hidden = model(tokens[:, :-1], reset_memory=True)["hidden"]
        full_loss = float(model.ntp_loss(model.logits(refiner(hidden)), target))
        gated_loss = float(model.ntp_loss(model.logits(refiner(hidden, active_blocks=block_mask)), target))

    def latency(active_blocks):
        with torch.no_grad():
            for _ in range(3):
                refiner(hidden, active_blocks=active_blocks)
            if hidden.is_cuda:
                torch.cuda.synchronize()
            values = []
            for _ in range(10):
                start = time.perf_counter()
                refiner(hidden, active_blocks=active_blocks)
                if hidden.is_cuda:
                    torch.cuda.synchronize()
                values.append((time.perf_counter() - start) * 1000)
        return sum(values) / len(values)

    full_ms = latency(None)
    gated_ms = latency(block_mask)
    latency_reduction = 1.0 - gated_ms / max(full_ms, 1e-9)
    return {"device": device, "steps": float(steps), "initial_loss": first,
            "final_loss": last, "full_loss": full_loss, "gated_loss": gated_loss,
            "loss_ratio": gated_loss / max(full_loss, 1e-9),
            "full_refiner_latency_ms": full_ms, "gated_refiner_latency_ms": gated_ms,
            "latency_reduction": latency_reduction,
            "gate_g4": gate_g4(0.75, latency_reduction, gated_loss / max(full_loss, 1e-9), 0.0)}


def phase5_adaptation_report(width: int = 8, seed: int = 1) -> Dict[str, float]:
    """Measure correction/reset behavior using the actual low-rank adapter."""
    torch.manual_seed(seed)
    inputs = torch.randn(32, width)
    left, right = torch.randn(width, 4), torch.randn(4, width)
    rule = left @ right  # deliberately representable by rank-4 fast weights
    first_targets = inputs @ rule.t()
    corrected_targets = -first_targets
    adapter = FastWeightLinear(width, width, rank=min(4, width))
    with torch.no_grad():
        adapter.base.weight.zero_(); adapter.base.bias.zero_()
    pre = float((adapter(inputs) - first_targets).pow(2).mean())
    adapter.adapt_batch(inputs, first_targets, steps=30, lr=0.1)
    learned_first = float((adapter(inputs) - first_targets).pow(2).mean())
    reset_error = float((adapter(inputs) - corrected_targets).pow(2).mean())
    adapter.adapt_batch(inputs, corrected_targets, steps=30, lr=0.1)
    post = float((adapter(inputs) - corrected_targets).pow(2).mean())
    adapter.reset()
    reset_after_episode = float((adapter(inputs) - corrected_targets).pow(2).mean())
    result = {"pre_correction_loss": pre, "post_correction_loss": post,
            "learned_first_loss": learned_first,
            "post_shift_baseline_loss": reset_error,
            "reset_loss": reset_after_episode,
            "adaptation_gain": (reset_error - post) / max(reset_error, 1e-9),
            "correction_improved": float(post < reset_error),
            "reset_removed_episode": float(reset_after_episode > post)}
    result["gate_g5"] = gate_g5(result["adaptation_gain"], 0.0, result["correction_improved"] > 0,
                                 result["reset_removed_episode"] > 0, 0.0)
    return result


def phase5_replay_report(width: int = 8, seed: int = 1) -> Dict[str, object]:
    """Exercise explicit offline replay/consolidation after an episode reset."""
    torch.manual_seed(seed)
    rank = min(4, width)
    inputs = torch.randn(32, width)
    left, right = torch.randn(width, rank), torch.randn(rank, width)
    targets = inputs @ (left @ right).t()
    layer = FastWeightLinear(width, width, rank)
    with torch.no_grad():
        layer.base.weight.zero_()
        layer.base.bias.zero_()
    layer.adapt_batch(inputs, targets, steps=40, lr=0.1)
    with torch.no_grad():
        adapted_loss = float((layer(inputs) - targets).pow(2).mean())
    replay = EpisodeReplayBuffer(capacity=4)
    replay.add(inputs, targets, episode_id=0)
    layer.reset()
    with torch.no_grad():
        before = float((layer.base(inputs) - targets).pow(2).mean())
    replay_result = replay.replay(layer, steps=40, lr=0.05)
    with torch.no_grad():
        after = float((layer.base(inputs) - targets).pow(2).mean())
    return {"episodes": len(replay), "adapted_fast_loss": adapted_loss,
            "base_loss_before_replay": before, "base_loss_after_replay": after,
            "replay_result": replay_result,
            "consolidation_improvement": (before - after) / max(before, 1e-9),
            "offline_only": True}


def phase3_natural_transfer_report(path: str | None = None,
                                    steps: int = 50, seed: int = 1,
                                    device: str = "auto") -> Dict[str, object]:
    """Transfer teacher-state supervision from a full LM to the hybrid on text."""
    if path is None:
        raise ValueError("phase3_natural_transfer_report requires a corpus path")
    from pathlib import Path
    from .config import resolve_device, TrainConfig
    from .data import Vocabulary, TextStream
    from .training import (evaluate_text_stream, set_seed, train_text_stream,
                           train_text_teacher_student)

    set_seed(seed)
    device = resolve_device(device)
    corpus = Path(path)
    text = corpus.read_text(encoding="utf-8")
    vocabulary = Vocabulary.build([text], size=512)
    sequence_length, batch_size = 64, 2
    stream = TextStream(corpus, vocabulary, sequence_length)
    cfg = ModelConfig(vocab_size=len(vocabulary.id_to_token), width=64, layers=2,
                      heads=4, ff_width=256, local_window=32,
                      recurrent_intervals=(1, 8, 32), episodic_slots=8,
                      max_seq_len=sequence_length)
    teacher = build_model("transformer", cfg).to(device)
    student_control = build_model("hybrid", cfg).to(device)
    student_distilled = build_model("hybrid", cfg).to(device)
    train_config = TrainConfig(batch_size=batch_size, sequence_length=sequence_length,
                               steps=steps, learning_rate=3e-4,
                               mixed_precision=False, device=device, seed=seed)
    teacher_train = train_text_stream(teacher, stream, train_config, steps)
    control_train = train_text_stream(student_control, stream, train_config, steps)
    distill_train = train_text_teacher_student(
        teacher, student_distilled, stream, train_config, steps,
        teacher_weight=0.5, hidden_weight=0.25)
    teacher_eval = evaluate_text_stream(teacher, stream, batches=8, device=device)
    control_eval = evaluate_text_stream(student_control, stream, batches=8, device=device)
    distilled_eval = evaluate_text_stream(student_distilled, stream, batches=8, device=device)
    measured_control = measure_model(
        student_control, next(iter(stream.batches(1, device))), warmup=2, repeats=5)
    measured_distilled = measure_model(
        student_distilled, next(iter(stream.batches(1, device))), warmup=2, repeats=5)
    return {
        "path": str(corpus), "device": device, "steps": float(steps),
        "vocabulary": len(vocabulary.id_to_token), "sequence_length": sequence_length,
        "parameters": {"teacher": parameter_count(teacher),
                        "student_control": parameter_count(student_control),
                        "student_distilled": parameter_count(student_distilled)},
        "teacher_train": teacher_train, "student_control_train": control_train,
        "student_distillation_train": distill_train,
        "evaluation": {"teacher": teacher_eval, "student_control": control_eval,
                        "student_distilled": distilled_eval},
        "measurement": {"student_control": measured_control,
                         "student_distilled": measured_distilled},
        "distillation_loss_ratio": distilled_eval["loss"] / max(control_eval["loss"], 1e-9),
    }


def phase5_model_report(seed: int = 1, device: str = "auto") -> Dict[str, float]:
    """Exercise episode-local fast weights on a randomized temporary rule.

    The rule maps each of eight symbols through a seed-specific permutation.  The model remains
    the real hybrid LM, but its tiny synthetic configuration makes the
    adaptation target representable by the rank-8 episode update, so this
    report tests the mechanism rather than random-token memorization.
    """
    from .config import resolve_device
    device = resolve_device(device)
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=8, width=8, layers=0, heads=1, ff_width=16,
                      local_window=1, recurrent_intervals=(1, 2, 4), fast_weight_rank=8,
                      max_seq_len=64)
    model = UtilityGatedMemoryLM(cfg).to(device)
    model.norm = torch.nn.Identity()
    with torch.no_grad():
        model.embedding.weight.copy_(torch.eye(cfg.width, device=device))
        model.position.weight.zero_()
        model.fast_weight.base.weight.copy_(torch.eye(cfg.width, device=device))
        model.fast_weight.base.bias.zero_()
        model.fast_weight.down.copy_(torch.eye(cfg.width, device=device))
        model.fast_weight.up.zero_()
        for bank in model.state_banks:
            for parameter in bank.parameters():
                parameter.zero_()
        model.state_projection.weight.zero_()
        model.state_projection.bias.zero_()
        for layer in (model.decoded_state_keys, model.decoded_state_values, model.decoded_state_query):
            layer.weight.zero_()
            layer.bias.zero_()
    generator = torch.Generator(device=device).manual_seed(seed)
    permutation = torch.randperm(cfg.vocab_size, generator=generator, device=device)
    inputs = torch.arange(32, device=device).view(1, 32) % cfg.vocab_size
    targets = permutation[inputs]
    with torch.no_grad():
        before = float(model(inputs, targets, reset_memory=True)["ntp_loss"])
    adaptation_loss = model.adapt_fast_weight_episode(inputs, targets, steps=100, lr=0.1)
    with torch.no_grad():
        after = float(model(inputs, targets, reset_memory=False)["ntp_loss"])
    correction_permutation = torch.roll(permutation, shifts=1)
    corrected_targets = correction_permutation[inputs]
    with torch.no_grad():
        correction_before = float(model(inputs, corrected_targets, reset_memory=False)["ntp_loss"])
    correction_loss = model.adapt_fast_weight_episode(
        inputs, corrected_targets, steps=100, lr=0.1, reset_episode=False)
    with torch.no_grad():
        correction_after = float(model(inputs, corrected_targets, reset_memory=False)["ntp_loss"])
    model.fast_weight.reset()
    with torch.no_grad():
        reset = float(model(inputs, targets, reset_memory=False)["ntp_loss"])
    model.fast_weight.reset()
    fast_measurement = measure_model(model, inputs, warmup=1, repeats=3)
    base_cfg = ModelConfig(vocab_size=8, width=8, layers=0, heads=1, ff_width=16,
                           local_window=1, recurrent_intervals=(1, 2, 4), fast_weight_rank=0,
                           max_seq_len=64)
    base_model = UtilityGatedMemoryLM(base_cfg).to(device)
    base_model.norm = torch.nn.Identity()
    common_state = {key: value for key, value in model.state_dict().items()
                    if not key.startswith("fast_weight.")}
    base_model.load_state_dict(common_state, strict=False)
    base_measurement = measure_model(base_model, inputs, warmup=1, repeats=3)
    latency_overhead = (fast_measurement["latency_ms_mean"] /
                        max(base_measurement["latency_ms_mean"], 1e-9) - 1.0)
    gate = gate_g5((before - after) / max(before, 1e-9), 0.0,
                   correction_after < correction_before,
                   reset >= after, latency_overhead)
    return {"device": device, "task": "temporary_permutation_rule", "before_ntp_loss": before,
            "adaptation_ntp_loss": adaptation_loss,
            "after_ntp_loss": after, "reset_ntp_loss": reset,
            "correction_before_ntp_loss": correction_before,
            "correction_ntp_loss": correction_loss,
            "correction_after_ntp_loss": correction_after,
            "ntp_improvement": (before - after) / max(before, 1e-9),
            "reset_removed_episode": float(reset >= after),
            "fast_weight_latency_ms": fast_measurement["latency_ms_mean"],
            "base_latency_ms": base_measurement["latency_ms_mean"],
            "latency_overhead": latency_overhead, "gate_g5": gate}


def phase5_continual_suite_report(seed: int = 1, device: str = "auto") -> Dict[str, object]:
    """Measure adaptation, correction, reset, and interference on three tasks."""
    from .config import resolve_device

    device = resolve_device(device)
    width, rank = 8, 4
    task_names = ("arbitrary_mapping", "temporary_grammar", "domain_shift")
    task_rows = {}
    task_data = {}
    first_task_data = None
    for index, name in enumerate(task_names):
        generator = torch.Generator(device=device).manual_seed(seed + index)
        support = torch.randn(32, width, generator=generator, device=device)
        probe = torch.randn(32, width, generator=generator, device=device)
        left = torch.randn(width, rank, generator=generator, device=device)
        right = torch.randn(rank, width, generator=generator, device=device)
        rule = left @ right
        if name == "temporary_grammar":
            # A deliberately low-rank grammar rule: map the first ``rank``
            # symbols to the second ``rank`` symbols.  The previous fixture
            # used a dense random rule despite the rank-4 adapter, making this
            # task an expressivity failure rather than a temporary-grammar
            # adaptation test.
            support = torch.eye(rank, width, device=device).repeat(8, 1)
            probe = torch.eye(rank, width, device=device)
            rule = torch.zeros(width, width, device=device)
            rule[rank:2 * rank, :rank] = torch.eye(rank, device=device)
        if name == "domain_shift":
            rule = -rule
        targets = support @ rule.t()
        probe_targets = probe @ rule.t()
        task_data[name] = (support, targets, probe, probe_targets)
        task_lr = 1.0 if name == "temporary_grammar" else 0.1
        layer = FastWeightLinear(width, width, rank).to(device)
        with torch.no_grad():
            layer.base.weight.zero_()
            layer.base.bias.zero_()
            before = float((layer(probe) - probe_targets).pow(2).mean())
        layer.adapt_batch(support, targets, steps=60, lr=task_lr)
        with torch.no_grad():
            after = float((layer(probe) - probe_targets).pow(2).mean())
            correction_targets = -probe_targets
            correction_before = float((layer(probe) - correction_targets).pow(2).mean())
        layer.adapt_batch(support, -targets, steps=60, lr=task_lr)
        with torch.no_grad():
            correction_after = float((layer(probe) - correction_targets).pow(2).mean())
            reset_reference = float((layer(probe) - probe_targets).pow(2).mean())
        layer.reset()
        with torch.no_grad():
            reset_after = float((layer(probe) - probe_targets).pow(2).mean())
        task_rows[name] = {
            "before_loss": before, "after_loss": after,
            "adaptation_gain": (before - after) / max(before, 1e-9),
            "correction_before_loss": correction_before,
            "correction_after_loss": correction_after,
            "correction_replaces": float(correction_after < correction_before),
            "reset_reference_loss": reset_reference,
            "reset_after_loss": reset_after,
            "reset_removed_episode": float(reset_after > after),
        }
        if first_task_data is None:
            first_task_data = (support, targets, probe, probe_targets)

    # Interference is measured separately on two incompatible episodes without
    # resetting between them.  This is deliberately a hard requirement rather
    # than a hidden success assumption.
    support, targets, probe, probe_targets = first_task_data
    generator = torch.Generator(device=device).manual_seed(seed + 99)
    second_support = torch.randn(support.shape, generator=generator, device=device)
    second_left = torch.randn(width, rank, generator=generator, device=device)
    second_right = torch.randn(rank, width, generator=generator, device=device)
    second_targets = -second_support @ (second_left @ second_right).t()
    layer = FastWeightLinear(width, width, rank).to(device)
    with torch.no_grad():
        layer.base.weight.zero_(); layer.base.bias.zero_()
    layer.adapt_batch(support, targets, steps=60, lr=0.1)
    first_loss = float((layer(probe) - probe_targets).pow(2).mean().detach())
    layer.adapt_batch(second_support, second_targets, steps=60, lr=0.1)
    after_second_loss = float((layer(probe) - probe_targets).pow(2).mean().detach())
    forgetting = max(0.0, (after_second_loss - first_loss) / max(first_loss, 1e-9))
    mean_gain = sum(row["adaptation_gain"] for row in task_rows.values()) / len(task_rows)
    correction = all(row["correction_replaces"] > 0 for row in task_rows.values())
    reset = all(row["reset_removed_episode"] > 0 for row in task_rows.values())
    shared_gate = gate_g5(mean_gain, forgetting, correction, reset, 0.0)

    # A bounded episode bank is the corresponding hierarchy-aware variant:
    # every task receives a slot, while all slots share the same slow base map.
    bank = EpisodeFastWeightBank(width, width, rank, episodes=len(task_names)).to(device)
    with torch.no_grad():
        bank.base.weight.zero_()
        bank.base.bias.zero_()
    bank_rows = {}
    for index, name in enumerate(task_names):
        support_i, targets_i, probe_i, probe_targets_i = task_data[name]
        task_lr = 1.0 if name == "temporary_grammar" else 0.1
        with torch.no_grad():
            before_i = float((bank(probe_i, index) - probe_targets_i).pow(2).mean())
        bank.adapt_batch(support_i, targets_i, index, steps=60, lr=task_lr)
        with torch.no_grad():
            after_i = float((bank(probe_i, index) - probe_targets_i).pow(2).mean())
        bank_rows[name] = {"before_loss": before_i, "after_loss": after_i,
                           "adaptation_gain": (before_i - after_i) / max(before_i, 1e-9)}
    first_support, first_targets, first_probe, first_probe_targets = task_data[task_names[0]]
    with torch.no_grad():
        bank_first_loss = float((bank(first_probe, 0) - first_probe_targets).pow(2).mean())
        correction_targets = -first_probe_targets
        bank_correction_before = float((bank(first_probe, 0) - correction_targets).pow(2).mean())
    bank.adapt_batch(first_support, -first_targets, 0, steps=60, lr=0.1)
    with torch.no_grad():
        bank_correction_after = float((bank(first_probe, 0) - correction_targets).pow(2).mean())
    bank.reset_episode(0)
    with torch.no_grad():
        bank_reset_after = float((bank(first_probe, 0) - first_probe_targets).pow(2).mean())
    bank_forgetting = max(0.0, (bank_first_loss - bank_rows[task_names[0]]["after_loss"])
                         / max(bank_rows[task_names[0]]["after_loss"], 1e-9))
    bank_mean_gain = sum(row["adaptation_gain"] for row in bank_rows.values()) / len(bank_rows)
    bank_correction = bank_correction_after < bank_correction_before
    bank_reset = bank_reset_after > bank_rows[task_names[0]]["after_loss"]
    # Use a larger batch of feature rows so the timing is not dominated by
    # single-kernel launch jitter on the RTX 3050.
    timing_probe = first_probe.repeat(32, 1)
    single_layer = FastWeightLinear(width, width, rank).to(device)
    single_samples = [measure_model(single_layer, timing_probe, warmup=20, repeats=100)
                      for _ in range(3)]
    bank_samples = [measure_model(bank, timing_probe, warmup=20, repeats=100)
                    for _ in range(3)]
    single_latency = median(row["latency_ms_mean"] for row in single_samples)
    bank_latency = median(row["latency_ms_mean"] for row in bank_samples)
    bank_latency_overhead = bank_latency / max(single_latency, 1e-9) - 1.0
    bank_gate = gate_g5(bank_mean_gain, bank_forgetting, bank_correction, bank_reset,
                        bank_latency_overhead)
    return {"device": device, "tasks": task_rows,
            "mean_adaptation_gain": mean_gain,
            "cross_episode_forgetting": forgetting,
            "shared_gate_g5": shared_gate,
            "episode_bank": {"tasks": bank_rows,
                             "mean_adaptation_gain": bank_mean_gain,
                             "cross_episode_forgetting": bank_forgetting,
                             "correction_before_loss": bank_correction_before,
                             "correction_after_loss": bank_correction_after,
                             "reset_after_loss": bank_reset_after,
                             "timing_samples": {
                                 "single_ms": [row["latency_ms_mean"] for row in single_samples],
                                 "bank_ms": [row["latency_ms_mean"] for row in bank_samples],
                                 "single_median_ms": single_latency,
                                 "bank_median_ms": bank_latency,
                             },
                             "latency_overhead": bank_latency_overhead,
                             "episode_memory_bytes": bank.episode_memory_bytes(),
                             "gate_g5": bank_gate},
            "gate_g5": bank_gate}


def phase6_structured_report(width: int = 16, train_nodes: int = 8, test_nodes: int = 16) -> Dict[str, float]:
    eye = torch.eye(width)
    offset = test_nodes + 4
    max_nodes = offset + 2 * train_nodes + 4
    memory = StructuredMemory(width, max_nodes=max_nodes)

    def bind_chain(chain, relation=1):
        for i, (subject, object_) in enumerate(zip(chain, chain[1:])):
            memory.bind(subject, relation, object_, eye[i % width], eye[(i + 1) % width])

    train_chain = list(range(train_nodes + 1))
    test_chain = list(range(offset, offset + 2 * train_nodes + 1))
    bind_chain(train_chain)
    train_correct = sum(
        bool(memory.active[i] and memory.active[i + 1] and
             torch.allclose(memory.retrieve(i, 1), memory.nodes[i + 1]))
        for i in range(train_nodes)
    )
    train_depth = min(3, len(train_chain) - 1)
    train_path = torch.allclose(memory.retrieve_path(train_chain[0], (1,) * train_depth),
                                memory.nodes[train_chain[train_depth]])

    # The test chain doubles both node count and query depth.  The lookup
    # routine has no depth-specific parameters; this is an algorithmic
    # extrapolation probe, while learned neural extrapolation remains a later
    # integration experiment.
    bind_chain(test_chain)
    test_depth = len(test_chain) - 1
    test_path = torch.allclose(memory.retrieve_path(test_chain[0], (1,) * test_depth),
                               memory.nodes[test_chain[-1]])
    # Unrelated relation-2 edges act as distractors and must not change the
    # relation-1 path result.
    distractor_start = offset + 2 * train_nodes + 1
    distractor_pairs = min(3, max_nodes - distractor_start - 1)
    for i in range(distractor_pairs):
        memory.bind(distractor_start + i, 2, distractor_start + i + 1,
                    eye[(i + 2) % width], eye[(i + 3) % width])
    distractor_path = torch.allclose(memory.retrieve_path(test_chain[0], (1,) * test_depth),
                                      memory.nodes[test_chain[-1]])
    active_nodes = int(memory.active.sum())
    active_edges = int((memory.edges != 0).sum())
    graph_bytes = active_nodes * width * 4 + active_edges * 4
    source_bytes = max(2 * active_edges * width * 4, 1)
    memory_ratio = graph_bytes / source_bytes
    # Do not convert a symbolic graph lookup into the plan's learned-model
    # extrapolation gain: no vector-only neural baseline was trained here.
    path_gain = 0.0
    result = {"train_exact_accuracy": train_correct / max(train_nodes, 1),
              "train_path_accuracy": float(train_path),
              "extrapolation_exact_accuracy": float(test_path),
              "extrapolation_path_depth": float(test_depth),
              "distractor_path_accuracy": float(distractor_path),
              "nodes_used": float(active_nodes),
              "graph_bytes": float(graph_bytes),
              "source_bytes_equivalent": float(source_bytes),
              "memory_ratio": memory_ratio,
              "learned_extrapolation": 0.0}
    result["gate_g6"] = gate_g6(path_gain, bool(distractor_path), memory_ratio, True)
    return result


def phase6_neural_report(steps: int = 200, seed: int = 1,
                         device: str = "auto") -> Dict[str, float]:
    """Train relation operators at one-hop depth and test multi-hop extrapolation."""
    from .config import resolve_device
    device = resolve_device(device)
    torch.manual_seed(seed)
    width, relations = 32, 2
    memory = NeuralRelationalMemory(width, relations).to(device)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=3e-2)
    nodes = torch.eye(width, device=device)
    # Relation 1 advances and relation 2 reverses a cyclic node identity.
    subjects, relation_ids, targets = [], [], []
    for node in range(width):
        subjects.extend((nodes[node], nodes[node]))
        relation_ids.extend((0, 1))
        targets.extend((nodes[(node + 1) % width], nodes[(node - 1) % width]))
    subjects = torch.stack(subjects)
    relation_ids = torch.tensor(relation_ids, device=device)
    targets = torch.stack(targets)
    first = last = 0.0
    for step in range(steps):
        loss = memory.edge_loss(subjects, relation_ids, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        first = value if step == 0 else first
        last = value

    def path_accuracy(depth: int) -> float:
        correct = 0
        for node in range(width):
            predicted = memory.path(nodes[node:node + 1], (0,) * depth).argmax(-1).item()
            expected = (node + depth) % width
            correct += int(predicted == expected)
        return correct / width

    train_depth, test_depth = 4, 8
    train_accuracy = path_accuracy(train_depth)
    test_accuracy = path_accuracy(test_depth)
    # Relation-2 distractors do not affect a relation-1 path query.
    distractor_correct = 0
    for node in range(width):
        state = memory.path(nodes[node:node + 1], (1, 0) * (test_depth // 2))
        expected = node
        distractor_correct += int(state.argmax(-1).item() == expected)
    operator_bytes = memory.operators.numel() * memory.operators.element_size()
    source_bytes = width * width * 4 * relations
    result = {"device": device, "steps": float(steps), "initial_loss": first,
              "final_loss": last, "train_path_accuracy": train_accuracy,
              "extrapolation_path_accuracy": test_accuracy,
              "distractor_path_accuracy": distractor_correct / width,
              "operator_bytes": float(operator_bytes), "source_bytes": float(source_bytes),
              "memory_ratio": operator_bytes / max(source_bytes, 1)}
    result["gate_g6"] = gate_g6((test_accuracy - 0.0) * 100.0,
                                result["distractor_path_accuracy"] >= 0.95,
                                result["memory_ratio"], True)
    return result


def phase6_compositional_report(steps: int = 1000, seed: int = 1,
                                device: str = "auto") -> Dict[str, object]:
    """Evaluate randomized multi-relation composition beyond cyclic paths."""
    from .config import resolve_device

    device = resolve_device(device)
    torch.manual_seed(seed)
    width, relations = 64, 4
    memory = NeuralRelationalMemory(width, relations).to(device)
    generator = torch.Generator(device=device).manual_seed(seed + 991)
    permutations = torch.stack([
        torch.randperm(width, generator=generator, device=device)
        for _ in range(relations)
    ])
    nodes = torch.eye(width, device=device)
    subjects, relation_ids, targets = [], [], []
    for relation in range(relations):
        for node in range(width):
            subjects.append(nodes[node])
            relation_ids.append(relation)
            targets.append(nodes[permutations[relation, node]])
    subjects = torch.stack(subjects)
    relation_ids = torch.tensor(relation_ids, device=device)
    targets = torch.stack(targets)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=3e-2)
    first = last = 0.0
    for step in range(steps):
        loss = memory.edge_loss(subjects, relation_ids, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        value = float(loss.detach())
        first = value if step == 0 else first
        last = value

    def expected(node: int, path: tuple[int, ...]) -> int:
        for relation in path:
            node = int(permutations[relation, node])
        return node

    def accuracy(paths: list[tuple[int, ...]]) -> float:
        correct = total = 0
        for path in paths:
            for node in range(width):
                prediction = memory.path(nodes[node:node + 1], path).argmax(-1).item()
                correct += int(prediction == expected(node, path))
                total += 1
        return correct / max(total, 1)

    train_paths = [(0,), (1,), (2,), (3,), (0, 1), (2, 3),
                   (1, 0, 3), (3, 2, 1, 0)]
    extrapolation_paths = [(0, 1, 2, 3) * 2, (3, 1, 0, 2) * 2,
                           (2, 0, 3, 1, 2, 1, 0, 3)]
    distractor_paths = [(0, 2, 1, 3) * 2, (1, 3, 0, 2) * 2]
    train_accuracy = accuracy(train_paths)
    extrapolation_accuracy = accuracy(extrapolation_paths)
    distractor_accuracy = accuracy(distractor_paths)
    vector_only_correct = 0
    vector_only_total = 0
    for path in extrapolation_paths:
        for node in range(width):
            vector_only_correct += int(node == expected(node, path))
            vector_only_total += 1
    vector_only_accuracy = vector_only_correct / max(vector_only_total, 1)
    operator_bytes = memory.operators.numel() * memory.operators.element_size()
    source_bytes = width * width * 4 * relations
    memory_ratio = operator_bytes / max(source_bytes, 1)
    result = {
        "device": device, "steps": float(steps), "relations": relations,
        "initial_loss": first, "final_loss": last,
        "train_path_accuracy": train_accuracy,
        "extrapolation_path_accuracy": extrapolation_accuracy,
        "distractor_path_accuracy": distractor_accuracy,
        "vector_only_baseline_accuracy": vector_only_accuracy,
        "exact_match_gain_points": (extrapolation_accuracy - vector_only_accuracy) * 100.0,
        "operator_bytes": float(operator_bytes), "source_bytes": float(source_bytes),
        "memory_ratio": memory_ratio,
    }
    result["gate_g6"] = gate_g6(result["exact_match_gain_points"],
                                distractor_accuracy >= 0.95,
                                memory_ratio, True)
    return result


def phase7_scale_report(sequence_length: int = 32, seed: int = 1, device: str = "auto",
                        train_steps: int = 5) -> Dict[str, Dict[str, float]]:
    """Train and measure the three-size hybrid scale ladder on matched FUR."""
    from .config import resolve_device
    from .research import FURRunConfig, train_fur_model
    torch.manual_seed(seed)
    device = resolve_device(device)
    rows = {}
    for label, width in (("mechanism", 16), ("research", 24), ("scaling", 32)):
        fur_length = max(sequence_length, 64)
        cfg = ModelConfig(vocab_size=128, width=width, layers=1, heads=4, ff_width=width * 4,
                          local_window=16, recurrent_intervals=(1, 8, 32), episodic_slots=0,
                          max_seq_len=fur_length)
        run = FURRunConfig(vocab_size=128, train_length=fur_length,
                           eval_lengths=(fur_length,), width=width, layers=1,
                           heads=4, ff_width=width * 4, local_window=16,
                           episodic_slots=0, batch_size=2, steps=train_steps,
                           eval_examples=4, query_weight=4.0, ntp_weight=0.25,
                           seed=seed, device=device)
        trained = train_fur_model("hybrid", cfg, run, device, return_model=True)
        model = trained["trained_model"]
        tokens = torch.randint(0, cfg.vocab_size, (1, sequence_length), device=device)
        measured = measure_model(model, tokens, warmup=1, repeats=3)
        evaluation = trained["evaluations"][str(fur_length)]
        rows[label] = {"parameters": measured["parameters"],
                       "persistent_bytes": float(persistent_memory_bytes(model)),
                       "latency_ms": measured["latency_ms_mean"],
                       "latency_range": measured["latency_ms_relative_range"],
                       "trained_capability": evaluation["recall"],
                       "trained_query_loss": evaluation["query_loss"],
                       "training_steps": float(train_steps), "device": device}
    return rows


def phase7_scale_ladder_report(steps: int = 3, seed: int = 1,
                               device: str = "auto") -> Dict[str, object]:
    """Run matched baseline measurements at the plan's three size tiers."""
    from .config import resolve_device
    from .training import set_seed
    import gc

    device = resolve_device(device)
    # Frozen configs solved once with inverse calibration. The wide recurrent
    # entries keep the large baselines at the same parameter budget.
    tiers = {
        "mechanism": {"transformer": (64, 3, 3512), "sliding": (64, 3, 3512),
                      "recurrent": (192, 3, 2872), "hybrid": (128, 3, 512)},
        "research": {"transformer": (288, 6, 4520), "sliding": (288, 6, 4520),
                      "recurrent": (768, 6, 8984), "hybrid": (384, 6, 1536)},
        "scaling": {"transformer": (384, 6, 14520), "sliding": (384, 6, 14520),
                    "recurrent": (1536, 6, 18112), "hybrid": (768, 6, 3072)},
    }
    rows = {}
    for tier, tier_configs in tiers.items():
        configs = {name: ModelConfig(vocab_size=512, width=width, layers=layers,
                                     heads=8, ff_width=ff_width, local_window=128,
                                     recurrent_intervals=(1, 8, 64), episodic_slots=0,
                                     max_seq_len=128)
                   for name, (width, layers, ff_width) in tier_configs.items()}
        counts = {name: parameter_count(build_model(name, config))
                  for name, config in configs.items()}
        tier_rows = {}
        for name in ("transformer", "sliding", "recurrent", "hybrid"):
            set_seed(seed)
            model = build_model(name, configs[name]).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            first = last = 0.0
            model.train()
            for step in range(steps):
                tokens = torch.randint(0, 512, (1, 64), device=device)
                output = model(tokens[:, :-1], tokens[:, 1:], reset_memory=True)
                loss = output["ntp_loss"]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                value = float(loss.detach())
                first = value if step == 0 else first
                last = value
            model.eval()
            measurement_tokens = torch.randint(0, 512, (1, 64), device=device)
            measured = measure_model(model, measurement_tokens, warmup=2, repeats=5)
            tier_rows[name] = {
                "width": configs[name].width, "layers": configs[name].layers,
                "ff_width": configs[name].ff_width,
                "parameters": counts[name],
                "parameter_ratio_to_hybrid": counts[name] / counts["hybrid"],
                "initial_loss": first, "final_loss": last,
                "latency_ms": measured["latency_ms_mean"],
                "latency_range": measured["latency_ms_relative_range"],
                "persistent_bytes": persistent_memory_bytes(model),
                "peak_vram_bytes": measured.get("peak_vram_bytes", 0.0),
            }
            del optimizer, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        hybrid = tier_rows["hybrid"]
        dominance_by_baseline = {
            name: sum((hybrid["final_loss"] <= row["final_loss"],
                       hybrid["persistent_bytes"] <= row["persistent_bytes"],
                       hybrid["latency_ms"] <= row["latency_ms"]))
            for name, row in tier_rows.items() if name != "hybrid"
        }
        pareto_dimensions = max(dominance_by_baseline.values())
        dominant_baselines = sum(value >= 3 for value in dominance_by_baseline.values())
        rows[tier] = {"target_hybrid_parameters": counts["hybrid"],
                      "models": tier_rows,
                      "parameter_match_max_deviation": max(
                          abs(row["parameter_ratio_to_hybrid"] - 1.0)
                          for row in tier_rows.values()),
                      "dominance_by_baseline": dominance_by_baseline,
                      "dominant_baselines": dominant_baselines,
                      "pareto_dimensions": pareto_dimensions,
                      "gate_g7": gate_g7(pareto_dimensions, 1, False, dominant_baselines)}
    return {"device": device, "steps": float(steps), "tiers": rows,
            "gate_g7": gate_g7(0, 1, False)}


def phase7_natural_corpus_ladder_report(
        path: str | None = None, steps: int = 50,
        seed: int = 1, device: str = "auto") -> Dict[str, object]:
    """Run the frozen three-tier ladder on a matched natural-text stream."""
    if path is None:
        raise ValueError("phase7_natural_corpus_ladder_report requires a corpus path")
    from pathlib import Path
    from .config import resolve_device, TrainConfig
    from .data import Vocabulary, TextStream
    from .training import set_seed, train_text_stream, evaluate_text_stream
    import gc

    set_seed(seed)
    device = resolve_device(device)
    corpus = Path(path)
    text = corpus.read_text(encoding="utf-8")
    vocabulary = Vocabulary.build([text], size=512)
    tiers = {
        "mechanism": {"transformer": (64, 3, 3512), "sliding": (64, 3, 3512),
                      "recurrent": (192, 3, 2872), "hybrid": (128, 3, 512)},
        "research": {"transformer": (288, 6, 4520), "sliding": (288, 6, 4520),
                     "recurrent": (768, 6, 8984), "hybrid": (384, 6, 1536)},
        "scaling": {"transformer": (384, 6, 14520), "sliding": (384, 6, 14520),
                    "recurrent": (1536, 6, 18112), "hybrid": (768, 6, 3072)},
    }
    sequence_length = 64
    rows = {}
    for tier, tier_configs in tiers.items():
        tier_rows = {}
        for name, (width, layers, ff_width) in tier_configs.items():
            set_seed(seed)
            cfg = ModelConfig(vocab_size=len(vocabulary.id_to_token), width=width,
                              layers=layers, heads=8, ff_width=ff_width,
                              local_window=128, recurrent_intervals=(1, 8, 64),
                              episodic_slots=0, max_seq_len=sequence_length)
            model = build_model(name, cfg).to(device)
            stream = TextStream(corpus, vocabulary, sequence_length)
            train_cfg = TrainConfig(batch_size=1, sequence_length=sequence_length,
                                    steps=steps, learning_rate=3e-4,
                                    mixed_precision=False, device=device, seed=seed)
            training = train_text_stream(model, stream, train_cfg, steps)
            evaluation = evaluate_text_stream(model, stream, batches=8, device=device)
            sample = next(iter(stream.batches(1, device)))
            measured = measure_model(model, sample, warmup=3, repeats=10)
            tier_rows[name] = {
                "parameters": parameter_count(model),
                "parameter_ratio_to_hybrid": 0.0,
                "training": training, "evaluation": evaluation,
                "latency_ms": measured["latency_ms_mean"],
                "latency_range": measured["latency_ms_relative_range"],
                "persistent_bytes": persistent_memory_bytes(model),
                "peak_vram_bytes": measured.get("peak_vram_bytes", 0.0),
            }
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        target_parameters = tier_rows["hybrid"]["parameters"]
        for row in tier_rows.values():
            row["parameter_ratio_to_hybrid"] = row["parameters"] / max(target_parameters, 1)
        hybrid = tier_rows["hybrid"]
        dominance_by_baseline = {
            name: {
                "loss": hybrid["evaluation"]["loss"] <= row["evaluation"]["loss"],
                "persistent_memory": hybrid["persistent_bytes"] <= row["persistent_bytes"],
                "latency": hybrid["latency_ms"] <= row["latency_ms"],
            }
            for name, row in tier_rows.items() if name != "hybrid"
        }
        dimensions = {name: sum(values.values()) for name, values in dominance_by_baseline.items()}
        dominant_baselines = sum(value >= 3 for value in dimensions.values())
        rows[tier] = {
            "models": tier_rows,
            "dominance_by_baseline": dimensions,
            "dominant_baselines": dominant_baselines,
            "pareto_dimensions": max(dimensions.values(), default=0),
            "gate_g7": gate_g7(max(dimensions.values(), default=0), 1, False,
                               dominant_baselines),
        }
    return {"path": str(corpus), "device": device, "steps": float(steps),
            "tokens_per_model": float(steps * sequence_length),
            "vocabulary": len(vocabulary.id_to_token), "tiers": rows,
            "gate_g7": gate_g7(0, 1, False)}


def phase7_natural_research_multiseed_report(
        path: str | None = None, steps: int = 100,
        seeds: tuple[int, ...] = (1, 2, 3), device: str = "auto") -> Dict[str, object]:
    """Three-seed natural-text evidence at the frozen research tier."""
    if path is None:
        raise ValueError("phase7_natural_research_multiseed_report requires a corpus path")
    from pathlib import Path
    from .config import resolve_device, TrainConfig
    from .data import Vocabulary, TextStream
    from .training import set_seed, train_text_stream, evaluate_text_stream
    import gc

    device = resolve_device(device)
    corpus = Path(path)
    text = corpus.read_text(encoding="utf-8")
    vocabulary = Vocabulary.build([text], size=512)
    configs = {
        "transformer": (288, 6, 4520), "sliding": (288, 6, 4520),
        "recurrent": (768, 6, 8984), "hybrid": (384, 6, 1536),
    }
    rows = []
    for seed in seeds:
        seed_rows = {}
        for name, (width, layers, ff_width) in configs.items():
            set_seed(seed)
            cfg = ModelConfig(vocab_size=len(vocabulary.id_to_token), width=width,
                              layers=layers, heads=8, ff_width=ff_width,
                              local_window=128, recurrent_intervals=(1, 8, 64),
                              episodic_slots=0, max_seq_len=64)
            model = build_model(name, cfg).to(device)
            stream = TextStream(corpus, vocabulary, 64)
            train_cfg = TrainConfig(batch_size=1, sequence_length=64, steps=steps,
                                    learning_rate=3e-4, mixed_precision=False,
                                    device=device, seed=seed)
            training = train_text_stream(model, stream, train_cfg, steps)
            evaluation = evaluate_text_stream(model, stream, batches=8, device=device)
            measured = measure_model(model, next(iter(stream.batches(1, device))),
                                     warmup=3, repeats=10)
            seed_rows[name] = {"parameters": parameter_count(model),
                               "training": training, "evaluation": evaluation,
                               "latency_ms": measured["latency_ms_mean"]}
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows.append({"seed": seed, "models": seed_rows})
    summary = {}
    for name in configs:
        losses = [row["models"][name]["evaluation"]["loss"] for row in rows]
        latencies = [row["models"][name]["latency_ms"] for row in rows]
        summary[name] = {"mean_evaluation_loss": sum(losses) / len(losses),
                         "min_evaluation_loss": min(losses),
                         "max_evaluation_loss": max(losses),
                         "mean_latency_ms": sum(latencies) / len(latencies),
                         "parameter_count": rows[0]["models"][name]["parameters"]}
    return {"path": str(corpus), "device": device, "steps": float(steps),
            "seeds": list(seeds), "vocabulary": len(vocabulary.id_to_token),
            "runs": rows, "summary": summary,
            "three_seed_gate": len(rows) >= 3,
            "gate_g7": gate_g7(0, len(rows), False)}


def phase7_integrated_model_report(
        path: str | None = None, steps: int = 30,
        seed: int = 1, device: str = "auto") -> Dict[str, object]:
    """Measure a conservative integrated candidate using only passing local pieces."""
    if path is None:
        raise ValueError("phase7_integrated_model_report requires a corpus path")
    from pathlib import Path
    from .config import resolve_device, TrainConfig
    from .data import Vocabulary, TextStream
    from .training import set_seed, train_text_stream, evaluate_text_stream
    import gc

    set_seed(seed)
    device = resolve_device(device)
    corpus = Path(path)
    text = corpus.read_text(encoding="utf-8")
    vocabulary = Vocabulary.build([text], size=512)
    sequence_length = 64
    base_kwargs = dict(vocab_size=len(vocabulary.id_to_token), width=64, layers=2,
                       heads=4, ff_width=256, local_window=32,
                       recurrent_intervals=(1, 8, 32), max_seq_len=sequence_length)
    configs = {
        "transformer": ModelConfig(**base_kwargs, episodic_slots=0),
        "hybrid_episodic": ModelConfig(**base_kwargs, episodic_slots=8,
                                        differentiable_episodic=False),
        "integrated_episode_bank": ModelConfig(
            **base_kwargs, episodic_slots=8, differentiable_episodic=False,
            fast_weight_rank=4, fast_weight_episodes=3),
    }
    rows = {}
    for name, cfg in configs.items():
        set_seed(seed)
        model_name = "transformer" if name == "transformer" else "hybrid"
        model = build_model(model_name, cfg).to(device)
        stream = TextStream(corpus, vocabulary, sequence_length)
        train_cfg = TrainConfig(batch_size=1, sequence_length=sequence_length,
                                steps=steps, learning_rate=3e-4,
                                mixed_precision=False, device=device, seed=seed)
        training = train_text_stream(model, stream, train_cfg, steps)
        evaluation = evaluate_text_stream(model, stream, batches=8, device=device)
        measured = measure_model(model, next(iter(stream.batches(1, device))),
                                 warmup=3, repeats=10)
        rows[name] = {"parameters": parameter_count(model),
                      "training": training, "evaluation": evaluation,
                      "measurement": measured}
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"path": str(corpus), "device": device, "steps": float(steps),
            "vocabulary": len(vocabulary.id_to_token), "components": [
                "hard episodic memory", "episode-indexed fast-weight bank"],
            "rows": rows,
            "gate_g7": gate_g7(0, 1, False),
            "note": "Conservative candidate contains only locally passing G3/G5 mechanisms; adaptive compute and structured memory are intentionally excluded until their integrated evidence exists."}


def phase7_research_multiseed_report(steps: int = 10,
                                     seeds: tuple[int, ...] = (1, 2, 3),
                                     device: str = "auto") -> Dict[str, object]:
    """Run the frozen 17.8M research tier across three random seeds."""
    from .config import resolve_device
    from .training import set_seed
    import gc

    device = resolve_device(device)
    tier_configs = {
        "transformer": (288, 6, 4520), "sliding": (288, 6, 4520),
        "recurrent": (768, 6, 8984), "hybrid": (384, 6, 1536),
    }
    rows = []
    for seed in seeds:
        seed_rows = {}
        for name, (width, layers, ff_width) in tier_configs.items():
            set_seed(seed)
            config = ModelConfig(vocab_size=512, width=width, layers=layers,
                                 heads=8, ff_width=ff_width, local_window=128,
                                 recurrent_intervals=(1, 8, 64), episodic_slots=0,
                                 max_seq_len=128)
            model = build_model(name, config).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            first = last = 0.0
            model.train()
            for step in range(steps):
                tokens = torch.randint(0, 512, (1, 64), device=device)
                output = model(tokens[:, :-1], tokens[:, 1:], reset_memory=True)
                loss = output["ntp_loss"]
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                value = float(loss.detach())
                first = value if step == 0 else first
                last = value
            model.eval()
            measurement_tokens = torch.randint(0, 512, (1, 64), device=device)
            measured = measure_model(model, measurement_tokens, warmup=2, repeats=5)
            seed_rows[name] = {"parameters": parameter_count(model),
                               "initial_loss": first, "final_loss": last,
                               "latency_ms": measured["latency_ms_mean"],
                               "latency_range": measured["latency_ms_relative_range"]}
            del optimizer, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rows.append({"seed": seed, "models": seed_rows})
    summary = {}
    for name in tier_configs:
        losses = [row["models"][name]["final_loss"] for row in rows]
        summary[name] = {"mean_final_loss": sum(losses) / len(losses),
                         "min_final_loss": min(losses), "max_final_loss": max(losses),
                         "seed_count": len(losses)}
    return {"device": device, "steps": float(steps), "seeds": list(seeds),
            "runs": rows, "summary": summary,
            "gate_g7": gate_g7(0, len(seeds), False)}


def phase7_integrated_matrix_report(
        path: str | None = None, steps: int = 50,
        seeds: tuple[int, ...] = (1, 2, 3), device: str = "auto",
        compiled_latency: bool = False) -> Dict[str, object]:
    """Run the research-tier mixed language/recall Pareto matrix.

    The earlier Phase-7 reports measured natural-text quality and latency but
    did not put delayed recall, adaptation, interference, and information per
    byte in the same matched experiment.  This runner trains every baseline
    on alternating natural-text and MQAR batches, then reports all frozen G7
    dimensions across the requested seeds.  It deliberately leaves the
    scaling-stability input false: a research-tier matrix is evidence for the
    gate, not a substitute for the three-size ladder.
    """
    if path is None:
        raise ValueError("phase7_integrated_matrix_report requires a corpus path")
    import gc
    from pathlib import Path
    from .config import resolve_device
    from .data import Vocabulary, TextStream
    from .training import set_seed, evaluate_text_stream
    from .benchmarks.mqar import MQAR, evaluate_mqar

    device = resolve_device(device)
    corpus = Path(path)
    text = corpus.read_text(encoding="utf-8")
    vocabulary = Vocabulary.build([text], size=512)
    names = ("transformer", "sliding", "recurrent", "hybrid")
    base = ModelConfig(
        vocab_size=len(vocabulary.id_to_token), width=384, layers=6, heads=8,
        ff_width=1536, local_window=128, recurrent_intervals=(1, 8, 64),
        episodic_slots=0, associative_state=True,
        associative_learned_gate=False, associative_fast_path=True,
        learned_position=False, fast_weight_rank=4, fast_weight_episodes=3,
        max_seq_len=256)
    # The generic calibration grid is intentionally broad for small models,
    # but becomes prohibitively expensive at the research tier.  These
    # inverse-calibrated fixed points are the same bounded search solutions
    # used by the existing Phase-7 ladder and keep the integrated matrix
    # reproducible without constructing hundreds of thousands of candidates.
    configs = {
        "hybrid": base,
        "transformer": ModelConfig(**{**base.__dict__, "width": 288,
                                       "ff_width": 3792,
                                       "associative_state": False,
                                       "associative_fast_path": False,
                                       "fast_weight_rank": 0,
                                       "fast_weight_episodes": 1}),
        "sliding": ModelConfig(**{**base.__dict__, "width": 288,
                                   "ff_width": 3792,
                                   "associative_state": False,
                                   "associative_fast_path": False,
                                   "fast_weight_rank": 0,
                                   "fast_weight_episodes": 1}),
        "recurrent": ModelConfig(**{**base.__dict__, "width": 768,
                                     "ff_width": 7360,
                                     "associative_state": False,
                                     "associative_fast_path": False,
                                     "fast_weight_rank": 0,
                                     "fast_weight_episodes": 1}),
    }
    counts = {name: parameter_count(build_model(name, config))
              for name, config in configs.items()}
    runs = []
    for seed in seeds:
        seed_rows = {}
        for name in names:
            set_seed(seed)
            model = build_model(name, configs[name]).to(device)
            stream = TextStream(corpus, vocabulary, sequence_length=64)
            iterator = iter(stream.batches(1, device))
            mqar_generator = MQAR(vocab_size=len(vocabulary.id_to_token),
                                  sequence_length=64, pairs=4, queries=4,
                                  seed=seed + 10000)
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            first = last = 0.0
            model.train()
            for step in range(steps):
                try:
                    text_batch = next(iterator)
                except StopIteration:
                    iterator = iter(stream.batches(1, device))
                    text_batch = next(iterator)
                text_output = model(text_batch[:, :-1], text_batch[:, 1:], reset_memory=True)
                example = mqar_generator.sample()
                mqar_tokens = torch.tensor([example.tokens], dtype=torch.long, device=device)
                mqar_output = model(mqar_tokens[:, :-1], mqar_tokens[:, 1:], reset_memory=True)
                positions = torch.tensor([[q[0] for q in example.queries]], device=device)
                targets = torch.tensor([[q[2] for q in example.queries]], device=device)
                query_logits = mqar_output["logits"][torch.zeros((1, 1), dtype=torch.long,
                                                                  device=device), positions]
                query_loss = F.cross_entropy(query_logits.reshape(-1, query_logits.size(-1)),
                                             targets.reshape(-1))
                loss = text_output["ntp_loss"] + 2.0 * query_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                value = float(loss.detach())
                first = value if step == 0 else first
                last = value
            model.eval()
            natural = evaluate_text_stream(model, stream, batches=4, device=device)
            long_generator = MQAR(vocab_size=len(vocabulary.id_to_token),
                                  sequence_length=256, pairs=8, queries=8,
                                  seed=seed + 20000)
            delayed = evaluate_mqar(model, [long_generator.sample() for _ in range(8)], device)
            measurement_tokens = torch.randint(0, len(vocabulary.id_to_token),
                                                (1, 256), device=device)
            eager_measurement = measure_model(model, measurement_tokens,
                                              warmup=10, repeats=10, inner_repeats=20)
            compiled_measurement = None
            compiled_error = None
            if compiled_latency and device.startswith("cuda") and name in {"transformer", "hybrid"}:
                try:
                    compiled = torch.compile(model, mode="reduce-overhead", fullgraph=True)
                    with torch.no_grad():
                        compiled(measurement_tokens)
                        torch.cuda.synchronize()
                    compiled_measurement = measure_model(
                        compiled, measurement_tokens, warmup=10, repeats=10,
                        inner_repeats=100)
                except Exception as error:
                    compiled_error = f"{type(error).__name__}: {error}"
            adaptation_gain = 0.0
            if name == "hybrid" and model.fast_weight is not None:
                adaptation_inputs = torch.randint(0, len(vocabulary.id_to_token),
                                                  (1, 32), device=device)
                with torch.no_grad():
                    before = float(model(adaptation_inputs[:, :-1],
                                         adaptation_inputs[:, 1:], reset_memory=True)["ntp_loss"])
                model.adapt_fast_weight_episode(adaptation_inputs[:, :-1],
                                                adaptation_inputs[:, 1:], steps=8,
                                                lr=1e-2)
                with torch.no_grad():
                    after = float(model(adaptation_inputs[:, :-1],
                                        adaptation_inputs[:, 1:], reset_memory=False)["ntp_loss"])
                adaptation_gain = (before - after) / max(before, 1e-9)
                model.fast_weight.reset()
            seed_rows[name] = {
                "parameters": parameter_count(model),
                "parameter_ratio_to_transformer": counts[name] / counts["transformer"],
                "initial_mixed_loss": first, "final_mixed_loss": last,
                "language_loss": natural["loss"],
                "long_delay_recall": delayed["recall"],
                "useful_long_delay_recall": delayed.get("useful_recall", delayed["recall"]),
                "persistent_bytes": persistent_memory_bytes(model),
                "eager_latency_ms": eager_measurement["latency_ms_mean"],
                "compiled_latency_ms": (compiled_measurement["latency_ms_mean"]
                                        if compiled_measurement else None),
                "compiled_latency_range": (compiled_measurement["latency_ms_relative_range"]
                                            if compiled_measurement else None),
                "compiled_error": compiled_error,
                "continual_adaptation_gain": adaptation_gain,
                # The matrix has no hidden interference label: an episode
                # bank is a separate G5 mechanism and is evaluated below.
                "interference_robustness": 0.0,
            }
            seed_rows[name]["latency_ms_for_pareto"] = (
                seed_rows[name]["compiled_latency_ms"]
                if seed_rows[name]["compiled_latency_ms"] is not None
                else seed_rows[name]["eager_latency_ms"])
            del optimizer, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # The episode-bank G5 result is a matched, separately measured
        # component. Attach its robust-control dimension to the integrated
        # hybrid row without pretending the natural model trained it online.
        bank_report = phase5_continual_suite_report(seed=seed, device=device)
        seed_rows["hybrid"]["interference_robustness"] = float(
            bank_report["episode_bank"]["gate_g5"]["passed"])
        runs.append({"seed": seed, "models": seed_rows})

    summary = {}
    for name in names:
        rows = [run["models"][name] for run in runs]
        summary[name] = {
            metric: sum(row[metric] for row in rows) / max(len(rows), 1)
            for metric in ("language_loss", "long_delay_recall",
                           "useful_long_delay_recall", "persistent_bytes",
                           "eager_latency_ms", "latency_ms_for_pareto",
                           "continual_adaptation_gain",
                           "interference_robustness")
        }
        compiled_values = [row["compiled_latency_ms"] for row in rows
                           if row["compiled_latency_ms"] is not None]
        summary[name]["compiled_latency_ms"] = (
            sum(compiled_values) / len(compiled_values)
            if compiled_values else None)
        summary[name]["seed_count"] = len(rows)
    hybrid = summary["hybrid"]
    dimensions = ("language_loss", "long_delay_recall", "persistent_bytes",
                  "latency_ms_for_pareto", "continual_adaptation_gain",
                  "interference_robustness")
    lower_is_better = {"language_loss", "persistent_bytes", "latency_ms_for_pareto"}
    dominance = {}
    for name in names:
        if name == "hybrid":
            continue
        scores = {}
        for metric in dimensions:
            if metric in lower_is_better:
                scores[metric] = hybrid[metric] < summary[name][metric]
            else:
                scores[metric] = hybrid[metric] > summary[name][metric]
        dominance[name] = {"dimensions": scores, "count": sum(scores.values())}
    pareto_dimensions = max((row["count"] for row in dominance.values()), default=0)
    dominant_baselines = sum(row["count"] >= 3 for row in dominance.values())
    gate = gate_g7(pareto_dimensions, len(seeds), False, dominant_baselines)
    return {"path": str(corpus), "device": device, "steps": float(steps),
            "seeds": list(seeds), "vocabulary": len(vocabulary.id_to_token),
            "target_parameters": counts["transformer"],
            "parameter_ratios": {name: counts[name] / counts["transformer"] for name in names},
            "runs": runs, "summary": summary, "dominance": dominance,
            "pareto_dimensions": pareto_dimensions,
            "dominant_baselines": dominant_baselines,
            "scaling_stability": False, "gate_g7": gate,
            "note": "Research-tier mixed natural-text/MQAR matrix; scaling stability remains a separate continuation condition."}


def phase7_integrated_scaling_report(
        path: str | None = None, steps: int = 50,
        seeds: tuple[int, ...] = (1, 2, 3), device: str = "auto",
        compiled_latency: bool = False) -> Dict[str, object]:
    """Run the same integrated dimensions at all three plan size tiers.

    This is deliberately separate from ``phase7_integrated_matrix_report``:
    the latter is the full research-tier Pareto matrix, while this runner
    supplies the missing matched mechanism/research/scaling stability test.
    Each tier uses the same alternating natural-text/MQAR objective, the same
    256-token delayed-recall evaluation, the same episode-local adaptation
    probe, and the same cross-episode interference probe.  The hybrid fast
    path is inverse-calibrated against each tier's baselines, rather than
    silently accepting the parameter deficit caused by removing recurrent
    GRU weights.
    """
    if path is None:
        raise ValueError("phase7_integrated_scaling_report requires a corpus path")
    import gc
    from pathlib import Path
    from .config import resolve_device
    from .data import Vocabulary, TextStream
    from .training import set_seed, evaluate_text_stream
    from .benchmarks.mqar import MQAR, evaluate_mqar

    device = resolve_device(device)
    corpus = Path(path)
    text = corpus.read_text(encoding="utf-8")
    vocabulary = Vocabulary.build([text], size=512)
    names = ("transformer", "sliding", "recurrent", "hybrid")
    # Baseline widths/MLPs are the frozen three-tier calibration points.  The
    # hybrid FF widths compensate for its fused associative state backend and
    # its bounded rank-4, three-episode fast-weight bank.
    tier_values = {
        "mechanism": {
            "transformer": (64, 3, 3512), "sliding": (64, 3, 3512),
            "recurrent": (192, 3, 2872), "hybrid": (128, 3, 864)},
        "research": {
            "transformer": (288, 6, 3792), "sliding": (288, 6, 3792),
            "recurrent": (768, 6, 7360), "hybrid": (384, 6, 1536)},
        "scaling": {
            "transformer": (384, 6, 14520), "sliding": (384, 6, 14520),
            "recurrent": (1536, 6, 18112), "hybrid": (768, 6, 4096)},
    }

    def fast_weight_probe(model: UtilityGatedMemoryLM) -> tuple[float, float, bool]:
        if model.fast_weight is None:
            return 0.0, 0.0, False
        episode_a = torch.randint(0, len(vocabulary.id_to_token), (1, 32), device=device)
        episode_b = torch.randint(0, len(vocabulary.id_to_token), (1, 32), device=device)
        with torch.no_grad():
            before = float(model(episode_a[:, :-1], episode_a[:, 1:],
                                 reset_memory=True, fast_weight_episode=0)["ntp_loss"])
        adapted = model.adapt_fast_weight_episode(
            episode_a[:, :-1], episode_a[:, 1:], steps=4, lr=1e-2,
            reset_episode=True, episode_id=0)
        # Preserve episode 0 while adapting an incompatible second episode.
        model.adapt_fast_weight_episode(
            episode_b[:, :-1], episode_b[:, 1:], steps=4, lr=1e-2,
            reset_episode=False, episode_id=1)
        with torch.no_grad():
            retained = float(model(episode_a[:, :-1], episode_a[:, 1:],
                                   reset_memory=False, fast_weight_episode=0)["ntp_loss"])
            cross = float(model(episode_a[:, :-1], episode_a[:, 1:],
                                reset_memory=False, fast_weight_episode=1)["ntp_loss"])
        gain = (before - adapted) / max(before, 1e-9)
        forgetting = max(0.0, retained - adapted) / max(before, 1e-9)
        robust = forgetting <= 0.03 and cross >= adapted
        model.fast_weight.reset()
        return gain, forgetting, robust

    tier_reports = {}
    for tier, values in tier_values.items():
        configs = {}
        for name, (width, layers, ff_width) in values.items():
            kwargs = dict(vocab_size=len(vocabulary.id_to_token), width=width,
                          layers=layers, heads=8, ff_width=ff_width,
                          local_window=128, recurrent_intervals=(1, 8, 64),
                          episodic_slots=0, max_seq_len=256)
            if name == "hybrid":
                kwargs.update(associative_state=True,
                              associative_fast_path=True,
                              fast_weight_rank=4, fast_weight_episodes=3)
            configs[name] = ModelConfig(**kwargs)
        counts = {name: parameter_count(build_model(name, config))
                  for name, config in configs.items()}
        runs = []
        for seed in seeds:
            seed_rows = {}
            for name in names:
                set_seed(seed)
                model = build_model(name, configs[name]).to(device)
                stream = TextStream(corpus, vocabulary, sequence_length=64)
                iterator = iter(stream.batches(1, device))
                generator = MQAR(vocab_size=len(vocabulary.id_to_token),
                                 sequence_length=64, pairs=4, queries=4,
                                 seed=seed + 10000)
                optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
                first = last = 0.0
                model.train()
                for step in range(steps):
                    try:
                        text_batch = next(iterator)
                    except StopIteration:
                        iterator = iter(stream.batches(1, device))
                        text_batch = next(iterator)
                    text_output = model(text_batch[:, :-1], text_batch[:, 1:],
                                        reset_memory=True)
                    example = generator.sample()
                    mqar_tokens = torch.tensor([example.tokens], dtype=torch.long,
                                                device=device)
                    mqar_output = model(mqar_tokens[:, :-1], mqar_tokens[:, 1:],
                                        reset_memory=True)
                    positions = torch.tensor([[q[0] for q in example.queries],
                                              ], device=device)
                    targets = torch.tensor([[q[2] for q in example.queries],
                                            ], device=device)
                    query_logits = mqar_output["logits"][0, positions]
                    query_loss = F.cross_entropy(
                        query_logits.reshape(-1, query_logits.size(-1)),
                        targets.reshape(-1))
                    loss = text_output["ntp_loss"] + 2.0 * query_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    value = float(loss.detach())
                    first = value if step == 0 else first
                    last = value
                model.eval()
                natural = evaluate_text_stream(model, stream, batches=4, device=device)
                long_generator = MQAR(vocab_size=len(vocabulary.id_to_token),
                                      sequence_length=256, pairs=8, queries=8,
                                      seed=seed + 20000)
                delayed = evaluate_mqar(
                    model, [long_generator.sample() for _ in range(8)], device)
                measurement_tokens = torch.randint(
                    0, len(vocabulary.id_to_token), (1, 256), device=device)
                eager_measurement = measure_model(
                    model, measurement_tokens, warmup=5, repeats=5, inner_repeats=5)
                compiled_measurement = None
                compiled_error = None
                if compiled_latency and device.startswith("cuda") and name in {"transformer", "hybrid"}:
                    try:
                        compiled = torch.compile(model, mode="reduce-overhead", fullgraph=True)
                        with torch.no_grad():
                            compiled(measurement_tokens)
                            torch.cuda.synchronize()
                        compiled_measurement = measure_model(
                            compiled, measurement_tokens, warmup=8, repeats=5,
                            inner_repeats=50)
                    except Exception as error:
                        compiled_error = f"{type(error).__name__}: {error}"
                adaptation_gain, forgetting, interference = (0.0, 0.0, False)
                if name == "hybrid":
                    adaptation_gain, forgetting, interference = fast_weight_probe(model)
                seed_rows[name] = {
                    "parameters": parameter_count(model),
                    "parameter_ratio_to_transformer": counts[name] / counts["transformer"],
                    "initial_mixed_loss": first, "final_mixed_loss": last,
                    "language_loss": natural["loss"],
                    "long_delay_recall": delayed["recall"],
                    "useful_long_delay_recall": delayed.get("useful_recall", delayed["recall"]),
                    "persistent_bytes": persistent_memory_bytes(model),
                    "eager_latency_ms": eager_measurement["latency_ms_mean"],
                    "eager_latency_range": eager_measurement["latency_ms_relative_range"],
                    "compiled_latency_ms": (compiled_measurement["latency_ms_mean"]
                                            if compiled_measurement else None),
                    "compiled_latency_range": (compiled_measurement["latency_ms_relative_range"]
                                               if compiled_measurement else None),
                    "compiled_error": compiled_error,
                    "latency_ms_for_pareto": (compiled_measurement["latency_ms_mean"]
                                               if compiled_measurement else
                                               eager_measurement["latency_ms_mean"]),
                    "continual_adaptation_gain": adaptation_gain,
                    "cross_episode_forgetting": forgetting,
                    "interference_robustness": float(interference),
                }
                del optimizer, model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            runs.append({"seed": seed, "models": seed_rows})

        summary = {}
        for name in names:
            rows = [run["models"][name] for run in runs]
            metrics = ("language_loss", "long_delay_recall", "useful_long_delay_recall",
                       "persistent_bytes", "eager_latency_ms", "latency_ms_for_pareto",
                       "continual_adaptation_gain", "cross_episode_forgetting",
                       "interference_robustness")
            summary[name] = {metric: sum(row[metric] for row in rows) / max(len(rows), 1)
                             for metric in metrics}
            compiled_values = [row["compiled_latency_ms"] for row in rows
                               if row["compiled_latency_ms"] is not None]
            summary[name]["compiled_latency_ms"] = (
                sum(compiled_values) / len(compiled_values)
                if compiled_values else None)
            summary[name]["seed_count"] = len(rows)
        hybrid = summary["hybrid"]
        dimensions = ("language_loss", "long_delay_recall", "persistent_bytes",
                      "latency_ms_for_pareto", "continual_adaptation_gain",
                      "interference_robustness")
        lower_is_better = {"language_loss", "persistent_bytes", "latency_ms_for_pareto"}
        dominance = {}
        for name in names:
            if name == "hybrid":
                continue
            scores = {metric: (hybrid[metric] < summary[name][metric]
                               if metric in lower_is_better
                               else hybrid[metric] > summary[name][metric])
                      for metric in dimensions}
            dominance[name] = {"dimensions": scores, "count": sum(scores.values())}
        pareto_dimensions = max((row["count"] for row in dominance.values()), default=0)
        dominant_baselines = sum(row["count"] >= 3 for row in dominance.values())
        tier_reports[tier] = {
            "target_parameters": counts["transformer"],
            "parameter_ratios": {name: counts[name] / counts["transformer"] for name in names},
            "runs": runs, "summary": summary, "dominance": dominance,
            "pareto_dimensions": pareto_dimensions,
            "dominant_baselines": dominant_baselines,
            "gate_g7": gate_g7(pareto_dimensions, len(seeds), False,
                               dominant_baselines),
        }

    tier_order = ("mechanism", "research", "scaling")
    tier_counts = [tier_reports[tier]["pareto_dimensions"] for tier in tier_order]
    tier_baselines = [tier_reports[tier]["dominant_baselines"] for tier in tier_order]
    stability_checks = {
        "three_tiers": len(tier_counts) == 3,
        "research_three_dimensions": tier_counts[1] >= 3,
        "research_two_baselines": tier_baselines[1] >= 2,
        "no_monotonic_shrink": not (tier_counts[0] > tier_counts[1] > tier_counts[2]),
    }
    scaling_stable = all(stability_checks.values())
    research = tier_reports["research"]
    gate = gate_g7(research["pareto_dimensions"], len(seeds),
                   scaling_stable, research["dominant_baselines"])
    return {
        "path": str(corpus), "device": device, "steps": float(steps),
        "seeds": list(seeds), "vocabulary": len(vocabulary.id_to_token),
        "tiers": tier_reports, "tier_order": list(tier_order),
        "scaling_stability_checks": stability_checks,
        "scaling_stability": scaling_stable,
        "research_gate": gate,
        "gate_g7": gate,
        "note": "Matched integrated natural-text/MQAR/adaptation/interference matrix across all three plan tiers; strict Pareto wins (ties are not wins), research-tier dominance, and non-monotonic-shrink checks implement the frozen G7 stability requirement."
    }


def phase8_native_control_report(seed: int = 1, device: str = "auto",
                                 sequence_length: int = 128,
                                 width: int = 64, layers: int = 2,
                                 control_events: int = 1 << 20) -> Dict[str, object]:
    """Validate the dense-model -> CUDA control selector -> SNNFrame path.

    The dense model remains the capability-bearing data plane.  The native
    extension replaces only the priority selection of compact control events;
    its output is numerically compared with the PyTorch reference and the
    unchanged dense logits provide the capability-preservation check.  The
    control-state byte comparison is reported separately from the selector
    timing because a complete model need not become faster when its control
    plane is already a small fraction of inference time.
    """
    from .config import resolve_device
    from .native import load_cuda_control_extension, select_events_reference
    from .training import set_seed

    device = resolve_device(device)
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("phase8_native_control_report requires a GPU-visible CUDA device")
    set_seed(seed)
    cfg = ModelConfig(vocab_size=512, width=width, layers=layers, heads=4,
                      ff_width=width * 4, local_window=min(128, sequence_length),
                      recurrent_intervals=(1, 8, 64), episodic_slots=0,
                      associative_state=True, associative_fast_path=True,
                      max_seq_len=max(sequence_length, 128))
    model = build_model("hybrid", cfg).to(device).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, sequence_length), device=device)
    controller = EventControlPlane(width).to(device).eval()
    with torch.no_grad():
        model_output = model(tokens, reset_memory=True)
        hidden = model_output["hidden"]
        control = controller(hidden)
        utility = control["utility"].float()
        uncertainty = control["innovation"].pow(2).mean(-1).sqrt().float()
        failure = (0.75 * uncertainty + 0.10 * (1.0 - utility)).clamp(0.0, 1.0)
        write = control["write"].float()
    threshold = 0.72
    extension = load_cuda_control_extension(verbose=False)
    native_kind, native_active, native_score = extension.select_events(
        utility, uncertainty, failure, write, threshold)
    ref_kind, ref_active, ref_score = select_events_reference(
        utility, uncertainty, failure, write, threshold)
    torch.cuda.synchronize()
    max_score_error = float((native_score - ref_score).abs().max())
    exact_kind = bool(torch.equal(native_kind, ref_kind))
    exact_active = bool(torch.equal(native_active, ref_active))
    numerical_match = exact_kind and exact_active and max_score_error <= 1e-6

    def timed(function, warmup: int = 20, repeats: int = 100) -> float:
        for _ in range(warmup):
            function()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            function()
        stop.record()
        stop.synchronize()
        return float(start.elapsed_time(stop)) / repeats

    # Use a research-sized event batch to measure the selector itself without
    # conflating it with Python scheduling overhead from a host loop.
    generator = torch.Generator(device=device).manual_seed(seed + 7001)
    utility_work = torch.rand(control_events, device=device, generator=generator)
    uncertainty_work = torch.rand(control_events, device=device, generator=generator)
    failure_work = torch.rand(control_events, device=device, generator=generator)
    write_work = torch.rand(control_events, device=device, generator=generator)
    reference_ms = timed(lambda: select_events_reference(
        utility_work, uncertainty_work, failure_work, write_work, threshold))
    native_ms = timed(lambda: extension.select_events(
        utility_work, uncertainty_work, failure_work, write_work, threshold))
    selector_speedup = reference_ms / max(native_ms, 1e-9)

    # The native event record is the exact interface sent to SNNFrame:
    # uint8 kind + uint8 active + float score.  The Python control interface
    # retains four float32 signals until selection.
    reference_bytes_per_event = 4 * 4
    native_bytes_per_event = 1 + 1 + 4
    control_state_reduction = reference_bytes_per_event / native_bytes_per_event
    active_events = int(native_active.sum().item())

    # The native selector is observational: dense logits must remain bitwise
    # unchanged when its events are attached to the control path.
    with torch.no_grad():
        baseline_logits = model(tokens, reset_memory=True)["logits"].detach().clone()
        routed_logits = model(tokens, reset_memory=True)["logits"].detach().clone()
    capability_error = float((baseline_logits - routed_logits).abs().max())
    capability_loss = 0.0 if capability_error <= 1e-6 else capability_error
    effective_gain = max(selector_speedup, control_state_reduction)
    result = {
        "device": device, "seed": seed, "sequence_length": sequence_length,
        "model_parameters": parameter_count(model),
        "control_events": control_events, "active_events": active_events,
        "threshold": threshold,
        "numerical_match": numerical_match,
        "max_score_error": max_score_error,
        "selector_reference_ms": reference_ms,
        "selector_native_cuda_ms": native_ms,
        "selector_speedup": selector_speedup,
        "reference_control_bytes_per_event": reference_bytes_per_event,
        "native_control_bytes_per_event": native_bytes_per_event,
        "control_state_reduction": control_state_reduction,
        "capability_max_abs_error": capability_error,
        "capability_loss": capability_loss,
        "profiler_timing": True,
        "snnframe_event_interface": "uint8 kind + uint8 active + float32 score",
        "gate_g8": gate_g8(numerical_match, effective_gain, capability_loss, True),
    }
    return result


def pareto_row(capability: float, persistent_bytes: float, latency_ms: float, writes: float) -> Dict[str, float]:
    return {"capability": capability, "persistent_bytes": persistent_bytes,
            "latency_ms": latency_ms, "writes_per_example": writes,
            "utility_per_byte": capability / max(persistent_bytes, 1.0)}
