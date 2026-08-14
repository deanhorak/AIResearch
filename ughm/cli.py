from __future__ import annotations

import argparse
import json
import torch

from .benchmarks.future_utility_recall import FutureUtilityRecall, run_policy_suite
from .config import ModelConfig
from .measurement import measure_model, persistent_memory_bytes
from .models import build_model, parameter_count
from .training import train_probe, set_seed
from .config import TrainConfig
from .calibration import calibrate_configs, budget_report
from .experiments import (phase1_state_training_report, phase1_mqar_report, phase1_selective_report, phase1_mqar_scaled_report, phase1_state_bank_report, phase2_report, phase2_distribution_report, phase3_controller_report, phase3_utility_distribution_report, phase3_end_to_end_report,
                          phase4_compute_report, phase4_lm_report, phase5_adaptation_report, phase5_replay_report, phase5_model_report, phase5_continual_suite_report,
                          phase0_gpu_report, phase3_teacher_report, phase3_natural_transfer_report, phase6_neural_report, phase6_compositional_report, phase6_structured_report, phase7_scale_report, phase7_scale_ladder_report, phase7_natural_corpus_ladder_report, phase7_natural_research_multiseed_report, phase7_integrated_model_report, phase7_integrated_matrix_report, phase7_integrated_scaling_report, phase7_research_multiseed_report, phase8_native_control_report,
                          phase1_memory_report, phase4_hardware_report)
from .native import native_status, reference_equivalence
from .gates import gate_g8
from .data import TextStream, Vocabulary
from .training import train_text_stream, evaluate_text_stream, train_corpus_suite
from .research import FURRunConfig, run_fur_suite, run_fur_multiseed


def main() -> None:
    parser = argparse.ArgumentParser(description="Utility-gated heterogeneous memory experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("benchmark", help="run Future Utility Recall policy baselines")
    b.add_argument("--examples", type=int, default=32)
    b.add_argument("--length", type=int, default=4096)
    b.add_argument("--capacity", type=int, default=6)
    b.add_argument("--seed", type=int, default=1)
    m = sub.add_parser("measure", help="measure a parameterized model")
    m.add_argument("--model", choices=("transformer", "sliding", "recurrent", "hybrid"), default="hybrid")
    m.add_argument("--vocab-size", type=int, default=8192)
    m.add_argument("--width", type=int, default=256)
    m.add_argument("--layers", type=int, default=6)
    m.add_argument("--sequence-length", type=int, default=128)
    m.add_argument("--episodic-slots", type=int, default=0)
    p = sub.add_parser("phase0", help="run a small matched-baseline harness smoke test")
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--sequence-length", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--seeds", type=int, default=1)
    e = sub.add_parser("experiment", help="run an executable plan phase experiment")
    e.add_argument("phase", choices=("0-gpu", "1", "1-train", "1-mqar", "1-selective", "1-mqar-scaled", "1-state", "2", "2-shifts", "3", "3-utility", "3-teacher", "3-natural", "3-fur", "4", "4-lm", "4-hardware", "5", "5-model", "5-suite", "5-replay", "6", "6-neural", "6-compositional", "7", "7-ladder", "7-natural", "7-natural-multiseed", "7-integrated", "7-integrated-matrix", "7-integrated-scaling", "7-multiseed", "8", "8-native"))
    e.add_argument("--steps", type=int, default=10)
    e.add_argument("--examples", type=int, default=32)
    e.add_argument("--length", type=int, default=4096)
    e.add_argument("--capacity", type=int, default=6)
    e.add_argument("--seed", type=int, default=1)
    e.add_argument("--seeds", type=int, default=3,
                   help="number of seeds for multi-seed phase runners")
    e.add_argument("--corpus", default=None,
                   help="path to a local plain-text corpus for natural-text phases")
    e.add_argument("--device", default="auto")
    e.add_argument("--compiled", action="store_true",
                   help="also measure CUDA torch.compile(reduce-overhead) latency")
    e.add_argument("--compiled-mode", choices=("reduce-overhead", "max-autotune"),
                   default="reduce-overhead")
    e.add_argument("--compiled-inner-repeats", type=int, default=1)
    e.add_argument("--models", nargs="+", choices=("transformer", "sliding", "recurrent", "selective", "hybrid"),
                   default=["transformer", "hybrid"])
    f = sub.add_parser("corpus", help="train/evaluate on a local plain-text corpus")
    f.add_argument("path")
    f.add_argument("--model", choices=("transformer", "sliding", "recurrent", "hybrid"), default="hybrid")
    f.add_argument("--vocab-size", type=int, default=8192)
    f.add_argument("--width", type=int, default=256)
    f.add_argument("--layers", type=int, default=6)
    f.add_argument("--sequence-length", type=int, default=128)
    f.add_argument("--batch-size", type=int, default=2)
    f.add_argument("--steps", type=int, default=10)
    f.add_argument("--eval-batches", type=int, default=1)
    cs = sub.add_parser("corpus-suite", help="train matched baselines on one local plain-text corpus")
    cs.add_argument("path")
    cs.add_argument("--models", nargs="+", choices=("transformer", "sliding", "recurrent", "hybrid"),
                    default=["transformer", "sliding", "recurrent", "hybrid"])
    cs.add_argument("--vocab-size", type=int, default=8192)
    cs.add_argument("--width", type=int, default=256)
    cs.add_argument("--layers", type=int, default=6)
    cs.add_argument("--sequence-length", type=int, default=128)
    cs.add_argument("--batch-size", type=int, default=2)
    cs.add_argument("--steps", type=int, default=10)
    cs.add_argument("--eval-batches", type=int, default=1)
    cs.add_argument("--device", default="auto")
    r = sub.add_parser("fur-train", help="train matched models on randomized Future Utility Recall")
    r.add_argument("--steps", type=int, default=100)
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--train-length", type=int, default=128)
    r.add_argument("--eval-lengths", type=int, nargs="+", default=[128, 256, 512])
    r.add_argument("--eval-examples", type=int, default=32)
    r.add_argument("--width", type=int, default=64)
    r.add_argument("--layers", type=int, default=2)
    r.add_argument("--vocab-size", type=int, default=512)
    r.add_argument("--device", default="auto")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--episodic-slots", type=int, default=0)
    r.add_argument("--query-weight", type=float, default=8.0)
    r.add_argument("--ntp-weight", type=float, default=0.25)
    r.add_argument("--models", nargs="+", choices=("transformer", "sliding", "recurrent", "hybrid"),
                   default=["transformer", "sliding", "recurrent", "hybrid"])
    r.add_argument("--output", default=None)
    ms = sub.add_parser("fur-multiseed", help="run matched FUR budgets across multiple seeds")
    ms.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ms.add_argument("--steps", type=int, default=50)
    ms.add_argument("--batch-size", type=int, default=8)
    ms.add_argument("--train-length", type=int, default=64)
    ms.add_argument("--eval-lengths", type=int, nargs="+", default=[64, 128])
    ms.add_argument("--eval-examples", type=int, default=8)
    ms.add_argument("--width", type=int, default=32)
    ms.add_argument("--layers", type=int, default=1)
    ms.add_argument("--vocab-size", type=int, default=128)
    ms.add_argument("--device", default="auto")
    ms.add_argument("--models", nargs="+", choices=("transformer", "sliding", "recurrent", "hybrid"),
                    default=["transformer", "sliding", "recurrent", "hybrid"])
    ms.add_argument("--episodic-slots", type=int, default=0)
    ms.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.command == "benchmark":
        generator = FutureUtilityRecall(sequence_length=args.length, seed=args.seed)
        rows = run_policy_suite((generator.sample() for _ in range(args.examples)), args.capacity, args.seed)
        print(json.dumps(rows, indent=2, sort_keys=True))
    elif args.command == "measure":
        cfg = ModelConfig(vocab_size=args.vocab_size, width=args.width, layers=args.layers,
                          episodic_slots=args.episodic_slots, max_seq_len=max(args.sequence_length, 128))
        model = build_model(args.model, cfg)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        tokens = torch.randint(0, cfg.vocab_size, (1, args.sequence_length), device=device)
        row = measure_model(model, tokens)
        row["persistent_parameter_bytes"] = persistent_memory_bytes(model)
        row["device"] = device
        print(json.dumps(row, indent=2, sort_keys=True))
    elif args.command == "phase0":
        base_cfg = ModelConfig(vocab_size=args.vocab_size, width=args.width, layers=args.layers,
                          heads=4, ff_width=args.width * 4, local_window=min(16, args.sequence_length),
                          max_seq_len=max(args.sequence_length, 128))
        configs, counts = calibrate_configs(base_cfg)
        rows = {}
        for name in ("transformer", "sliding", "recurrent", "hybrid"):
            metrics = []
            for seed in range(args.seeds):
                set_seed(seed)
                model = build_model(name, configs[name])
                metrics.append(train_probe(model, configs[name].vocab_size,
                    TrainConfig(batch_size=args.batch_size, sequence_length=args.sequence_length,
                                steps=args.steps, seed=seed, mixed_precision=False), steps=args.steps))
            model = build_model(name, configs[name])
            measurement = measure_model(model.eval(), torch.randint(0, configs[name].vocab_size, (1, args.sequence_length)))
            rows[name] = {
                "parameters": parameter_count(model),
                "parameter_ratio_to_transformer": budget_report(counts)[name],
                "calibrated_width": configs[name].width,
                "calibrated_ff_width": configs[name].ff_width,
                "latency_ms_mean": measurement["latency_ms_mean"],
                "initial_loss_mean": sum(x["initial_loss"] for x in metrics) / len(metrics),
                "final_loss_mean": sum(x["final_loss"] for x in metrics) / len(metrics),
            }
        print(json.dumps({"config": vars(args), "target_parameters": counts["transformer"],
                          "baselines": rows}, indent=2, sort_keys=True))
    elif args.command == "experiment":
        corpus_phases = {"3-natural", "7-natural", "7-natural-multiseed",
                         "7-integrated", "7-integrated-matrix", "7-integrated-scaling"}
        if args.phase in corpus_phases and not args.corpus:
            parser.error(f"experiment {args.phase} requires --corpus PATH")
        runners = {
            "0-gpu": lambda: phase0_gpu_report(tuple(range(args.seeds)), args.device),
            "1": lambda: phase1_memory_report(),
            "1-train": lambda: phase1_state_training_report(args.steps, args.seed, "auto"),
            "1-mqar": lambda: phase1_mqar_report(args.steps, args.seed, "auto"),
            "1-selective": lambda: phase1_selective_report(args.steps, args.seed, "auto"),
            "1-mqar-scaled": lambda: phase1_mqar_scaled_report(args.steps, args.seed, args.device,
                                                               model_names=tuple(args.models),
                                                               compiled_latency=args.compiled,
                                                               compiled_mode=args.compiled_mode,
                                                               compiled_inner_repeats=args.compiled_inner_repeats),
            "1-state": lambda: phase1_state_bank_report(args.steps, args.seed, "auto"),
            "2": lambda: phase2_report(args.examples, args.length, args.capacity, args.seed),
            "2-shifts": lambda: phase2_distribution_report(args.examples, args.length, args.capacity, args.seed),
            "3": lambda: phase3_controller_report(args.steps, args.seed),
            "3-utility": lambda: phase3_utility_distribution_report(args.steps, args.seed, "auto"),
            "3-teacher": lambda: phase3_teacher_report(args.steps, args.seed, "auto"),
            "3-natural": lambda: phase3_natural_transfer_report(args.corpus, args.steps, args.seed, args.device),
            "3-fur": lambda: phase3_end_to_end_report(args.steps, args.seed, "auto"),
            "4": lambda: phase4_compute_report(seed=args.seed),
            "4-lm": lambda: phase4_lm_report(args.steps, args.seed, "auto"),
            "4-hardware": lambda: phase4_hardware_report(device="auto", seed=args.seed),
            "5": lambda: phase5_adaptation_report(seed=args.seed),
            "5-model": lambda: phase5_model_report(seed=args.seed, device="auto"),
            "5-suite": lambda: phase5_continual_suite_report(seed=args.seed, device="auto"),
            "5-replay": lambda: phase5_replay_report(seed=args.seed),
            "6": lambda: phase6_structured_report(),
            "6-neural": lambda: phase6_neural_report(args.steps, args.seed, "auto"),
            "6-compositional": lambda: phase6_compositional_report(args.steps, args.seed, "auto"),
            "7": lambda: phase7_scale_report(seed=args.seed, device="auto", train_steps=args.steps),
            "7-ladder": lambda: phase7_scale_ladder_report(args.steps, args.seed, "auto"),
            "7-natural": lambda: phase7_natural_corpus_ladder_report(args.corpus, args.steps, args.seed, args.device),
            "7-natural-multiseed": lambda: phase7_natural_research_multiseed_report(args.corpus, args.steps, (1, 2, 3), args.device),
            "7-integrated": lambda: phase7_integrated_model_report(args.corpus, args.steps, args.seed, args.device),
            "7-integrated-matrix": lambda: phase7_integrated_matrix_report(args.corpus, args.steps, (1, 2, 3), args.device, args.compiled),
            "7-integrated-scaling": lambda: phase7_integrated_scaling_report(args.corpus, args.steps, (1, 2, 3), args.device, args.compiled),
            "7-multiseed": lambda: phase7_research_multiseed_report(args.steps, (1, 2, 3), "auto"),
            "8": lambda: {"native": native_status(), "reference": reference_equivalence(args.seed),
                          "gate_g8": gate_g8(True, 1.0, 0.0, False)},
            "8-native": lambda: phase8_native_control_report(args.seed, args.device),
        }
        print(json.dumps(runners[args.phase](), indent=2, sort_keys=True))
    elif args.command == "fur-train":
        run = FURRunConfig(vocab_size=args.vocab_size, train_length=args.train_length,
                           eval_lengths=tuple(args.eval_lengths), width=args.width, layers=args.layers,
                           batch_size=args.batch_size, steps=args.steps, eval_examples=args.eval_examples,
                           episodic_slots=args.episodic_slots, query_weight=args.query_weight,
                           ntp_weight=args.ntp_weight, seed=args.seed, device=args.device)
        payload = run_fur_suite(run, tuple(args.models))
        rendered = json.dumps(payload, indent=2, sort_keys=True)
        if args.output:
            from pathlib import Path
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    elif args.command == "fur-multiseed":
        run = FURRunConfig(vocab_size=args.vocab_size, train_length=args.train_length,
                           eval_lengths=tuple(args.eval_lengths), width=args.width, layers=args.layers,
                           batch_size=args.batch_size, steps=args.steps, eval_examples=args.eval_examples,
                           episodic_slots=args.episodic_slots, seed=args.seeds[0], device=args.device)
        payload = run_fur_multiseed(run, args.seeds, tuple(args.models))
        rendered = json.dumps(payload, indent=2, sort_keys=True)
        if args.output:
            from pathlib import Path
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    elif args.command == "corpus-suite":
        print(json.dumps(train_corpus_suite(args.path, tuple(args.models), args.vocab_size,
            args.width, args.layers, args.sequence_length, args.batch_size, args.steps,
            args.eval_batches, args.device), indent=2, sort_keys=True))
    else:
        with open(args.path, encoding="utf-8") as handle:
            text = handle.read()
        vocab = Vocabulary.build([text], args.vocab_size)
        cfg = ModelConfig(vocab_size=len(vocab.id_to_token), width=args.width, layers=args.layers,
                          heads=4, ff_width=args.width * 4, local_window=min(128, args.sequence_length),
                          max_seq_len=max(args.sequence_length, 128))
        model = build_model(args.model, cfg)
        stream = TextStream(args.path, vocab, args.sequence_length)
        train = train_text_stream(model, stream, TrainConfig(batch_size=args.batch_size,
            sequence_length=args.sequence_length, steps=args.steps, mixed_precision=False), args.steps)
        evaluation = evaluate_text_stream(model, stream, args.eval_batches)
        print(json.dumps({"vocabulary": len(vocab.id_to_token), "train": train, "evaluation": evaluation}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
