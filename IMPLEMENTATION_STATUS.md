# Plan implementation status

The DOCX describes a year-long research program. This repository implements
the executable discovery stack and makes continuation gates explicit; it does
not claim that the scientific gates have already been passed.

| Plan phase | Repository implementation | Status |
| --- | --- | --- |
| 0. Measurement foundation | `ModelConfig`, four baselines, calibration, automated latency/VRAM/power/energy/parameter reporting, `gate_g0` | `artifacts/phase0_gpu_cuda.json` passes the frozen G0 harness: three seeds, maximum parameter deviation 0.44%, and maximum raw CUDA-event range 3.37% with 2,000 inner repetitions. |
| 1. Local + multiscale state | `UtilityGatedMemoryLM`, explicit 1/8/64 state schedules, fused pooled-state backend, signed bounded associative state, selective recurrent ablation, higher-throughput delayed MQAR benchmark, one-large versus three-timescale state-bank ablation, analytical memory report, vectorized GPU path, compiled CUDA execution path | The formal 3,000-step/64-batch CUDA MQAR run uses 12.288M tokens/model and matches parameters within 0.02%. Eager hybrid reaches 81.35% at 4× context versus Transformer 1.17%; the authoritative compiled fast path reaches 87.11%, retains better NTP loss, and measures 0.330 ms versus 0.303 ms Transformer (9.1% penalty), passing G1. Eager latency remains separately reported; formal compiled graph repeatability remains outside G0's raw 5% criterion, while a separate high-resolution repeatability check is below 5%. |
| 2. Future Utility Recall | Randomized A/B/C/D generator, disjoint delayed queries, retraction/supersession, utility/surprise distribution profiles, FIFO/LRU/random/surprise/prediction-error/compressibility/attention/influence policy suite, efficiency metrics, G2 report | Oracle headroom passes at capacity 6 across four profiles (23.7–25.9 points); learned model capability remains unpassed |
| 3. Utility controller + episodic memory | Six-way controller, fixed slots, hard/soft top-k stores, causal key/value differentiable writes, hindsight-label distillation, held-out controller metrics, direct-read diagnostics, causal utility-shift probe, natural-text teacher-state transfer | Refreshed cue-aware G3 FUR gate passes on the 128-token exact-useful hard-memory ablation: 85.1% oracle recovery, 12.5-point heuristic advantage, 0.902 ordinary-NTP ratio, and noncollapsed writes. A 1,000-step CUDA utility-shift probe retains 89.8% useful recall across four shifts; a 50-step local natural-text distillation probe improves hybrid loss 6.6%; 4× extrapolation and broad transfer remain continuation conditions |
| 4. Adaptive computation | Chunk-level gate plus regular chunk/layer execution, strongly distilled LM refinement integration, and physical RTX 3050 report | Five-times hidden-state distillation reduces regular-refiner latency 68.1% with gated/full loss ratio 1.009; controlled integrated G4 passes |
| 5. Fast weights | Resettable low-rank episode-local factors, configurable episode-indexed fast-weight bank integrated into `UtilityGatedMemoryLM`, cross-entropy adaptation, correction/reset trial, explicit offline replay/consolidation, robust median CUDA timing, three-task continual suite | Episode-bank CUDA report passes the frozen G5 checks: mean adaptation gain 77.7%, zero cross-episode forgetting, correction/reset, and −13.5% median overhead. The corrected rank-compatible temporary grammar adapts 38.6%; offline replay reduces post-reset base loss 75.5%; the shared single-factor control still exhibits 48.8× interference |
| 6. Structured memory | Bounded graph-like binding/retrieval branch, trainable relation operators, randomized multi-relation composition, relation-path traversal, distractor and memory-ratio reports | Randomized four-relation CUDA branch passes G6: mixed-depth extrapolation and distractors are 100% exact, with 97.9-point gain over vector-only memory at ratio 1.0 |
| 7. Integration/scaling | Shared configs, inverse-calibrated three-size ladder at 1.44M/17.82M/70.75M natural-text parameters, matched FUR and natural-corpus multi-seed runners, integrated mixed natural/MQAR Pareto matrix, strict three-tier stability runner, artifacts and gate APIs | `artifacts/phase7_integrated_scaling_cuda.json` records three seeds at all plan tiers with strict tie-free scoring. At research scale hybrid wins 3 dimensions over Transformer and sliding and 4 over recurrent; strict Pareto dimensions grow 3→4→5 across mechanism/research/scaling. G7 passes, while the 50-step ladder's delayed recall is zero for every model and is not claimed as an advantage. |
| 8. C++/CUDA/SNNFrame | Native prerequisite/status check, deterministic reference control plane, live `SpikeProcessor` bridge, native PyTorch CUDA event selector, compact control-event ABI, CUDA-event profiling | `artifacts/phase8_native_control_cuda.json` passes G8: native selector matches the PyTorch reference exactly, selector speedup is 9.6× on 1,048,576 events, compact control state is 2.67× smaller, dense-model capability error is 0, and compact records dispatch into SNNFrame `SpikeProcessor`. |

The authoritative commands are:

```bash
python3 -m pytest
python3 -m ughm.cli phase0 --seeds 3
python3 -m ughm.cli benchmark --examples 32 --length 4096 --capacity 4
python3 -m ughm.cli measure --model hybrid --sequence-length 128 --episodic-slots 64
python3 -m ughm.cli experiment 1
python3 -m ughm.cli experiment 3 --steps 10
python3 -m ughm.cli experiment 7
python3 -m ughm.cli experiment 8
```

The default synthetic data generator is a plumbing fallback, not a substitute
for TinyStories, WikiText-103, long-document streaming, or controlled
continual-learning data. Those corpus adapters should be added only when the
matched baseline harness is run with fixed tokenizer, optimizer, token, and
hardware measurement budgets.

## Current gate evidence

- G0: parameter calibration passes the 2% matching criterion in the tiny
  harness; the corrected three-seed GPU smoke run is runnable with varied
  initialization.
- G1: the eager baseline remains in `artifacts/phase1_mqar_scaled_cuda.json`:
  with sinusoidal positions and 12.288M tokens/model, hybrid reaches 81.35%
  4× MQAR recall versus 1.17% Transformer, better NTP loss, and persistent
  memory within budget, but eager latency is 6.96 ms versus 3.18 ms. The new
  authoritative compiled-execution run is
  `artifacts/phase1_mqar_scaled_compiled_cuda.json`: hybrid reaches 87.11%
  4× recall, 99.22% 1× recall, 6.938 NTP loss versus 7.207, and 0.330 ms
  versus 0.303 ms Transformer. Compiled/eager outputs match within 6.7e-6;
  the compiled 9.1% latency penalty passes the frozen G1 threshold. Graph
  timing repeatability is still outside the G0 5% criterion for that formal
  Phase-1 run, while the dedicated G0 harness passes separately. `phase1_latency_floor_cuda.json`
  records one-token and zero-workspace diagnostics; the latter omits required
  local workspace and is not a gate claim.
- G2: at the fixed capacity-6 budget, the FUR generator has oracle useful-event
  recall of 71.4% versus 45.5% for the best non-oracle heuristic on the
  balanced/surprise/compressibility profiles and 47.8% on the utility-flipped
  profile. Headroom is 23.7–25.9 points across all four profiles, passing the
  frozen criterion; the causal prediction-error heuristic is now evaluated
  separately from surprise, and capacity-4 remains a near-miss sensitivity
  condition.
- G3: the held-out controller run reaches 78.1% action accuracy, 97.7% useful
  event recall, and 73.1% write precision after 20 steps. The refreshed,
  cue-aware hard exact-useful FUR ablation passes the controlled G3 contract:
  71.4% useful recall, 85.1% oracle-advantage recovery, 12.5 points over the
  best FIFO/LRU/random/surprise/compressibility heuristic, ordinary NTP ratio
  0.902, and noncollapsed writes. The repaired 1,000-step CUDA utility-shift probe
  uses causal event-context cues and event-focused loss; held-out useful recall
  is 89.8% under balanced, surprise, utility, and compressibility shifts with
  99.1–100% write precision. Strict action-label accuracy under utility
  inversion is reported separately (51.8%) because useful retention is the
  frozen policy objective. The prior uncued 25.8–31.3% result remains
  documented as the information-blind ablation; natural-text and long-context
  generalization remain open.
- G4: logical block skipping reaches 46.9%, and complete regular-layer
  skipping on the RTX 3050 reduces refiner latency by 68.1%. With five-times
  hidden-state distillation, the integrated LM probe measures a 1.009
  gated/full loss ratio; active-block, physical-latency, language, and rare-
  event checks all pass in the controlled report.
- G5: the low-rank fast-weight toy stream passes with 97.8% adaptation gain,
  correction, and reset behavior. The actual hybrid LM randomized temporary-
  permutation probe has mean NTP improvement 70.4% across seeds 1–3, maximum
  measured overhead 12.1%, and effective explicit correction. The controlled
  G5 report passes. A shared-factor three-task control confirms the expected
  48.8× interference failure, while the bounded episode-indexed bank reduces
  cross-episode forgetting to 0, retains correction/reset, and has −13.5%
  median measured overhead. The corrected rank-compatible temporary grammar
  adapts 38.6%.
- G6: the symbolic branch follows a depth-16 relation path exactly under
  relation-2 distractors with memory ratio 0.589. The trainable relation-
  operator branch passes both the cyclic and randomized four-relation tests
  after 1,000 CUDA steps: mixed-depth extrapolation and distractors are 100%
  exact, with a 97.9-point exact-match gain over vector-only memory at ratio
  1.0.
- Offline consolidation: `artifacts/phase5_replay_cuda.json` records the
  explicit replay path required by Phase 5. After resetting episode factors,
  replaying one stored episode into the slow base reduces its loss by 75.5%.
  Consolidation remains explicitly offline, as required by the plan.
- G7: passed by the strict three-tier integrated matrix in
  `artifacts/phase7_integrated_scaling_cuda.json`. It covers mechanism,
  research, and scaling sizes with three seeds and the same natural-text,
  delayed-recall, memory, latency, adaptation, and interference dimensions.
  At research scale the hybrid strictly wins 3 dimensions over Transformer
  and sliding and 4 over recurrent; strict Pareto dimensions increase from
  3 to 4 to 5 across the tiers. Delayed recall is zero for every model in
  this 50-step budget and is not counted as a win. The earlier 100-step
  natural-text ladder remains a separate language-transfer diagnostic and
  still shows hybrid trailing attention baselines.

- Integrated G7 matrix: `artifacts/phase7_integrated_matrix_compiled_cuda.json`
  records three matched seeds across natural-text loss, 256-token delayed
  recall, persistent bytes, latency, continual adaptation, and interference
  robustness. Compiled Transformer/hybrid latency is 3.50/5.94 ms; hybrid
  wins 4/6 dimensions over recurrent and 3/6 over sliding under strict
  tie-free scoring. The full three-tier stability result is in the artifact
  above.

- G8: passed by `artifacts/phase8_native_control_cuda.json`. The dense hybrid
  remains the capability-bearing data plane; the native CUDA selector exactly
  matches the PyTorch control reference, measures 9.6× selector speedup on
  1,048,576 events, reduces the retained control record from 16 to 6 bytes
  per event, preserves logits with 0.0 maximum absolute error, and dispatches
  active compact records through the live SNNFrame `SpikeProcessor` bridge.
  The original 18.6× standalone kernel remains a separate control benchmark.

- Integrated candidate: `artifacts/phase7_integrated_candidate_cuda.json`
  measures the conservative hard-episodic plus episode-bank model. It reaches
  14.38 local-corpus loss versus 18.25 episodic-only, but takes 351 ms batch-one
  versus 3.24 ms Transformer; it is retained as a diagnostic and excluded from
  any success claim.
  CUDA is available on the RTX 3050 and the reference event
  bridge is deterministic, and the live C++ adapter now compiles against
  `libsnnfw.a` and schedules two control events. Native CUDA extension,
  complete-model profiling, and the scientific speedup claim remain unavailable
  until the G7 condition and a CUDA-capable SNNFrame target are present. The
  standalone kernel in `artifacts/phase8_cuda_control_probe.json` is exact
  against its CPU reference and measures 18.6× speedup, but is explicitly
  scoped to event selection.

- Natural-corpus transfer: `artifacts/corpus_suite_cuda.json` records a matched
  20-step run on the local 4,599-word research text. Parameter ratios are
  within 0.14%; hybrid evaluation loss is 11.23 versus 19.37 Transformer,
  with 5.52 ms versus 2.26 ms batch-one latency. This is a transfer smoke,
  not a corpus-scale language claim. A second matched 100-step CUDA probe on
  the local research corpus used for the run is recorded in
  `artifacts/corpus_suite_oai_cuda.json`: hybrid evaluation loss is 7.77,
  recurrent is 7.72, and Transformer is 10.56, while hybrid latency is 7.21
  ms versus 4.21 ms Transformer. The result is useful harness evidence but
  does not establish a broad language-model advantage.

- Natural teacher-state transfer: `artifacts/phase3_natural_transfer_cuda.json`
  records a 50-step CUDA run on the same local text. Distillation reduces the
  hybrid student evaluation loss from 14.624 to 13.655 (6.6%) at unchanged
  student parameters and essentially unchanged measured latency. This is a
  local transfer probe, not a broad corpus claim.

- The three-seed FUR artifact at `artifacts/fur_multiseed.json` has matched
  models within 0.07% of the parameter budget. At 2× context, mean recall was
  0% Transformer, 0% sliding attention, 1.60% recurrent, and 1.28% hybrid in
  the 50-step research smoke; these are diagnostic results, not success claims.

- The final measurement harness reports direct power samples and estimated
  energy. A 64-token no-episodic hybrid CUDA run measured 4.53 ms mean
  batch-one latency, 17.5 MiB peak allocated VRAM, and approximately 0.00172 J
  per token on the RTX 3050. The energy estimate is a before/after power
  approximation, not a profiler-grade integration.

## CUDA evidence

In the GPU-visible execution context on the RTX 3050 (8 GiB, driver 580.173.02):

- PyTorch 2.5.1+cu121 reports one CUDA device and executes CUDA tensors.
- The vectorized no-episodic hybrid at width 64, two layers, sequence length
  128 measured 7.25 ms mean batch-one latency and 49.4 MiB peak allocated VRAM;
  the differentiable 8-slot episodic path measured about 102.7 ms at sequence
  length 64 and 33.96 MiB peak allocated VRAM.
- The default sandbox may hide `/dev/nvidia*`; CUDA measurements must use the
  GPU-visible execution context.
