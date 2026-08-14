# Utility-Gated Heterogeneous Memory

[![CI](https://github.com/deanhorak/AIResearch/actions/workflows/ci.yml/badge.svg)](https://github.com/deanhorak/AIResearch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository is an executable research prototype for utility-gated
heterogeneous predictive memory. It implements the reproducible
measurement foundation and the first research mechanisms in plain PyTorch:

- parameter-matched full-attention, sliding-window, bounded-recurrent, and
  local-attention/multiscale-memory language-model baselines;
- a parameter-matched input-selective recurrent ablation and a signed,
  bounded linear associative state for Phase-1 retrieval diagnostics;
- three explicit recurrent horizons with schedules `1, 8, 64`;
- a bounded top-k episodic store with utility-based writes and eviction;
- a small six-way utility controller;
- resettable low-rank fast weights and bounded episode-indexed fast-weight
  slots for continual-adaptation experiments;
- the Future Utility Recall benchmark with A/B/C/D event quadrants, delayed
  queries, retraction/supersession, and FIFO/LRU/random/surprise/
  compressibility/prediction-error/attention-proxy/influence-proxy/oracle baselines;
- automated latency, parameter, persistent-memory, and peak-VRAM measurements.
- best-effort GPU power and joules-per-token estimates when run in the
  GPU-visible context;
- a Gate G0 calibration search that keeps baseline parameter counts within a
  declared tolerance instead of assuming one width is fair across architectures.

## Quick start

```bash
python -m pytest
python -m ughm.cli benchmark --examples 32 --length 4096 --capacity 4
python -m ughm.cli measure --model hybrid --sequence-length 128
python -m ughm.cli experiment 1
python -m ughm.cli experiment 0-gpu --device cuda --seeds 3
python -m ughm.cli experiment 1-train --steps 50
python -m ughm.cli experiment 1-mqar --steps 50
python -m ughm.cli experiment 1-selective --steps 200
python -m ughm.cli experiment 1-mqar-scaled --steps 3000 --device cuda --models transformer sliding recurrent hybrid
python -m ughm.cli experiment 3 --steps 10
python -m ughm.cli experiment 3-teacher --steps 20
python -m ughm.cli experiment 3-fur --steps 50
python -m ughm.cli experiment 3-natural --corpus path/to/corpus.txt --device cuda --steps 50
python -m ughm.cli experiment 3-utility --steps 30
python -m ughm.cli experiment 3-utility --steps 1000 --device cuda
python -m ughm.cli experiment 2-shifts --examples 32 --length 4096 --capacity 6
python -m ughm.cli experiment 4-lm --steps 20
python -m ughm.cli experiment 4-hardware
python -m ughm.cli experiment 5
python -m ughm.cli experiment 5-model
python -m ughm.cli experiment 5-suite
python -m ughm.cli experiment 5-replay
python -m ughm.cli experiment 6
python -m ughm.cli experiment 6-compositional --steps 1000
python -m ughm.cli experiment 7
python -m ughm.cli experiment 7-natural --corpus path/to/corpus.txt --device cuda --steps 100
python -m ughm.cli experiment 7-natural-multiseed --corpus path/to/corpus.txt --device cuda --steps 100
python -m ughm.cli experiment 7-integrated --corpus path/to/corpus.txt --device cuda --steps 30
python -m ughm.cli experiment 7-integrated-matrix --corpus path/to/corpus.txt --device cuda --steps 50 --compiled
python -m ughm.cli experiment 7-integrated-scaling --corpus path/to/corpus.txt --device cuda --steps 50
python -m ughm.cli experiment 8
PYTHONPATH=/tmp/ughm_backports LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
  TORCH_EXTENSIONS_DIR=/tmp/ughm_torch_extensions TORCH_CUDA_ARCH_LIST=8.6 \
  python -m ughm.cli experiment 8-native --device cuda
python -m ughm.cli fur-multiseed --device cuda --seeds 1 2 3 --output artifacts/fur_multiseed.json
# Local TinyStories/WikiText-style plain text:
python -m ughm.cli corpus path/to/corpus.txt --model hybrid --steps 100
python -m ughm.cli corpus-suite path/to/corpus.txt --device cuda --steps 20
# Matched natural-corpus probe:
python -m ughm.cli corpus-suite path/to/corpus.txt --device cuda --steps 100

# Live SNNFrame bridge (when the SNNFrame build is present):
export SNNFRAME_ROOT=/path/to/SNNFrame
g++ -std=c++17 -O2 -I native -I "$SNNFRAME_ROOT/include" \
  native/snnframe_live_smoke.cpp "$SNNFRAME_ROOT/build/src/libsnnfw.a" \
  -fopenmp -pthread -L"$SNNFRAME_ROOT/build/_deps/spdlog-build" \
  -lspdlog -L"$SNNFRAME_ROOT/build/_deps/libsonata-build" -lsonata \
  -L/usr/lib/x86_64-linux-gnu/hdf5/serial -lhdf5 -lcurl \
  /usr/lib/x86_64-linux-gnu/librocksdb.a -lgflags -lsnappy -lz -lbz2 -llz4 -lzstd \
  -o /tmp/ughm_snnframe_live_smoke
/tmp/ughm_snnframe_live_smoke

# Standalone CUDA control-plane numerical/profile probe:
nvcc -O3 -arch=sm_86 native/cuda_control_plane.cu -o /tmp/ughm_cuda_control_plane
/tmp/ughm_cuda_control_plane
```

The default benchmark is deliberately small and deterministic enough for
development. The long utility-shift command uses causal event-context cues
and reports useful retention separately from strict action labels. Research
claims still require the plan's frozen gates, matched
training budgets, three seeds, long-context evaluations, and real batch-one
hardware measurements.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for setup details,
CUDA/native prerequisites, and guidance for interpreting the committed JSON
artifacts. Local corpora and external SNNFrame builds are intentionally not
vendored in this repository.

## Plan-to-code status

Phase 0–8 now have executable commands or prerequisite checks. The commands
report the plan's gates; they do not turn a toy smoke result into a scientific
claim. The current evidence includes a stabilized end-to-end episodic FUR
curriculum, a controlled hybrid-LM fast-weight rule/correction/reset probe that
passes its local G5 contract, and a distractor-robust structured path probe.
G0 is passed by the dedicated GPU-visible harness recorded in
`artifacts/phase0_gpu_cuda.json`; the raw timing range of the formal Phase-1
run remains a separate diagnostic. G1 is passed by the formal compiled CUDA
MQAR run recorded in `artifacts/phase1_mqar_scaled_compiled_cuda.json`. G7 is passed by the strict three-tier
integrated matrix in `artifacts/phase7_integrated_scaling_cuda.json`, and G8
is passed by `artifacts/phase8_native_control_cuda.json`. The exact-useful
controlled G3 and randomized temporary-permutation G5 probes pass locally,
natural-text teacher-state transfer improves the local hybrid control, the
three-task episode-bank G5 suite passes with robust timing, and the live
SNNFrame/CUDA control-plane probes compile and run. Broad G3 generalization
and longer-budget natural-language validation remain open.
