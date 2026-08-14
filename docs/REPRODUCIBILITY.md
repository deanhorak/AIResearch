# Reproducibility guide

The repository separates executable checks from research claims. The JSON
files in [`artifacts/`](../artifacts/) record the configuration and results of
the milestone probes; they are evidence for the documented gates, not a
replacement for rerunning the experiments in an independently controlled
environment.

## Local setup

From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
```

The package requires Python 3.10 or newer, PyTorch 2.0 or newer, and NumPy
1.24 or newer. PyTorch installation should be selected for the target CPU or
CUDA runtime; the project does not assume that every machine has a GPU.

## Deterministic CPU checks

The default tests are intended to run on a CPU-only checkout:

```bash
python -m compileall -q ughm tests
python -m pytest
python -m ughm.cli benchmark --examples 32 --length 4096 --capacity 6
python -m ughm.cli measure --model hybrid --sequence-length 128
```

## CUDA gate probes

Run these only in a CUDA-visible environment. The exact GPU architecture and
software versions should be recorded with the resulting artifact.

```bash
python -m ughm.cli experiment 0-gpu --device cuda --seeds 3
python -m ughm.cli experiment 7-integrated-scaling \
  --corpus path/to/corpus.txt --device cuda --steps 50

PYTHONPATH=/tmp/ughm_backports \
LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
TORCH_EXTENSIONS_DIR=/tmp/ughm_torch_extensions \
TORCH_CUDA_ARCH_LIST=8.6 \
python -m ughm.cli experiment 8-native --device cuda
```

`TORCH_CUDA_ARCH_LIST` must match the target GPU. The `LD_PRELOAD` setting is
only an example for environments where the system C++ runtime is older than
the one used to build the extension; omit it when it is not needed.

## Optional SNNFrame bridge

The live bridge is source-compatible with a local SNNFrame checkout. Set
`SNNFRAME_ROOT` to that checkout before running the native smoke test; no
SNNFrame source or binary is vendored in this repository. The standalone CUDA
control-plane probe can be built without SNNFrame:

```bash
nvcc -O3 -arch=sm_86 native/cuda_control_plane.cu \
  -o /tmp/ughm_cuda_control_plane
/tmp/ughm_cuda_control_plane
```

## Interpreting artifacts

- Gate fields are evaluated by the code in `ughm/gates.py`.
- Artifact names identify the phase and execution context; a suffix such as
  `_cuda` describes where the measurement was produced.
- Timing and power numbers are hardware- and runtime-dependent.
- The status document records which results are gate evidence and which are
  diagnostic or still open research questions.
- Natural-language runs require an explicit local corpus path and should
  report its provenance without committing private source text.
