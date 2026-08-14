# Contributing

Thanks for helping improve the utility-gated heterogeneous memory project.

## Before opening a change

1. Search existing issues and pull requests for related work.
2. For substantial research or API changes, open an issue first so the
   evaluation contract and intended scope are clear.
3. Keep experiments reproducible: record seeds, device, model configuration,
   token/step budgets, and any external corpus or native dependency.

## Development setup

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
```

CUDA, native, and SNNFrame checks are optional. See
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the environment
variables and commands used by those probes.

## Pull requests

- Explain the motivation and the observable change.
- Include or update tests for behavior changes.
- Do not present a smoke test as a scientific claim; update the relevant
  artifact and status documentation when a gate is evaluated.
- Keep generated caches, checkpoints, local corpora, and compiled binaries out
  of commits.
- Run `make check` before requesting review.

By participating, you agree to follow the project’s
[Code of Conduct](CODE_OF_CONDUCT.md).
