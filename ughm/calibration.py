"""Parameter-budget calibration for Gate G0.

Architectures have different fixed overheads, so reusing one width is not a
parameter-matched experiment. This module searches a small, documented grid
and returns the closest configs under the same vocabulary, depth, and context.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Iterable, Tuple
import gc

from .config import ModelConfig
from .models import build_model, parameter_count


def calibrate_configs(base: ModelConfig, names: Iterable[str] = ("transformer", "sliding", "recurrent", "hybrid"),
                     width_limit: int | None = None) -> Tuple[Dict[str, ModelConfig], Dict[str, int]]:
    names = tuple(names)
    target = parameter_count(build_model("transformer", base))
    limit = width_limit or max(base.width * 2, base.heads)
    configs: Dict[str, ModelConfig] = {"transformer": base}
    counts: Dict[str, int] = {"transformer": target}
    for name in names:
        if name == "transformer":
            continue
        best = None
        for width in range(base.heads, limit + 1, base.heads):
            for ff_width in range(max(width, base.ff_width // 4), base.ff_width * 3 + 1, base.heads):
                cfg = replace(base, width=width, ff_width=ff_width)
                count = parameter_count(build_model(name, cfg))
                candidate = (abs(count - target), cfg, count)
                if best is None or candidate[0] < best[0]:
                    best = candidate
        assert best is not None
        configs[name], counts[name] = best[1], best[2]
    return configs, counts


def budget_report(counts: Dict[str, int]) -> Dict[str, float]:
    target = counts["transformer"]
    return {name: count / target for name, count in counts.items()}


def calibrate_to_target(base: ModelConfig, target_name: str = "hybrid",
                        names: Iterable[str] = ("transformer", "sliding", "recurrent", "hybrid"),
                        width_limit: int | None = None) -> Tuple[Dict[str, ModelConfig], Dict[str, int]]:
    """Calibrate every architecture to the parameter count of ``target_name``.

    The original harness uses the Transformer as its reference. Later scale
    experiments need the inverse comparison as well: a hybrid research model
    is the target and every baseline must be matched to it.
    """
    names = tuple(names)
    if target_name not in names:
        raise ValueError("target_name must be included in names")
    target_model = build_model(target_name, base)
    target_parameters = parameter_count(target_model)
    del target_model
    gc.collect()
    configs = {target_name: base}
    counts = {target_name: target_parameters}
    max_width = width_limit or max(base.width, base.heads)
    width_values = tuple(sorted({
        max(base.heads, min(max_width, int(round(value / base.heads) * base.heads)))
        for value in (base.width // 2, base.width * 3 // 4, base.width,
                      base.width * 5 // 4, base.width * 3 // 2, max_width)
    }))
    for name in names:
        if name == target_name:
            continue
        best = None
        def count_for(config: ModelConfig) -> int:
            candidate_model = build_model(name, config)
            count = parameter_count(candidate_model)
            del candidate_model
            gc.collect()
            return count
        for width in width_values:
            low_ff = max(width, base.ff_width // 4)
            high_ff = max(low_ff, base.ff_width * 8)
            low_cfg = replace(base, width=width, ff_width=low_ff)
            high_cfg = replace(base, width=width, ff_width=high_ff)
            low_count = count_for(low_cfg)
            high_count = count_for(high_cfg)
            if high_count == low_count:
                ff = low_ff
            else:
                estimated = low_ff + (target_parameters - low_count) * (high_ff - low_ff) / (high_count - low_count)
                ff = int(round(max(low_ff, min(high_ff, estimated)) / base.heads) * base.heads)
            candidate_cfg = replace(base, width=width, ff_width=ff)
            candidate_count = count_for(candidate_cfg)
            candidate = (abs(candidate_count - target_parameters), candidate_cfg, candidate_count)
            if best is None or candidate[0] < best[0]:
                best = candidate
        assert best is not None
        configs[name], counts[name] = best[1], best[2]
    return configs, counts
