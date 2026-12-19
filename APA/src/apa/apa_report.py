"""Export APA simulation & optimization results to JSON/CSV snapshots (GitHub Pages ready)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from apa.apa_models import ApaHazardModel, ApaSimulationResult


def export_summary_bundle(
    results: dict[str, ApaSimulationResult],
    model: ApaHazardModel,
    meta: dict[str, Any],
    output_dir: str | Path = "apa_reports",
) -> tuple[Path, Path]:
    """Write a JSON snapshot + CSV comparison table for static portfolios or reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_rows = [r.summary_dict() for r in results.values()]
    csv_path = out / "apa_comparison.csv"
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    payload = {
        "project": "APA",
        "metadata": meta,
        "hazard_model": {
            "mode": model.mode,
            "gpu_type": model.gpu_type,
            "region": model.region,
            "n_runs": model.n_runs,
            "n_evictions": model.n_evictions,
            "mtbf_min": round(model.mtbf_min, 2),
            "weibull_shape": model.weibull_shape,
            "weibull_scale_min": model.weibull_scale_min,
            "hourly_multiplier": model.hourly_multiplier,
        },
        "strategies": {k: v.summary_dict() for k, v in results.items()},
    }
    json_path = out / "apa_report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return json_path, csv_path


def format_comparison_table(results: dict[str, ApaSimulationResult]) -> str:
    """Plain-text comparison table suitable for CLI and logs."""
    headers = (
        f"{'Strategy':<14} {'Cost($)':>9} {'Saved vs Fix':>13} {'Useful%':>8} "
        f"{'Ckpts':>6} {'Evicts':>7} {'Wasted(m)':>10} {'MeanTau(m)':>11}"
    )
    sep = "-" * len(headers)
    lines = [headers, sep]
    for name in ("none", "fixed", "static_daly", "adaptive"):
        if name not in results:
            continue
        r = results[name]
        lines.append(
            f"{name:<14} {r.total_cost_usd:>9.3f} {r.cost_saved_vs_fixed_pct:>12.1f}% "
            f"{r.efficiency_pct:>7.1f}% {r.num_checkpoints:>6d} {r.num_evictions:>7d} "
            f"{r.wasted_rollback_min:>10.1f} {r.mean_interval_min:>11.1f}"
        )
    return "\n".join(lines)
