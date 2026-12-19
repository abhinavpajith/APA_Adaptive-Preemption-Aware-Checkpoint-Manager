"""Typer CLI entry point (`apa`) for offline optimization, simulation, and testing."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from apa.apa_calculator import optimize_adaptive_interval, optimize_static_interval
from apa.apa_config import (
    expand_sweep_matrix,
    get_storage_preset,
    load_templates,
    resolve_job_spec,
)
from apa.apa_hazard import fit_hazard_model
from apa.apa_io_bench import run_local_io_benchmark
from apa.apa_models import ApaCostParams
from apa.apa_offline_runner import ApaOfflineRunner
from apa.apa_report import export_summary_bundle, format_comparison_table
from apa.apa_simulator import compare_all_strategies
from apa.apa_traces import (
    generate_eval_eviction_schedule,
    generate_synthetic_traces,
    load_traces_csv,
    save_traces_csv,
)

app = typer.Typer(
    name="apa",
    help="APA: Adaptive Preemption-Aware Checkpoint Manager (offline edition).",
    no_args_is_help=True,
)
console = Console()


def _parse_kv_pairs(items: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise typer.BadParameter(f"Expected KEY=VALUE, got '{item}'")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


@app.command("io-bench")
def cmd_io_bench(
    payload_mb: float = typer.Option(32.0, help="Test payload size in MB."),
    use_fsync: bool = typer.Option(True, help="Include os.fsync() commit barrier."),
    compress: bool = typer.Option(False, help="Enable zlib level-1 compression."),
    checkpoint_gb: float = typer.Option(8.0, help="Target checkpoint size to project (GB)."),
    repeats: int = typer.Option(2, help="Number of timed repetitions."),
) -> None:
    """Benchmark local disk write, fsync, atomic rename, and read throughput."""
    res = run_local_io_benchmark(
        payload_mb=payload_mb, use_fsync=use_fsync, compress=compress, repeats=repeats
    )
    est_min = res.checkpoint_duration_min(checkpoint_gb)
    console.print_json(json.dumps({**res.to_dict(), "projected_min_for_gb": {checkpoint_gb: round(est_min, 3)}}))


@app.command("generate-traces")
def cmd_generate_traces(
    output: Path = typer.Option(Path("data/apa_traces_sample.csv"), help="Output CSV path."),
    n_runs: int = typer.Option(2400, help="Number of synthetic spot run records."),
    seed: int = typer.Option(2026, help="Random seed."),
    regime: str = typer.Option("diurnal", help="Hazard regime: diurnal | bursty | stationary."),
) -> None:
    """Generate a right-censored synthetic spot-eviction trace CSV."""
    df = generate_synthetic_traces(n_runs=n_runs, seed=seed, regime=regime)
    path = save_traces_csv(df, output)
    evict_pct = 100.0 * df["evicted"].mean()
    console.print(f"[green]Saved {len(df)} traces to {path}[/green] (eviction rate: {evict_pct:.1f}%)")


@app.command("optimize")
def cmd_optimize(
    traces: Path = typer.Option(Path("data/apa_traces_sample.csv"), help="Trace CSV path."),
    gpu_type: str = typer.Option("RTX_4090", help="GPU class filter."),
    region: str = typer.Option("us-east", help="Region filter."),
    mode: str = typer.Option("weibull_diurnal", help="constant | weibull | diurnal | weibull_diurnal"),
    preset: str = typer.Option("object_store", help="Storage preset name."),
    ckpt_gb: float = typer.Option(8.0, help="Checkpoint size (GB)."),
    rate_usd_hr: float = typer.Option(0.42, help="Spot rate ($/hr)."),
    restore_min: float = typer.Option(2.0, help="Restart/reload time (min)."),
    hour_utc: float = typer.Option(16.0, help="Current UTC hour."),
    age_min: float = typer.Option(45.0, help="Current instance age (min)."),
    atomic: bool = typer.Option(True, help="Atomic write-then-rename enabled."),
) -> None:
    """Compute Young, Daly, exact constant, and adaptive optimal checkpoint intervals."""
    df = load_traces_csv(traces)
    model = fit_hazard_model(df, mode=mode, gpu_type=gpu_type, region=region)
    sp = get_storage_preset(preset)
    delta_min = (ckpt_gb * 1024.0 / sp.write_mb_s + sp.commit_overhead_s) / 60.0
    params = ApaCostParams(
        delta_min=delta_min,
        restore_min=restore_min,
        instance_rate_usd_hr=rate_usd_hr,
        checkpoint_storage_usd=sp.per_checkpoint_usd,
        atomic=atomic,
    )
    young = optimize_static_interval(model, params, method="young")
    daly = optimize_static_interval(model, params, method="daly")
    exact = optimize_static_interval(model, params, method="exact_constant")
    adap = optimize_adaptive_interval(model, age_min=age_min, hour_utc=hour_utc, params=params)

    tbl = Table(title=f"APA Checkpoint Interval Recommendations ({gpu_type} / {region}, δ={delta_min:.2f}m)")
    tbl.add_column("Method")
    tbl.add_column("Interval (min)", justify="right")
    tbl.add_column("Est $/useful hr", justify="right")
    tbl.add_column("Overhead %", justify="right")
    tbl.add_column("Local Hazard/hr", justify="right")
    for r in (young, daly, exact, adap):
        tbl.add_row(
            r.strategy,
            f"{r.interval_min:.2f}",
            f"${r.expected_cost_per_useful_hr:.3f}",
            f"{100.0 * r.expected_overhead_ratio:.1f}%",
            f"{r.effective_hazard_per_hr:.3f}",
        )
    console.print(tbl)


@app.command("simulate")
def cmd_simulate(
    traces: Path = typer.Option(Path("data/apa_traces_sample.csv"), help="Training trace CSV."),
    gpu_type: str = typer.Option("RTX_4090", help="GPU class."),
    region: str = typer.Option("us-east", help="Region."),
    regime: str = typer.Option("diurnal", help="Eval regime: diurnal | bursty | stationary."),
    mode: str = typer.Option("weibull_diurnal", help="Hazard model mode."),
    preset: str = typer.Option("object_store", help="Storage preset."),
    ckpt_gb: float = typer.Option(8.0, help="Checkpoint size (GB)."),
    rate_usd_hr: float = typer.Option(0.42, help="Spot rate ($/hr)."),
    restore_min: float = typer.Option(2.0, help="Restart/reload time (min)."),
    fixed_min: float = typer.Option(45.0, help="Fixed baseline interval (min)."),
    target_hours: float = typer.Option(24.0, help="Target useful compute hours."),
    start_hour: float = typer.Option(12.0, help="Start hour UTC."),
    seed: int = typer.Option(2026, help="Evaluation schedule seed."),
    atomic: bool = typer.Option(True, help="Atomic write-then-rename."),
    export_dir: Path | None = typer.Option(None, help="Optional folder for JSON/CSV report."),
) -> None:
    """Replay held-out spot evictions across all 4 strategies and print cost savings."""
    df = load_traces_csv(traces)
    model = fit_hazard_model(df, mode=mode, gpu_type=gpu_type, region=region)
    sp = get_storage_preset(preset)
    delta_min = (ckpt_gb * 1024.0 / sp.write_mb_s + sp.commit_overhead_s) / 60.0
    params = ApaCostParams(
        delta_min=delta_min,
        restore_min=restore_min,
        instance_rate_usd_hr=rate_usd_hr,
        checkpoint_storage_usd=sp.per_checkpoint_usd,
        atomic=atomic,
    )
    sched = generate_eval_eviction_schedule(
        seed=seed,
        start_hour_utc=start_hour,
        horizon_min=max(target_hours * 60.0 * 12.0, 9600.0),
        gpu_type=gpu_type,
        region=region,
        regime=regime,
    )
    results = compare_all_strategies(
        eviction_schedule_min=sched,
        model=model,
        params=params,
        target_useful_min=target_hours * 60.0,
        start_hour_utc=start_hour,
        fixed_interval_min=fixed_min,
    )
    console.print(format_comparison_table(results))
    if export_dir:
        jp, cp = export_summary_bundle(
            results,
            model,
            {"gpu_type": gpu_type, "region": region, "regime": regime, "ckpt_gb": ckpt_gb, "seed": seed},
            output_dir=export_dir,
        )
        console.print(f"[green]Exported {jp} and {cp}[/green]")


@app.command("sweep")
def cmd_sweep(
    sweep_file: Path = typer.Argument(..., help="Path to sweep YAML matrix."),
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Preview jobs or run locally."),
) -> None:
    """Expand a Cartesian-product YAML parameter sweep (offline preview by default)."""
    jobs = expand_sweep_matrix(sweep_file)
    console.print(f"Expanded [bold]{len(jobs)}[/bold] sweep jobs (dry_run={dry_run}):")
    for j in jobs:
        console.print(f"  {j['index']:02d}. {j['job_name']}  params={j['params']}")


@app.command("templates")
def cmd_templates(
    templates_file: Path = typer.Option(Path("configs/apa_templates.yaml"), help="Templates YAML."),
) -> None:
    """List built-in APA workload templates."""
    tpls = load_templates(templates_file)
    tbl = Table(title="APA Built-in Job Templates")
    tbl.add_column("Template")
    tbl.add_column("GPU")
    tbl.add_column("Checkpoint")
    tbl.add_column("Atomic")
    for name, body in tpls.items():
        res = body.get("resources", {})
        ck = body.get("checkpoint", {})
        tbl.add_row(name, str(res.get("gpu_type", "-")), str(ck.get("pattern", "-")), str(ck.get("atomic", True)))
    console.print(tbl)


@app.command("test-offline")
def cmd_test_offline(
    job_file: Path = typer.Option(Path("configs/apa_job.yaml"), help="Offline job YAML spec."),
    templates_file: Path = typer.Option(Path("configs/apa_templates.yaml"), help="Templates YAML."),
    run_root: Path = typer.Option(Path("apa_runs"), help="Directory for logs/checkpoints."),
    set_var: list[str] = typer.Option([], "--set", help="Override ${VAR} as KEY=VALUE."),
) -> None:
    """Run an offline multi-stage job with simulated preemption and atomic checkpoint recovery."""
    vars_map = _parse_kv_pairs(set_var)
    spec = resolve_job_spec(job_file, variables=vars_map, templates_path=templates_file)
    runner = ApaOfflineRunner(run_root=run_root)
    stale = runner.reconcile()
    if stale:
        console.print(f"[yellow]Reconciled stale jobs: {stale}[/yellow]")
    result = runner.run_job(spec)
    console.print_json(json.dumps(result))
    if result.get("status") != "completed":
        raise typer.Exit(code=1)


@app.command("dashboard")
def cmd_dashboard() -> None:
    """Launch the local Streamlit cost-saved dashboard."""
    dash_path = Path(__file__).with_name("apa_dashboard.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dash_path)], check=True)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
