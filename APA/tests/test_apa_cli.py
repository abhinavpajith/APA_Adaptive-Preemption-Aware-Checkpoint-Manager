"""Smoke tests for the `apa` Typer CLI."""

from pathlib import Path

from typer.testing import CliRunner

from apa.apa_cli import app

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_templates_and_sweep_dry_run() -> None:
    r1 = runner.invoke(app, ["templates", "--templates-file", str(REPO_ROOT / "configs" / "apa_templates.yaml")])
    assert r1.exit_code == 0
    assert "apa-pytorch" in r1.output

    r2 = runner.invoke(app, ["sweep", str(REPO_ROOT / "configs" / "apa_sweep.yaml"), "--dry-run"])
    assert r2.exit_code == 0
    assert "Expanded 12 sweep jobs" in r2.output


def test_cli_optimize_and_simulate(tmp_path: Path) -> None:
    traces = str(REPO_ROOT / "data" / "apa_traces_sample.csv")
    r_opt = runner.invoke(app, ["optimize", "--traces", traces, "--gpu-type", "RTX_4090", "--region", "us-east"])
    assert r_opt.exit_code == 0
    assert "adaptive" in r_opt.output

    out_dir = tmp_path / "rep"
    r_sim = runner.invoke(
        app,
        ["simulate", "--traces", traces, "--target-hours", "8", "--export-dir", str(out_dir)],
    )
    assert r_sim.exit_code == 0
    assert (out_dir / "apa_report.json").exists()
    assert (out_dir / "apa_comparison.csv").exists()
