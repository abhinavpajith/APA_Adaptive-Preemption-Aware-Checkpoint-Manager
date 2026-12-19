# APA — Adaptive Preemption-Aware Checkpoint Manager

An **offline** adaptive checkpoint interval calculator, survival/hazard estimator, trace-driven cost-saved simulator, Streamlit + Plotly dashboard, and local preemption-recovery test harness.

APA is inspired by the publicly documented YAML job lifecycle, sweep, and checkpoint-recovery concepts of [`fl-sean03/cloudcomputemanager`](https://github.com/fl-sean03/cloudcomputemanager), reimagined as a self-contained zero-cost engineering project that runs completely offline on Windows, Linux, or macOS without any GPU cloud account or API keys.

## What's Inside

- **Local Disk I/O Benchmark (`apa_io_bench.py`)**: Times real sequential write, `os.fsync()`, atomic `os.replace()`, optional zlib compression, and readback, plus configurable cloud storage presets.
- **Survival & Hazard Modeling (`apa_hazard.py`)**: Fits right-censored Kaplan-Meier survival curves, Weibull MLE aging models, and Empirical-Bayes smoothed UTC hourly hazard multipliers.
- **Adaptive Interval Calculator (`apa_calculator.py`)**: Compares Young (1974), Daly (2006), exact constant-hazard renewal math, and adaptive time-varying optimization (`scipy.optimize.minimize_scalar`) with atomic vs. non-atomic checkpoint models and restore latency.
- **Cost-Saved Simulator (`apa_simulator.py`)**: Replays identical held-out spot-eviction schedules across four policies (`none`, `fixed`, `static_daly`, `adaptive`) with exact wall-time conservation.
- **Interactive Dashboard (`apa_dashboard.py`)**: Streamlit + Plotly UI showing KPI savings, stacked time breakdowns, hazard vs. interval timeline overlays, sensitivity heatmaps, local I/O bench runner, trace CSV uploader, and offline lifecycle logs.
- **Offline Lifecycle Harness (`apa_offline_runner.py`, `apa_worker.py`)**: Runs multi-stage YAML pipelines in local subprocesses with atomic checkpointing, simulated preemption, budget guards, and stale-PID reconciliation.
- **Static Snapshot Exporter (`apa_report.py`)**: Writes `apa_reports/apa_report.json` and `apa_comparison.csv` for portfolio sites like GitHub Pages.

## Quick Start (VS Code / Windows PowerShell)

Requires **Python 3.11+**.

```powershell
# 1. Unzip APA.zip and open the APA/ folder in VS Code
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install APA in editable mode with dev tools
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 3. Run the automated offline test suite
pytest tests/

# 4. Run the full CLI demo (no cloud keys needed)
.\scripts\apa_run_offline_demo.ps1

# 5. Launch the interactive Cost-Saved Dashboard
apa dashboard
```

On **Linux / WSL / macOS**, activate with `source .venv/bin/activate` and run `bash scripts/apa_run_offline_demo.sh`.

## CLI Commands

| Command | Description |
| --- | --- |
| `apa io-bench` | Measure local disk write, `fsync`, and atomic rename throughput |
| `apa generate-traces` | Generate synthetic right-censored spot-eviction CSV traces |
| `apa optimize` | Compare Young, Daly, exact constant, and adaptive $\tau^*$ |
| `apa simulate` | Replay held-out spot evictions across 4 strategies and export reports |
| `apa sweep configs/apa_sweep.yaml --dry-run` | Expand a Cartesian parameter matrix offline |
| `apa templates` | List built-in APA workload templates |
| `apa test-offline` | Run a multi-stage local subprocess job with simulated preemption |
| `apa dashboard` | Start the local Streamlit + Plotly dashboard |

## Honest Scope Notes

- All default simulation numbers use **synthetic traces** in `data/apa_traces_sample.csv` (modeled with diurnal spikes, Weibull aging, and right-censored normal completions). Upload any real historical trace CSV following `data/apa_schema.md` to evaluate real provider datasets.
- Local disk benchmarks capture real OS/filesystem write overhead; remote WAN/object-store latency is modeled through presets in `configs/apa_config.yaml`.
- No cloud credentials, SSH keys, or paid GPUs are required or contacted.

## Push to GitHub

```bash
git init -b main
git add .
git commit -m "Initial APA offline release"
git remote add origin https://github.com/abhinavpajith/APA.git
git push -u origin main
```

GitHub Actions CI (`.github/workflows/apa_ci.yml`) runs automatically on push to verify compilation, unit tests, offline sweep preview, optimizer, and simulation export.

## License

MIT License — see `LICENSE`.
