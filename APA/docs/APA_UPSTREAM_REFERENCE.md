# Reference Note & Offline Testing Scope

APA is a standalone offline project inspired by the publicly documented architecture of **CloudComputeManager** (`https://github.com/fl-sean03/cloudcomputemanager`).

## What was referenced conceptually
Based on the repository's public README and top-level structure (no internal Vast.ai credentials or paid cloud APIs are used or required):
- YAML job configuration with `${VAR}` substitution and reusable workload templates
- Cartesian-product parameter-matrix sweep YAML with `--dry-run` preview
- Multi-stage pipeline progression (`equilibration -> production -> analysis`)
- Crash-safe checkpointing, preemption trap -> save -> restore -> resume
- Per-job budget limit enforcement and stale-state reconciliation after downtime
- Local event-driven observability

## What APA adds (offline-only)
1. **Disk I/O Overhead Benchmark (`apa_io_bench.py`)**: Real local sequential write + `os.fsync()` + atomic `os.replace()` + optional zlib compression, plus configurable network/object storage presets.
2. **Survival & Hazard Modeling (`apa_hazard.py`)**: Right-censored Kaplan-Meier, Weibull MLE, and Empirical-Bayes smoothed diurnal UTC hazard rates.
3. **Adaptive Checkpoint Interval Calculator (`apa_calculator.py`)**: Young/Daly baselines plus numerical non-homogeneous renewal optimization supporting atomic vs. non-atomic checkpoints, restore latency, and per-checkpoint fees.
4. **Trace-Driven Cost-Saved Simulator & Dashboard (`apa_simulator.py`, `apa_dashboard.py`)**: Replays held-out spot-eviction schedules across 4 strategies (`none`, `fixed`, `static_daly`, `adaptive`) and visualizes savings, wasted-time reduction, hazard/interval overlays, and sensitivity heatmaps.
5. **Cross-Platform Offline Lifecycle Harness (`apa_offline_runner.py`, `apa_worker.py`)**: Exercises multi-stage execution, simulated preemption, atomic checkpoint recovery, budget guards, and stale-PID reconciliation directly on Windows, Linux, or macOS without SSH, rsync, or Vast.ai.

## Honest Scope Disclosures
- APA does **not** connect to Vast.ai, AWS, GCP, or Azure and incurs zero cloud charges.
- Default traces in `data/apa_traces_sample.csv` are **synthetic** (modeled with realistic diurnal spikes, Weibull aging, and right censoring); real savings on production workloads depend on the actual provider trace uploaded.
- Local SSD benchmarks measure real OS/filesystem write overhead; remote WAN/NFS contention is approximated through configurable throughput presets.
