# APA Architecture & Math Reference

## System Pipeline (100% Offline)

```text
Local Disk I/O Bench (apa_io_bench.py) ──┐
                                         ├──▶ ApaCostParams (δ, R, $/hr, atomic)
Storage Presets (apa_config.yaml) ───────┘

Historical/Synthetic Traces CSV (apa_traces.py)
        │
        ▼
Survival & Hazard Fit (apa_hazard.py)
  • Kaplan-Meier S(t) (right-censored)
  • Weibull(k, η) MLE via scipy.optimize.minimize
  • Empirical-Bayes hourly UTC hazard multiplier
        │
        ▼
Interval Optimizer (apa_calculator.py)
  • Young (1974) & Daly (2006) static baselines
  • Exact constant-hazard renewal solver
  • Adaptive time-varying hazard solver (scipy.optimize.minimize_scalar)
        │
        ▼
Trace-Driven Simulator (apa_simulator.py) ──▶ Cost-Saved Dashboard (apa_dashboard.py)
  • Identical held-out eviction schedule         + JSON/CSV Export (apa_report.py)
  • 4 strategies: none / fixed / static_daly / adaptive
  • Exact wall-time conservation invariant

Offline Lifecycle Harness (apa_offline_runner.py + apa_worker.py)
  • YAML job & matrix sweep configs (apa_config.py)
  • Local subprocess worker with atomic fsync + os.replace checkpoints
  • Simulated preemption, multi-stage pipelines, budget guard, stale-PID reconcile
```

## Core Equations

1. **Constant-hazard baselines** (MTBF $M = 1/\lambda$, checkpoint write time $\delta$):
   - Young (1974): $\tau^* \approx \sqrt{2\delta M}$
   - Daly (2006, for $\delta < M/2$):
     $\tau^* \approx \sqrt{2\delta M}\left(1 + \frac{1}{3}\sqrt{\frac{\delta}{2M}} + \frac{1}{9}\frac{\delta}{2M}\right) - \delta$
2. **Exact constant-hazard renewal expected time per block** (atomic checkpoints, restart latency $R$):
   $$C_{\text{atomic}}(\tau) = \left(e^{\lambda(\tau+\delta)} - 1\right)(M + R)$$
   For non-atomic in-place overwrites, an eviction mid-write also corrupts the prior committed block:
   $$C_{\text{non-atomic}}(\tau) = \left(e^{\lambda(\tau+\delta)} - 1\right)(M + R) + \left(e^{\lambda\delta} - 1\right)(\tau + \delta)$$
3. **Adaptive time-varying objective:**
   Over local run age $t_0$ and UTC hour $u_0$, integrate $h(t_0 + s, u_0 + s/60)$ across compute $[0, \tau]$ and write $[\tau, \tau + \delta]$ to compute exact cycle survival $p_c, p_w$, expected partial losses $E[W_c], E[W_w]$, and minimize expected $/useful-hour with `scipy.optimize.minimize_scalar`.
4. **Conservation invariant in `apa_simulator.py`:**
   `completed_useful_min + ckpt_io_min + wasted_rollback_min + restore_min == total_billed_min`
