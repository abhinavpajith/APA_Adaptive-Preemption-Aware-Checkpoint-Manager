"""Analytical (Young, Daly) and adaptive numerical checkpoint interval optimizers."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

from apa.apa_models import ApaCostParams, ApaHazardModel, ApaIntervalResult

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def young_interval_min(delta_min: float, mtbf_min: float) -> float:
    """Young's (1974) first-order optimal checkpoint interval in minutes."""
    d = max(float(delta_min), 1e-6)
    m = max(float(mtbf_min), 1e-6)
    return math.sqrt(2.0 * d * m)


def daly_interval_min(delta_min: float, mtbf_min: float) -> tuple[float, bool, str]:
    """Daly's (2006) higher-order optimal checkpoint interval in minutes."""
    d = max(float(delta_min), 1e-6)
    m = max(float(mtbf_min), 1e-6)
    if d >= 0.5 * m:
        return (
            d,
            False,
            f"Checkpoint write ({d:.2f} min) >= 0.5 * MTBF ({0.5 * m:.2f} min); "
            "constant-hazard checkpointing is infeasible without faster I/O.",
        )
    ratio = d / (2.0 * m)
    tau = math.sqrt(2.0 * d * m) * (1.0 + (1.0 / 3.0) * math.sqrt(ratio) + (1.0 / 9.0) * ratio) - d
    return max(tau, 0.25), True, ""


def exact_constant_cost_per_useful_hr(
    tau_min: float,
    lambda_per_min: float,
    params: ApaCostParams,
) -> tuple[float, float, float]:
    """Exact renewal-theory expected cost ($/useful hr), overhead ratio, and survival prob."""
    tau = max(float(tau_min), 1e-4)
    lam = max(float(lambda_per_min), 1e-7)
    delta = max(float(params.delta_min), 0.0)
    restore = max(float(params.restore_min), 0.0)
    mtbf = 1.0 / lam

    x_tot = min(lam * (tau + delta), 45.0)
    x_del = min(lam * delta, 45.0)
    exp_tot = math.exp(x_tot)
    exp_del = math.exp(x_del)

    expected_time = (exp_tot - 1.0) * (mtbf + restore)
    if not params.atomic:
        expected_time += (exp_del - 1.0) * (tau + delta)

    expected_storage_usd = params.checkpoint_storage_usd * exp_del
    expected_cost_usd = params.rate_per_min * expected_time + expected_storage_usd
    cost_per_useful_hr = 60.0 * expected_cost_usd / tau
    overhead_ratio = max(expected_time / tau - 1.0, 0.0)
    survival_prob = math.exp(-lam * (tau + delta))
    return cost_per_useful_hr, overhead_ratio, survival_prob


def adaptive_cost_per_useful_hr(
    tau_min: float,
    model: ApaHazardModel,
    age_min: float,
    hour_utc: float,
    params: ApaCostParams,
    n_compute_steps: int = 28,
    n_write_steps: int = 12,
) -> tuple[float, float, float, float]:
    """Expected $/useful hr under time-varying hazard h(age_min + s, hour_utc + s/60).

    Returns (cost_per_useful_hr, overhead_ratio, survival_prob, mean_hazard_per_min).
    """
    tau = max(float(tau_min), 1e-4)
    delta = max(float(params.delta_min), 0.0)
    restore = max(float(params.restore_min), 0.0)

    # Compute phase grid [0, tau]
    s_c = np.linspace(0.0, tau, n_compute_steps)
    h_c = np.array([model.hazard_rate(age_min + s, hour_utc + s / 60.0) for s in s_c], dtype=float)
    ds_c = np.diff(s_c)
    lam_inc_c = 0.5 * (h_c[:-1] + h_c[1:]) * ds_c
    cum_c = np.concatenate(([0.0], np.cumsum(lam_inc_c)))
    lambda_c = float(cum_c[-1])
    p_c = math.exp(-min(lambda_c, 45.0))

    # Expected time lost given eviction occurs during compute phase
    if 1.0 - p_c > 1e-10:
        dens_c = h_c * np.exp(-np.clip(cum_c, 0.0, 45.0))
        num_c = float(_trapezoid(s_c * dens_c, s_c))
        e_wait_c = num_c / (1.0 - p_c)
    else:
        e_wait_c = 0.5 * tau

    # Write phase grid [tau, tau + delta]
    if delta > 1e-9:
        s_w = np.linspace(0.0, delta, n_write_steps)
        h_w = np.array(
            [model.hazard_rate(age_min + tau + r, hour_utc + (tau + r) / 60.0) for r in s_w],
            dtype=float,
        )
        ds_w = np.diff(s_w)
        lam_inc_w = 0.5 * (h_w[:-1] + h_w[1:]) * ds_w
        cum_w = np.concatenate(([0.0], np.cumsum(lam_inc_w)))
        lambda_w = float(cum_w[-1])
        p_w = math.exp(-min(lambda_w, 45.0))
        if 1.0 - p_w > 1e-10:
            dens_w = h_w * np.exp(-np.clip(cum_w, 0.0, 45.0))
            num_w = float(_trapezoid(s_w * dens_w, s_w))
            e_wait_w = num_w / (1.0 - p_w)
        else:
            e_wait_w = 0.5 * delta
    else:
        lambda_w = 0.0
        p_w = 1.0
        e_wait_w = 0.0

    lambda_tot = lambda_c + lambda_w
    if lambda_tot > 30.0:
        return 1e12, 1e6, 0.0, lambda_tot / max(tau + delta, 1e-6)

    p_succ = math.exp(-lambda_tot)
    write_fail_loss = (tau + e_wait_w + restore) if params.atomic else (
        2.0 * tau + delta + e_wait_w + restore
    )
    cycle_num = (
        p_succ * (tau + delta)
        + (1.0 - p_c) * (e_wait_c + restore)
        + p_c * (1.0 - p_w) * write_fail_loss
    )
    expected_time = cycle_num / max(p_succ, 1e-12)
    expected_storage_usd = params.checkpoint_storage_usd / max(p_w, 1e-12)
    expected_cost_usd = params.rate_per_min * expected_time + expected_storage_usd
    cost_per_useful_hr = 60.0 * expected_cost_usd / tau
    overhead_ratio = max(expected_time / tau - 1.0, 0.0)
    mean_h = lambda_tot / max(tau + delta, 1e-6)
    return cost_per_useful_hr, overhead_ratio, p_succ, mean_h


def optimize_static_interval(
    model: ApaHazardModel,
    params: ApaCostParams,
    method: str = "exact_constant",
) -> ApaIntervalResult:
    """Compute a static global-hazard checkpoint interval."""
    lam = model.const_lambda_per_min
    mtbf = model.mtbf_min
    y_val = young_interval_min(params.delta_min, mtbf)
    d_val, feasible, warn = daly_interval_min(params.delta_min, mtbf)

    lo = max(params.min_interval_min, 0.25)
    hi = max(params.max_interval_min, lo + 0.5)

    if method == "young":
        tau = float(np.clip(y_val, lo, hi))
    elif method == "daly":
        tau = float(np.clip(d_val, lo, hi))
    else:
        res = minimize_scalar(
            lambda t: exact_constant_cost_per_useful_hr(t, lam, params)[0],
            bounds=(lo, hi),
            method="bounded",
        )
        tau = float(res.x)

    cost_hr, ovh, surv = exact_constant_cost_per_useful_hr(tau, lam, params)
    return ApaIntervalResult(
        strategy=f"static_{method}",
        interval_min=round(tau, 3),
        expected_cost_per_useful_hr=round(cost_hr, 4),
        expected_overhead_ratio=round(ovh, 4),
        effective_hazard_per_hr=round(lam * 60.0, 4),
        effective_mtbf_min=round(mtbf, 2),
        cycle_survival_prob=round(surv, 4),
        young_baseline_min=round(y_val, 3),
        daly_baseline_min=round(d_val, 3),
        feasible=feasible,
        warning=warn,
    )


def optimize_adaptive_interval(
    model: ApaHazardModel,
    age_min: float,
    hour_utc: float,
    params: ApaCostParams,
) -> ApaIntervalResult:
    """Solve numerically for optimal next checkpoint interval under time-varying hazard."""
    lo = max(params.min_interval_min, 0.25)
    hi = max(params.max_interval_min, lo + 0.5)

    # Coarse grid search guards against flat/multi-modal tails before bounded refinement
    grid = np.geomspace(lo, hi, 24)
    costs = [
        adaptive_cost_per_useful_hr(float(t), model, age_min, hour_utc, params)[0]
        for t in grid
    ]
    best_idx = int(np.argmin(costs))
    left = float(grid[max(best_idx - 2, 0)])
    right = float(grid[min(best_idx + 2, len(grid) - 1)])

    res = minimize_scalar(
        lambda t: adaptive_cost_per_useful_hr(float(t), model, age_min, hour_utc, params)[0],
        bounds=(left, right),
        method="bounded",
        options={"xatol": 0.05},
    )
    tau = float(np.clip(res.x, lo, hi))
    cost_hr, ovh, surv, mean_h = adaptive_cost_per_useful_hr(
        tau, model, age_min, hour_utc, params
    )
    eff_mtbf = 1.0 / max(mean_h, 1e-6)
    y_val = young_interval_min(params.delta_min, model.mtbf_min)
    d_val, _, global_warn = daly_interval_min(params.delta_min, model.mtbf_min)

    feasible = params.delta_min < 0.5 * eff_mtbf
    warn = global_warn
    if not feasible:
        warn = (
            f"Local eviction intensity is high (write {params.delta_min:.2f} min >= "
            f"0.5 * local MTBF {0.5 * eff_mtbf:.2f} min); clamping to safe minimum."
        )

    return ApaIntervalResult(
        strategy="adaptive",
        interval_min=round(tau, 3),
        expected_cost_per_useful_hr=round(cost_hr, 4),
        expected_overhead_ratio=round(ovh, 4),
        effective_hazard_per_hr=round(mean_h * 60.0, 4),
        effective_mtbf_min=round(eff_mtbf, 2),
        cycle_survival_prob=round(surv, 4),
        young_baseline_min=round(y_val, 3),
        daly_baseline_min=round(d_val, 3),
        feasible=feasible,
        warning=warn,
    )
