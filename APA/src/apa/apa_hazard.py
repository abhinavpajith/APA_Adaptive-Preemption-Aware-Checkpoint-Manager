"""Survival analysis and time-varying hazard estimation from censored spot traces."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from apa.apa_models import ApaHazardModel


def compute_kaplan_meier(
    durations_min: np.ndarray,
    evicted: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Compute Kaplan-Meier survival curve handling right-censored completions."""
    if len(durations_min) == 0:
        return [0.0], [1.0]

    order = np.argsort(durations_min)
    d = durations_min[order]
    e = evicted[order]

    event_times = np.unique(d[e == 1])
    times = [0.0]
    surv = [1.0]
    s_cur = 1.0
    for t in event_times:
        at_risk = int(np.sum(d >= t))
        events = int(np.sum((d == t) & (e == 1)))
        if at_risk > 0:
            s_cur *= 1.0 - (events / at_risk)
        times.append(round(float(t), 3))
        surv.append(round(float(max(s_cur, 0.0)), 6))
    return times, surv


def fit_weibull_mle(
    durations_min: np.ndarray,
    evicted: np.ndarray,
) -> tuple[float, float]:
    """Fit right-censored Weibull(shape k, scale eta_min) via maximum likelihood."""
    t = np.clip(durations_min.astype(float), 1e-3, None)
    e = evicted.astype(float)
    n_events = float(np.sum(e))
    total_exp = float(np.sum(t))

    if n_events < 5 or total_exp <= 0:
        fallback_eta = max(total_exp / max(n_events, 1.0), 10.0)
        return 1.0, float(fallback_eta)

    fallback_eta = max(total_exp / n_events, 10.0)
    x0 = np.array([0.0, np.log(fallback_eta)], dtype=float)

    def neg_log_lik(params: np.ndarray) -> float:
        log_k, log_eta = params
        k = np.exp(log_k)
        eta = np.exp(log_eta)
        scaled = np.clip(t / eta, 1e-9, 1e6)
        ll_events = np.sum(e * (log_k - log_eta + (k - 1.0) * np.log(scaled)))
        ll_surv = -np.sum(scaled ** k)
        val = -(ll_events + ll_surv)
        if not np.isfinite(val):
            return 1e18
        return float(val)

    res = minimize(
        neg_log_lik,
        x0,
        method="L-BFGS-B",
        bounds=[(np.log(0.25), np.log(5.0)), (np.log(1.0), np.log(1e6))],
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        return 1.0, float(fallback_eta)
    return float(np.exp(res.x[0])), float(np.exp(res.x[1]))


def compute_hourly_hazard(
    start_hours_utc: np.ndarray,
    durations_min: np.ndarray,
    evicted: np.ndarray,
    prior_exposure_hr: float = 4.0,
) -> tuple[list[float], list[float]]:
    """Compute Empirical-Bayes smoothed hourly eviction rate (per min) and relative multiplier.

    Allocates each run's exact exposure duration across UTC hour buckets [0..23],
    preventing bias when long runs cross midnight or span peak/off-peak hours.
    """
    exposure_min = np.zeros(24, dtype=float)
    events = np.zeros(24, dtype=float)

    for sh, dur, ev in zip(start_hours_utc, durations_min, evicted):
        rem = float(dur)
        cur_hr = float(sh) % 24.0
        while rem > 1e-9:
            bucket = int(cur_hr) % 24
            min_to_boundary = (1.0 - (cur_hr - np.floor(cur_hr))) * 60.0
            step = min(rem, max(min_to_boundary, 1e-6))
            exposure_min[bucket] += step
            rem -= step
            if rem <= 1e-9 and int(ev) == 1:
                events[bucket] += 1.0
            cur_hr = (cur_hr + step / 60.0) % 24.0

    total_events = float(np.sum(events))
    total_exp = float(np.sum(exposure_min))
    global_rate_min = max(total_events / max(total_exp, 1e-6), 1e-6)

    prior_min = max(prior_exposure_hr * 60.0, 0.0)
    hourly_rate = (events + prior_min * global_rate_min) / np.maximum(
        exposure_min + prior_min, 1e-6
    )

    # Exposure-weighted normalization so multipliers average 1.0 over observed person-time
    if total_exp > 0:
        w_avg = float(np.sum(hourly_rate * exposure_min) / total_exp)
    else:
        w_avg = global_rate_min
    multipliers = hourly_rate / max(w_avg, 1e-9)
    return [round(float(x), 8) for x in hourly_rate], [round(float(x), 4) for x in multipliers]


def fit_hazard_model(
    df: pd.DataFrame,
    mode: str = "weibull_diurnal",
    gpu_type: str | None = None,
    region: str | None = None,
    prior_exposure_hr: float = 4.0,
) -> ApaHazardModel:
    """Fit survival & hazard model from trace DataFrame with optional GPU/region filter."""
    valid_modes = {"constant", "weibull", "diurnal", "weibull_diurnal"}
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {sorted(valid_modes)}")

    sub = df
    gpu_label = "ALL"
    reg_label = "ALL"

    if gpu_type and gpu_type != "ALL":
        filt = sub[sub["gpu_type"] == gpu_type]
        if len(filt) >= 15:
            sub = filt
            gpu_label = gpu_type
    if region and region != "ALL":
        filt = sub[sub["region"] == region]
        if len(filt) >= 15:
            sub = filt
            reg_label = region

    durations = sub["duration_min"].to_numpy(dtype=float)
    evicted = sub["evicted"].to_numpy(dtype=int)
    start_hours = sub["start_hour_utc"].to_numpy(dtype=float)

    n_runs = len(sub)
    n_evictions = int(np.sum(evicted))
    total_exp = float(np.sum(durations))
    const_lambda = max(n_evictions / max(total_exp, 1e-6), 1e-6)

    k, eta = fit_weibull_mle(durations, evicted)
    hourly_rate, hourly_mult = compute_hourly_hazard(
        start_hours, durations, evicted, prior_exposure_hr=prior_exposure_hr
    )
    km_t, km_s = compute_kaplan_meier(durations, evicted)

    return ApaHazardModel(
        mode=mode,
        n_runs=n_runs,
        n_evictions=n_evictions,
        total_exposure_min=round(total_exp, 2),
        const_lambda_per_min=float(const_lambda),
        weibull_shape=round(k, 4),
        weibull_scale_min=round(eta, 2),
        hourly_hazard_per_min=hourly_rate,
        hourly_multiplier=hourly_mult,
        km_times_min=km_t,
        km_survival=km_s,
        gpu_type=gpu_label,
        region=reg_label,
    )
