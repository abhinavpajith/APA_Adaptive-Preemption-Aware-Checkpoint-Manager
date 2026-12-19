"""Synthetic historical spot-eviction trace generator and CSV loader/validator."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from apa.apa_models import ApaTraceRecord

REQUIRED_TRACE_COLUMNS = {
    "run_id",
    "gpu_type",
    "region",
    "start_hour_utc",
    "duration_min",
    "evicted",
    "spot_price_usd_hr",
}

GPU_PROFILES: dict[str, dict[str, float]] = {
    "RTX_3060": {"base_rate_per_hr": 0.14, "price_usd_hr": 0.10, "weibull_k": 1.20},
    "RTX_4090": {"base_rate_per_hr": 0.24, "price_usd_hr": 0.42, "weibull_k": 1.35},
    "A100_40GB": {"base_rate_per_hr": 0.34, "price_usd_hr": 1.15, "weibull_k": 1.15},
}

REGION_MULTIPLIER: dict[str, float] = {
    "us-east": 1.20,
    "eu-west": 0.90,
}


def diurnal_eviction_multiplier(hour_utc: float, regime: str = "diurnal") -> float:
    """Relative eviction multiplier by UTC hour.

    In 'diurnal' mode, mimics busy cloud capacity windows (13:00-21:00 UTC)
    with roughly 4x higher eviction intensity than off-peak night windows.
    """
    h = float(hour_utc) % 24.0
    if regime == "stationary":
        return 1.0
    if regime == "bursty":
        # Two sharp spikes + quiet valleys
        peak1 = 4.2 * np.exp(-0.5 * ((h - 15.0) / 2.2) ** 2)
        peak2 = 3.2 * np.exp(-0.5 * ((h - 20.5) / 1.6) ** 2)
        return float(0.28 + peak1 + peak2)
    # Default diurnal curve
    peak = 3.4 * np.exp(-0.5 * ((h - 16.5) / 3.2) ** 2)
    return float(0.32 + peak)


def sample_next_eviction_time(
    rng: np.random.Generator,
    start_hour_utc: float,
    base_rate_per_hr: float,
    weibull_k: float = 1.2,
    regime: str = "diurnal",
    age_offset_min: float = 0.0,
    max_horizon_min: float = 2880.0,
    dt_min: float = 1.0,
) -> float:
    """Sample next eviction duration (minutes) via non-homogeneous Poisson thinning/step integration."""
    t = 0.0
    rate_per_min = max(base_rate_per_hr / 60.0, 1e-6)
    eta_min = 1.0 / rate_per_min

    # Discrete survival step integration (exact for piecewise-constant dt_min=1 min)
    while t < max_horizon_min:
        age = max(age_offset_min + t + 0.5 * dt_min, 0.5)
        hr = (start_hour_utc + (t + 0.5 * dt_min) / 60.0) % 24.0
        # Weibull age factor normalized around typical 120-min run midpoint
        age_factor = weibull_k * ((age / eta_min) ** (weibull_k - 1.0)) if weibull_k != 1.0 else 1.0
        h_min = rate_per_min * age_factor * diurnal_eviction_multiplier(hr, regime=regime)
        h_min = min(max(h_min, 1e-6), 0.5)
        p_evict = 1.0 - np.exp(-h_min * dt_min)
        if rng.random() < p_evict:
            return float(t + rng.uniform(0.0, dt_min))
        t += dt_min
    return float(max_horizon_min)


def generate_synthetic_traces(
    n_runs: int = 2400,
    seed: int = 2026,
    regime: str = "diurnal",
    gpu_types: Iterable[str] | None = None,
    regions: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Generate right-censored historical spot-instance lifetime traces."""
    rng = np.random.default_rng(seed)
    gpus = list(gpu_types) if gpu_types else list(GPU_PROFILES.keys())
    regs = list(regions) if regions else list(REGION_MULTIPLIER.keys())

    rows: list[dict[str, object]] = []
    for i in range(1, n_runs + 1):
        gpu = gpus[int(rng.integers(0, len(gpus)))]
        reg = regs[int(rng.integers(0, len(regs)))]
        prof = GPU_PROFILES.get(gpu, GPU_PROFILES["RTX_4090"])
        reg_mult = REGION_MULTIPLIER.get(reg, 1.0)

        start_hour = float(rng.uniform(0.0, 24.0))
        planned_job_min = float(rng.uniform(45.0, 480.0))
        base_rate_hr = prof["base_rate_per_hr"] * reg_mult

        eviction_time = sample_next_eviction_time(
            rng=rng,
            start_hour_utc=start_hour,
            base_rate_per_hr=base_rate_hr,
            weibull_k=prof["weibull_k"] if regime != "stationary" else 1.0,
            regime=regime,
            max_horizon_min=max(planned_job_min + 60.0, 600.0),
            dt_min=1.0,
        )

        if eviction_time <= planned_job_min:
            duration_min = max(eviction_time, 1.0)
            evicted = 1
        else:
            duration_min = planned_job_min
            evicted = 0

        price_jitter = float(rng.uniform(0.88, 1.15))
        rows.append(
            ApaTraceRecord(
                run_id=f"apa_run_{i:05d}",
                gpu_type=gpu,
                region=reg,
                start_hour_utc=round(start_hour, 2),
                duration_min=round(duration_min, 2),
                evicted=evicted,
                spot_price_usd_hr=round(prof["price_usd_hr"] * price_jitter, 4),
                regime=regime,
            ).to_dict()
        )
    return pd.DataFrame(rows)


def generate_eval_eviction_schedule(
    seed: int = 999,
    start_hour_utc: float = 12.0,
    horizon_min: float = 6000.0,
    gpu_type: str = "RTX_4090",
    region: str = "us-east",
    regime: str = "diurnal",
    rate_scale: float = 1.0,
) -> list[float]:
    """Generate a held-out sequence of consecutive spot instance lifetimes (minutes)."""
    rng = np.random.default_rng(seed)
    prof = GPU_PROFILES.get(gpu_type, GPU_PROFILES["RTX_4090"])
    base_rate = prof["base_rate_per_hr"] * REGION_MULTIPLIER.get(region, 1.0) * rate_scale
    weibull_k = prof["weibull_k"] if regime != "stationary" else 1.0

    lifetimes: list[float] = []
    elapsed = 0.0
    while elapsed < horizon_min:
        cur_hour = (start_hour_utc + elapsed / 60.0) % 24.0
        life = sample_next_eviction_time(
            rng=rng,
            start_hour_utc=cur_hour,
            base_rate_per_hr=base_rate,
            weibull_k=weibull_k,
            regime=regime,
            max_horizon_min=2400.0,
            dt_min=1.0,
        )
        life = max(life, 1.5)
        lifetimes.append(round(life, 4))
        elapsed += life
    return lifetimes


def save_traces_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Save trace DataFrame to CSV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p


def load_traces_csv(path: str | Path) -> pd.DataFrame:
    """Load and validate a spot-eviction trace CSV."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Trace CSV not found: {p}")
    df = pd.read_csv(p)
    missing = REQUIRED_TRACE_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Trace CSV missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Trace CSV contains no rows.")

    df = df.copy()
    df["duration_min"] = pd.to_numeric(df["duration_min"], errors="raise")
    df["start_hour_utc"] = pd.to_numeric(df["start_hour_utc"], errors="raise") % 24.0
    df["evicted"] = pd.to_numeric(df["evicted"], errors="raise").astype(int)
    df["spot_price_usd_hr"] = pd.to_numeric(df["spot_price_usd_hr"], errors="raise")

    if (df["duration_min"] <= 0).any():
        raise ValueError("All duration_min values must be > 0.")
    if not set(df["evicted"].unique()).issubset({0, 1}):
        raise ValueError("evicted column must contain only 0 (completed) or 1 (evicted).")
    return df
