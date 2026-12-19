"""Tests for Kaplan-Meier, Weibull MLE, and hourly Empirical-Bayes hazard modeling."""

import numpy as np

from apa.apa_hazard import compute_kaplan_meier, fit_hazard_model, fit_weibull_mle
from apa.apa_traces import generate_synthetic_traces


def test_kaplan_meier_monotone_and_bounded() -> None:
    durations = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    evicted = np.array([1, 0, 1, 0, 1])
    times, surv = compute_kaplan_meier(durations, evicted)
    assert times[0] == 0.0 and surv[0] == 1.0
    assert all(surv[i] >= surv[i + 1] for i in range(len(surv) - 1))
    assert all(0.0 <= s <= 1.0 for s in surv)


def test_weibull_mle_recovers_exponential_shape() -> None:
    rng = np.random.default_rng(123)
    true_eta = 180.0
    raw = rng.exponential(scale=true_eta, size=800)
    censor = rng.uniform(60.0, 420.0, size=800)
    dur = np.minimum(raw, censor)
    ev = (raw <= censor).astype(int)
    k, eta = fit_weibull_mle(dur, ev)
    assert 0.85 <= k <= 1.15
    assert 140.0 <= eta <= 220.0


def test_diurnal_model_detects_peak_hour_spike() -> None:
    df = generate_synthetic_traces(n_runs=1600, seed=55, regime="diurnal")
    model = fit_hazard_model(df, mode="weibull_diurnal", gpu_type="ALL", region="ALL")
    peak_h = model.hourly_hazard_per_min[16]
    offpeak_h = model.hourly_hazard_per_min[4]
    assert peak_h > offpeak_h * 2.0
    assert model.hazard_rate(60.0, 16.0) > model.hazard_rate(60.0, 4.0)
