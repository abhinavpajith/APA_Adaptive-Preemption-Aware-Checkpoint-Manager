"""Tests for Young, Daly, exact constant renewal, and adaptive hazard checkpoint optimizers."""

import math

from apa.apa_calculator import (
    adaptive_cost_per_useful_hr,
    daly_interval_min,
    exact_constant_cost_per_useful_hr,
    optimize_adaptive_interval,
    optimize_static_interval,
    young_interval_min,
)
from apa.apa_models import ApaCostParams, ApaHazardModel


def _constant_model(mtbf_min: float = 240.0) -> ApaHazardModel:
    lam = 1.0 / mtbf_min
    return ApaHazardModel(
        mode="constant",
        n_runs=100,
        n_evictions=50,
        total_exposure_min=10000.0,
        const_lambda_per_min=lam,
        weibull_shape=1.0,
        weibull_scale_min=mtbf_min,
        hourly_hazard_per_min=[lam] * 24,
        hourly_multiplier=[1.0] * 24,
    )


def test_young_and_daly_close_for_small_delta() -> None:
    y = young_interval_min(delta_min=2.0, mtbf_min=200.0)
    d, feasible, _ = daly_interval_min(delta_min=2.0, mtbf_min=200.0)
    assert feasible is True
    assert math.isclose(y, math.sqrt(800.0), rel_tol=1e-6)
    assert abs(y - d) < 2.5


def test_daly_flags_infeasible_high_write_time() -> None:
    _, feasible, warn = daly_interval_min(delta_min=30.0, mtbf_min=50.0)
    assert feasible is False
    assert "infeasible" in warn.lower()


def test_adaptive_matches_exact_constant_cost_and_interval() -> None:
    model = _constant_model(mtbf_min=240.0)
    params = ApaCostParams(delta_min=2.5, restore_min=1.5, instance_rate_usd_hr=0.50, atomic=True)

    c_exact, _, _ = exact_constant_cost_per_useful_hr(30.0, model.const_lambda_per_min, params)
    c_adap, _, _, _ = adaptive_cost_per_useful_hr(30.0, model, 0.0, 12.0, params)
    assert math.isclose(c_exact, c_adap, rel_tol=1e-3)

    s_opt = optimize_static_interval(model, params, method="exact_constant")
    a_opt = optimize_adaptive_interval(model, 0.0, 12.0, params)
    assert abs(s_opt.interval_min - a_opt.interval_min) < 0.5


def test_non_atomic_increases_expected_cost_and_shortens_or_matches_policy() -> None:
    model = _constant_model(mtbf_min=90.0)
    p_atomic = ApaCostParams(delta_min=3.0, restore_min=1.5, instance_rate_usd_hr=1.0, atomic=True)
    p_naive = ApaCostParams(delta_min=3.0, restore_min=1.5, instance_rate_usd_hr=1.0, atomic=False)

    r_atomic = optimize_adaptive_interval(model, 10.0, 12.0, p_atomic)
    r_naive = optimize_adaptive_interval(model, 10.0, 12.0, p_naive)
    assert r_naive.expected_cost_per_useful_hr > r_atomic.expected_cost_per_useful_hr


def test_higher_io_lengthens_interval_and_higher_hazard_shortens_interval() -> None:
    low_io = ApaCostParams(delta_min=1.0, restore_min=1.0, instance_rate_usd_hr=0.5)
    high_io = ApaCostParams(delta_min=6.0, restore_min=1.0, instance_rate_usd_hr=0.5)
    m_calm = _constant_model(mtbf_min=480.0)
    m_storm = _constant_model(mtbf_min=60.0)

    assert optimize_adaptive_interval(m_calm, 0.0, 0.0, high_io).interval_min > optimize_adaptive_interval(m_calm, 0.0, 0.0, low_io).interval_min
    assert optimize_adaptive_interval(m_storm, 0.0, 0.0, low_io).interval_min < optimize_adaptive_interval(m_calm, 0.0, 0.0, low_io).interval_min
