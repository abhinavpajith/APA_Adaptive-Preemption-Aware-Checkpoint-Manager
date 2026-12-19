"""Tests for deterministic simulation, conservation invariant, and atomic vs non-atomic."""

import math

from apa.apa_hazard import fit_hazard_model
from apa.apa_models import ApaCostParams
from apa.apa_simulator import compare_all_strategies, simulate_strategy
from apa.apa_traces import generate_eval_eviction_schedule, generate_synthetic_traces


def test_conservation_invariant_holds_all_strategies() -> None:
    df = generate_synthetic_traces(n_runs=600, seed=19, regime="diurnal")
    model = fit_hazard_model(df, mode="weibull_diurnal", gpu_type="RTX_4090", region="us-east")
    sched = generate_eval_eviction_schedule(seed=77, start_hour_utc=12.0, horizon_min=12000.0)
    params = ApaCostParams(delta_min=2.0, restore_min=2.0, instance_rate_usd_hr=0.42, atomic=True)

    results = compare_all_strategies(sched, model, params, target_useful_min=720.0, start_hour_utc=12.0)
    for res in results.values():
        reconstructed = (
            res.completed_useful_min + res.ckpt_io_min + res.wasted_rollback_min + res.restore_min
        )
        assert math.isclose(reconstructed, res.total_billed_min, abs_tol=1e-2)
        if res.completed:
            assert math.isclose(res.completed_useful_min, 720.0, abs_tol=1e-2)


def test_non_atomic_mid_write_eviction_corrupts_prior_checkpoint() -> None:
    df = generate_synthetic_traces(n_runs=100, seed=5, regime="stationary")
    model = fit_hazard_model(df, mode="constant")
    # First instance lives 21 min: finishes 20m compute, evicted halfway through 2m write!
    # Wait: make instance live 43 min so block 1 commits at 22m, block 2 evicted mid-write at 43m!
    sched = [43.0, 200.0]
    p_atomic = ApaCostParams(delta_min=2.0, restore_min=1.0, instance_rate_usd_hr=1.0, atomic=True)
    p_non = ApaCostParams(delta_min=2.0, restore_min=1.0, instance_rate_usd_hr=1.0, atomic=False)

    r_a = simulate_strategy("fixed", sched, model, p_atomic, target_useful_min=60.0, fixed_interval_min=20.0)
    r_n = simulate_strategy("fixed", sched, model, p_non, target_useful_min=60.0, fixed_interval_min=20.0)
    assert r_a.num_corrupted_writes == 0
    assert r_n.num_corrupted_writes == 1
    assert r_n.wasted_rollback_min > r_a.wasted_rollback_min
    assert r_n.total_cost_usd > r_a.total_cost_usd
