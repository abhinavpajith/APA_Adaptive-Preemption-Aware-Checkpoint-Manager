"""Interactive offline APA Cost-Saved Dashboard (Streamlit + Plotly)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from apa.apa_calculator import optimize_adaptive_interval, optimize_static_interval
from apa.apa_config import DEFAULT_STORAGE_PRESETS
from apa.apa_hazard import fit_hazard_model
from apa.apa_io_bench import run_local_io_benchmark
from apa.apa_models import ApaCostParams
from apa.apa_offline_runner import ApaOfflineRunner
from apa.apa_report import export_summary_bundle
from apa.apa_simulator import compare_all_strategies
from apa.apa_traces import (
    generate_eval_eviction_schedule,
    generate_synthetic_traces,
    load_traces_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_TRACE_PATH = REPO_ROOT / "data" / "apa_traces_sample.csv"

PALETTE = {
    "none": "#6B7280",
    "fixed": "#D97706",
    "static_daly": "#2563EB",
    "adaptive": "#059669",
    "useful": "#0F766E",
    "io": "#2563EB",
    "wasted": "#DC2626",
    "restore": "#D97706",
}


def main() -> None:
    st.set_page_config(page_title="APA — Adaptive Checkpoint Dashboard", layout="wide")
    st.title("APA — Adaptive Preemption-Aware Checkpoint Dashboard")
    st.caption(
        "Offline trace-driven checkpoint interval optimizer & cost-saved simulator. "
        "Synthetic defaults are clearly labeled; upload a CSV to replay historical spot traces."
    )

    with st.sidebar:
        st.header("Workload & Hardware")
        gpu_type = st.selectbox("GPU Class", ["RTX_4090", "RTX_3060", "A100_40GB"], index=0)
        region = st.selectbox("Region", ["us-east", "eu-west"], index=0)
        regime = st.selectbox("Eviction Regime (eval trace)", ["diurnal", "bursty", "stationary"], index=0)
        hazard_mode = st.selectbox(
            "Hazard Model", ["weibull_diurnal", "diurnal", "weibull", "constant"], index=0
        )

        st.header("I/O & Economics")
        preset_name = st.selectbox("Storage Preset", list(DEFAULT_STORAGE_PRESETS.keys()), index=3)
        preset = DEFAULT_STORAGE_PRESETS[preset_name]
        ckpt_size_gb = st.slider("Checkpoint Size (GB)", 0.5, 40.0, 8.0, 0.5)
        custom_bw = st.slider("Effective Write BW (MB/s)", 10.0, 2000.0, float(preset.write_mb_s), 5.0)
        spot_rate = st.slider("Spot Rate ($/hr)", 0.05, 4.00, 0.42 if gpu_type == "RTX_4090" else (0.10 if gpu_type == "RTX_3060" else 1.15), 0.01)
        restore_min = st.slider("Restart / Load Time (min)", 0.5, 10.0, 2.0, 0.5)
        atomic_ckpt = st.checkbox("Atomic write-then-rename", value=True)
        fixed_tau = st.slider("Fixed Baseline Interval (min)", 5, 120, 45, 5)
        target_hours = st.slider("Target Useful Compute (hrs)", 4, 48, 24, 2)
        start_hour = st.slider("Job Start Hour (UTC)", 0, 23, 12, 1)
        rate_scale = st.slider("Eviction Intensity Scale", 0.5, 2.5, 1.0, 0.1)
        seed = st.number_input("Simulation Seed", min_value=1, max_value=99999, value=2026)

    delta_min = (ckpt_size_gb * 1024.0 / max(custom_bw, 1.0) + preset.commit_overhead_s) / 60.0
    params = ApaCostParams(
        delta_min=delta_min,
        restore_min=restore_min,
        instance_rate_usd_hr=spot_rate,
        checkpoint_storage_usd=preset.per_checkpoint_usd,
        atomic=atomic_ckpt,
        min_interval_min=max(2.0, delta_min * 1.5),
        max_interval_min=240.0,
    )

    tab_sim, tab_sens, tab_io, tab_traces, tab_offline = st.tabs(
        ["Cost-Saved Simulation", "Sensitivity Heatmap", "Local Disk I/O Bench", "Trace Explorer", "Offline Lifecycle Logs"]
    )

    # Load or generate training traces
    uploaded = st.session_state.get("apa_uploaded_df")
    if uploaded is not None:
        trace_df = uploaded
        trace_label = "Uploaded CSV trace"
    elif regime == "diurnal" and SAMPLE_TRACE_PATH.exists():
        trace_df = load_traces_csv(SAMPLE_TRACE_PATH)
        trace_label = "Bundled synthetic sample (data/apa_traces_sample.csv)"
    else:
        trace_df = generate_synthetic_traces(n_runs=1800, seed=101, regime=regime)
        trace_label = f"Generated synthetic trace ({regime})"

    model = fit_hazard_model(trace_df, mode=hazard_mode, gpu_type=gpu_type, region=region)
    eval_schedule = generate_eval_eviction_schedule(
        seed=int(seed),
        start_hour_utc=float(start_hour),
        horizon_min=max(float(target_hours) * 60.0 * 12.0, 9600.0),
        gpu_type=gpu_type,
        region=region,
        regime=regime,
        rate_scale=float(rate_scale),
    )

    results = compare_all_strategies(
        eviction_schedule_min=eval_schedule,
        model=model,
        params=params,
        target_useful_min=float(target_hours) * 60.0,
        start_hour_utc=float(start_hour),
        fixed_interval_min=float(fixed_tau),
    )

    with tab_sim:
        adap = results["adaptive"]
        static_opt = optimize_static_interval(model, params, method="daly")

        st.info(
            f"Trace source: **{trace_label}** | Model: `{hazard_mode}` | "
            f"Est. write time δ = **{delta_min:.2f} min** | "
            f"Fitted MTBF = **{model.mtbf_min:.1f} min** | Static Daly τ* = **{static_opt.interval_min:.1f} min**"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Adaptive Total Cost", f"${adap.total_cost_usd:.2f}", f"vs Fixed: {adap.cost_saved_vs_fixed_pct:+.1f}%")
        c2.metric("Saved vs Fixed ($)", f"${adap.cost_saved_vs_fixed_usd:.2f}", f"vs No-Ckpt: ${adap.cost_saved_vs_none_usd:.2f}")
        c3.metric("Saved vs Static Daly ($)", f"${adap.cost_saved_vs_daly_usd:.2f}", f"{adap.cost_saved_vs_daly_pct:+.1f}%")
        c4.metric("Wasted Time Cut vs Fixed", f"{adap.wasted_time_cut_vs_fixed_pct:.1f}%", f"{adap.num_evictions} evictions survived")

        left, right = st.columns(2)
        with left:
            names = ["none", "fixed", "static_daly", "adaptive"]
            costs = [results[n].total_cost_usd for n in names]
            fig_cost = go.Figure(
                go.Bar(
                    x=["No Checkpoint", f"Fixed ({fixed_tau}m)", "Static Daly", "APA Adaptive"],
                    y=costs,
                    marker_color=[PALETTE[n] for n in names],
                    text=[f"${v:.2f}" for v in costs],
                    textposition="outside",
                )
            )
            fig_cost.update_layout(title="Total Simulated Job Cost ($)", yaxis_title="USD", height=360)
            st.plotly_chart(fig_cost, width="stretch")

        with right:
            fig_stack = go.Figure()
            labels = ["No Checkpoint", f"Fixed ({fixed_tau}m)", "Static Daly", "APA Adaptive"]
            for field_name, title, color in [
                ("completed_useful_min", "Useful Compute", PALETTE["useful"]),
                ("ckpt_io_min", "Checkpoint I/O", PALETTE["io"]),
                ("wasted_rollback_min", "Wasted Rollback", PALETTE["wasted"]),
                ("restore_min", "Restore Overhead", PALETTE["restore"]),
            ]:
                vals = [getattr(results[n], field_name) / 60.0 for n in names]
                fig_stack.add_trace(go.Bar(name=title, x=labels, y=vals, marker_color=color))
            fig_stack.update_layout(
                barmode="stack",
                title="Billed Time Breakdown (Hours)",
                yaxis_title="Hours",
                height=360,
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_stack, width="stretch")

        # Adaptive timeline overlay
        st.subheader("Adaptive Hazard Rate vs Chosen Checkpoint Interval")
        if adap.timeline:
            t_df = pd.DataFrame([vars(p) for p in adap.timeline])
            fig_tl = make_subplots(specs=[[{"secondary_y": True}]])
            fig_tl.add_trace(
                go.Scatter(
                    x=t_df["wall_min"] / 60.0,
                    y=t_df["hazard_per_hr"],
                    name="Local Hazard (evictions/hr)",
                    line=dict(color="#DC2626", width=2),
                ),
                secondary_y=False,
            )
            ckpt_df = t_df[t_df["event"] != "eviction"]
            fig_tl.add_trace(
                go.Scatter(
                    x=ckpt_df["wall_min"] / 60.0,
                    y=ckpt_df["chosen_interval_min"],
                    name="Adaptive Interval τ* (min)",
                    line=dict(color="#059669", width=2, dash="dash"),
                ),
                secondary_y=True,
            )
            ev_df = t_df[t_df["event"] == "eviction"]
            if not ev_df.empty:
                fig_tl.add_trace(
                    go.Scatter(
                        x=ev_df["wall_min"] / 60.0,
                        y=ev_df["hazard_per_hr"],
                        mode="markers",
                        name="Spot Eviction",
                        marker=dict(color="#111827", symbol="x", size=9),
                    ),
                    secondary_y=False,
                )
            fig_tl.update_xaxes(title_text="Elapsed Wall Time (hrs)")
            fig_tl.update_yaxes(title_text="Hazard (evictions/hr)", secondary_y=False)
            fig_tl.update_yaxes(title_text="Interval τ* (min)", secondary_y=True)
            fig_tl.update_layout(height=360, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_tl, width="stretch")

        summary_table = pd.DataFrame([r.summary_dict() for r in results.values()])
        st.dataframe(summary_table, width="stretch")

        if st.button("Export JSON & CSV Snapshot (apa_reports/)"):
            jp, cp = export_summary_bundle(
                results,
                model,
                {
                    "gpu_type": gpu_type,
                    "region": region,
                    "regime": regime,
                    "ckpt_size_gb": ckpt_size_gb,
                    "write_mb_s": custom_bw,
                    "trace_source": trace_label,
                },
            )
            st.success(f"Exported `{jp}` and `{cp}`.")

    with tab_sens:
        st.subheader("Optimal Adaptive Interval Heatmap (Checkpoint Size vs Eviction Rate)")
        sizes = [1, 2, 4, 8, 16, 32]
        scales = [0.25, 0.5, 1.0, 2.0, 4.0]
        z_tau = np.zeros((len(scales), len(sizes)))
        for i, sc in enumerate(scales):
            for j, sz in enumerate(sizes):
                d_m = (sz * 1024.0 / max(custom_bw, 1.0) + preset.commit_overhead_s) / 60.0
                p = ApaCostParams(
                    delta_min=d_m,
                    restore_min=restore_min,
                    instance_rate_usd_hr=spot_rate,
                    atomic=atomic_ckpt,
                    min_interval_min=max(2.0, d_m * 1.2),
                    max_interval_min=240.0,
                )
                scaled_mult = [m * sc for m in model.hourly_multiplier]
                tmp_model = replace(
                    model,
                    const_lambda_per_min=model.const_lambda_per_min * sc,
                    hourly_hazard_per_min=[h * sc for h in model.hourly_hazard_per_min],
                    hourly_multiplier=scaled_mult,
                )
                z_tau[i, j] = optimize_adaptive_interval(tmp_model, 30.0, 16.0, p).interval_min

        fig_hm = go.Figure(
            go.Heatmap(
                z=z_tau,
                x=[f"{s} GB" for s in sizes],
                y=[f"{sc}x" for sc in scales],
                colorscale="Viridis",
                text=np.round(z_tau, 1),
                texttemplate="%{text}m",
                colorbar=dict(title="τ* (min)"),
            )
        )
        fig_hm.update_layout(
            title="Peak-Hour (16:00 UTC) Adaptive Interval τ* (minutes)",
            xaxis_title="Checkpoint Size",
            yaxis_title="Hazard Multiplier",
            height=420,
        )
        st.plotly_chart(fig_hm, width="stretch")

    with tab_io:
        st.subheader("Local Disk I/O Benchmark (Offline)")
        payload_mb = st.slider("Benchmark Payload (MB)", 8, 128, 32, 8)
        use_fsync = st.checkbox("Include os.fsync()", value=True)
        compress = st.checkbox("Enable zlib compression (level 1)", value=False)
        if st.button("Run Local Benchmark"):
            with st.spinner("Measuring sequential write, fsync, atomic rename, and read..."):
                bench = run_local_io_benchmark(
                    payload_mb=float(payload_mb),
                    use_fsync=use_fsync,
                    compress=compress,
                    repeats=2,
                )
            st.json(bench.to_dict())
            st.metric(
                f"Estimated write time for {ckpt_size_gb:.1f} GB",
                f"{bench.checkpoint_duration_min(ckpt_size_gb):.2f} min",
            )

    with tab_traces:
        st.subheader("Historical Spot-Eviction Trace Explorer")
        up_file = st.file_uploader("Upload Custom Trace CSV", type=["csv"])
        if up_file is not None:
            tmp_path = REPO_ROOT / "data" / "apa_uploaded_traces.csv"
            tmp_path.write_bytes(up_file.getvalue())
            st.session_state["apa_uploaded_df"] = load_traces_csv(tmp_path)
            st.success(f"Loaded {len(st.session_state['apa_uploaded_df'])} rows.")
            st.rerun()

        c_a, c_b = st.columns(2)
        with c_a:
            fig_km = go.Figure(
                go.Scatter(x=model.km_times_min, y=model.km_survival, mode="lines", line=dict(shape="hv", color="#2563EB"))
            )
            fig_km.update_layout(
                title=f"Kaplan-Meier Survival ({model.gpu_type} / {model.region})",
                xaxis_title="Run Duration (min)",
                yaxis_title="Survival Probability S(t)",
                height=340,
            )
            st.plotly_chart(fig_km, width="stretch")
        with c_b:
            fig_hr = go.Figure(
                go.Bar(
                    x=list(range(24)),
                    y=[h * 60.0 for h in model.hourly_hazard_per_min],
                    marker_color="#DC2626",
                )
            )
            fig_hr.update_layout(
                title="Smoothed Hourly Eviction Hazard (UTC)",
                xaxis_title="UTC Hour",
                yaxis_title="Evictions / hr",
                height=340,
            )
            st.plotly_chart(fig_hr, width="stretch")
        st.dataframe(trace_df.head(50), width="stretch")

    with tab_offline:
        st.subheader("Offline Lifecycle Harness Event Log (`apa_runs/apa_events.jsonl`)")
        runner = ApaOfflineRunner(REPO_ROOT / "apa_runs")
        events = runner.read_events(limit=100)
        if not events:
            st.info("No offline lifecycle runs recorded yet. Run `apa test-offline` in your terminal.")
        else:
            st.dataframe(pd.DataFrame(events), width="stretch")


if __name__ == "__main__":
    main()
