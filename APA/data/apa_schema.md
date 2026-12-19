# APA Trace CSV Schema

Place any historical spot-instance lifetime CSV matching these columns into `data/` or upload it directly inside the **Trace Explorer** tab of `apa dashboard`.

| Column | Type | Required | Description |
| --- | --- | --- | --- |
| `run_id` | string | Yes | Unique identifier for each instance lifetime record |
| `gpu_type` | string | Yes | Hardware label (e.g., `RTX_3060`, `RTX_4090`, `A100_40GB`) |
| `region` | string | Yes | Region or availability zone (e.g., `us-east`, `eu-west`) |
| `start_hour_utc` | float | Yes | UTC hour when the instance started (`0.0`–`23.99`) |
| `duration_min` | float | Yes | Observed runtime in minutes (`> 0`) |
| `evicted` | int | Yes | `1` if spot-evicted/preempted, `0` if completed cleanly (right-censored) |
| `spot_price_usd_hr` | float | Yes | Hourly spot price during the run (USD/hr) |
| `regime` | string | No | Optional label (`diurnal`, `bursty`, `stationary`, or provider name) |

## Right-censoring note
Include completed runs (`evicted = 0`) alongside evicted runs (`evicted = 1`). Dropping normal completions causes severe downward bias in MTBF estimates; APA's Kaplan-Meier curve, Weibull MLE, and hourly Empirical-Bayes exposure calculations all handle right censoring properly.
