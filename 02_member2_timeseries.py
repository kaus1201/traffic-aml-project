"""
Member 2: Time Series Analysis & Forecasting
Module 3 of the syllabus.

Input:  data/cleaned_traffic.csv   (produced by 00_phase0_cleaning.py)
Output: outputs/plots/m3_decomposition.png
        outputs/plots/m3_acf_plot.png
        outputs/plots/m3_sarima_forecast.png
        outputs/models/m3_metrics.json  (handoff for Member 3's benchmark table)

This script has NO dependency on Member 1 or Member 3's code.
"""

import json
import os
import time

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, adfuller

CLEAN_PATH = "data/cleaned_traffic.csv"
PLOTS_DIR = "outputs/plots"
MODELS_DIR = "outputs/models"

SEASONAL_PERIOD = 24
ACF_LAGS = 48
TRAIN_FRACTION = 0.8
# Fit SARIMA on the most recent 1 year of training data (8,760 hourly rows)
# rather than all 32,440 training rows: keeps optimization fast (~35s vs.
# several minutes) and avoids the multi-month missing-data gap in 2014-2015.
SARIMA_FIT_WINDOW = 8760
SARIMA_ORDER = (2, 0, 2)
SARIMA_SEASONAL_ORDER = (1, 1, 1, SEASONAL_PERIOD)
FORECAST_PLOT_HOURS = 7 * 24  # 7 days (168 hours)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 300


def ensure_output_dirs() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Seasonal Decomposition
# ---------------------------------------------------------------------------

def run_decomposition(df: pd.DataFrame) -> None:
    # Reindex onto a regular 1h grid (post-2015 continuous segment, 2016-2018)
    # so missing hours do not cause phase drift in period=24 decomposition.
    hourly = (
        df.set_index("date_time")["traffic_volume"]
        .loc["2016-01-01":]
        .asfreq("1h")
        .interpolate(method="time")
    )
    decomp = seasonal_decompose(
        hourly, model="additive", period=SEASONAL_PERIOD
    )

    # Display the last 14 days (336 hours) so the 24-hour diurnal cycle is
    # visually legible rather than compressed across 24k+ hours.
    window = 14 * 24
    dates = hourly.index[-window:]

    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    components = [
        ("Observed", decomp.observed.iloc[-window:], "#1f77b4"),
        ("Trend (24h Centered MA)", decomp.trend.iloc[-window:], "#ff7f0e"),
        ("Seasonal (period=24)", decomp.seasonal.iloc[-window:], "#2ca02c"),
        ("Residual", decomp.resid.iloc[-window:], "#d62728"),
    ]

    for ax, (label, values, color) in zip(axes, components):
        ax.plot(dates, values, color=color, linewidth=1.2)
        ax.set_ylabel(label, fontsize=9)
        if label.startswith("Residual"):
            ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)

    axes[0].set_title(
        "Additive Seasonal Decomposition of Hourly Traffic Volume "
        "(period = 24h, last 14 days shown)"
    )
    axes[-1].set_xlabel("Date")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.tight_layout()

    out_path = f"{PLOTS_DIR}/m3_decomposition.png"
    plt.savefig(out_path)
    plt.close()

    seasonal_amp = float(decomp.seasonal.max() - decomp.seasonal.min())
    print(f"[Decomposition] Additive (period={SEASONAL_PERIOD}), "
          f"daily peak-to-trough seasonal swing = {seasonal_amp:.1f} vehicles/hr")
    print(f"[Decomposition] Saved -> {out_path}")


# ---------------------------------------------------------------------------
# 2. ADF Stationarity Test
# ---------------------------------------------------------------------------

def run_adf_test(series: pd.Series) -> None:
    stat, p_value, used_lag, n_obs, crit_vals, _ = adfuller(
        series, result_object=False
    )
    is_stationary = p_value < 0.05

    print(f"[ADF] Test Statistic : {stat:.4f}")
    print(f"[ADF] p-value        : {p_value:.6e}")
    print(f"[ADF] Lags Used      : {used_lag} (n={n_obs})")
    print("[ADF] Critical Values: " + ", ".join(
        f"{k}={v:.4f}" for k, v in crit_vals.items()
    ))
    verdict = "STATIONARY (reject H0 of unit root at alpha=0.05)" if is_stationary \
        else "NON-STATIONARY (fail to reject H0 at alpha=0.05)"
    print(f"[ADF] Conclusion     : Series is {verdict}")


# ---------------------------------------------------------------------------
# 3. Autocorrelation Function (ACF)
# ---------------------------------------------------------------------------

def run_acf_plot(series: pd.Series) -> None:
    acf_vals = acf(series, nlags=ACF_LAGS, fft=True)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    plot_acf(series, lags=ACF_LAGS, ax=ax, alpha=0.05)
    ax.set_title(f"Autocorrelation Function (ACF) — First {ACF_LAGS} Hourly Lags")
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Autocorrelation")
    ax.set_xticks(range(0, ACF_LAGS + 1, 6))
    plt.tight_layout()

    out_path = f"{PLOTS_DIR}/m3_acf_plot.png"
    plt.savefig(out_path)
    plt.close()

    print(f"[ACF] Key autocorrelations: lag 1 = {acf_vals[1]:.4f}, "
          f"lag 24 = {acf_vals[24]:.4f}, lag 48 = {acf_vals[48]:.4f}")
    print(f"[ACF] Saved -> {out_path}")


# ---------------------------------------------------------------------------
# 4 & 5. Chronological Split + Forecasting Models (Naive, MA-3, SARIMA)
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


def evaluate_models(df: pd.DataFrame) -> tuple[dict, pd.Series, np.ndarray]:
    # Strict chronological 80/20 split (no shuffling). Phase 0 already computed
    # lag_1, lag_2, and lag_24 on the full sorted series prior to splitting.
    split_idx = int(len(df) * TRAIN_FRACTION)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    y_all = df["traffic_volume"].astype(float)
    y_train = train_df["traffic_volume"].astype(float)
    y_test = test_df["traffic_volume"].astype(float).values

    print(f"[Split] Train: {len(train_df)} rows "
          f"({train_df['date_time'].iloc[0]} -> {train_df['date_time'].iloc[-1]})")
    print(f"[Split] Test : {len(test_df)} rows "
          f"({test_df['date_time'].iloc[0]} -> {test_df['date_time'].iloc[-1]})")

    # Model 1: Naive persistence baseline (predict t = value at t-1)
    naive_pred = test_df["lag_1"].astype(float).values
    naive_metrics = compute_metrics(y_test, naive_pred)
    print(f"[Naive]  RMSE = {naive_metrics['rmse']:.2f}, "
          f"MAE = {naive_metrics['mae']:.2f}")

    # Model 2: Moving Average (MA-3) — strictly causal mean of t-1, t-2, t-3
    ma3_full = y_all.shift(1).rolling(window=3).mean()
    ma3_pred = ma3_full.iloc[split_idx:].values
    ma3_metrics = compute_metrics(y_test, ma3_pred)
    print(f"[MA-3]   RMSE = {ma3_metrics['rmse']:.2f}, "
          f"MAE = {ma3_metrics['mae']:.2f}")

    # Model 3: SARIMA with 24h seasonal cycle (seasonal differencing D=1 captures
    # the strong daily periodicity revealed by the ACF peaks at lags 24 and 48).
    fit_series = y_train.iloc[-SARIMA_FIT_WINDOW:].values
    print(f"[SARIMA] Fitting SARIMA{SARIMA_ORDER}x{SARIMA_SEASONAL_ORDER} "
          f"on last {len(fit_series)} training observations...")
    t0 = time.time()
    sarima_model = SARIMAX(
        fit_series,
        order=SARIMA_ORDER,
        seasonal_order=SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    sarima_fit = sarima_model.fit(disp=False, maxiter=100)
    fit_secs = time.time() - t0
    converged = bool(sarima_fit.mle_retvals.get("converged", False))
    print(f"[SARIMA] Fit completed in {fit_secs:.1f}s (converged={converged})")

    # Roll forward through the test window without refitting parameters so
    # SARIMA produces out-of-sample 1-step-ahead forecasts matching Naive/MA-3/MLP.
    sarima_extended = sarima_fit.append(y_test, refit=False)
    sarima_pred = sarima_extended.fittedvalues[len(fit_series):]
    sarima_metrics = compute_metrics(y_test, sarima_pred)
    print(f"[SARIMA] RMSE = {sarima_metrics['rmse']:.2f}, "
          f"MAE = {sarima_metrics['mae']:.2f}")

    metrics = {
        "naive": naive_metrics,
        "ma3": ma3_metrics,
        "sarima": sarima_metrics,
    }
    return metrics, test_df["date_time"], sarima_pred


# ---------------------------------------------------------------------------
# 6. 7-Day Actual vs. SARIMA Forecast Plot
# ---------------------------------------------------------------------------

def plot_sarima_forecast(
    test_dates: pd.Series,
    y_test: np.ndarray,
    sarima_pred: np.ndarray,
    sarima_metrics: dict,
) -> None:
    n_hrs = min(FORECAST_PLOT_HOURS, len(y_test))
    dates_7d = test_dates.iloc[:n_hrs]
    actual_7d = y_test[:n_hrs]
    pred_7d = sarima_pred[:n_hrs]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates_7d, actual_7d, label="Actual Traffic Volume",
            color="#1f77b4", linewidth=1.6)
    ax.plot(dates_7d, pred_7d,
            label=f"SARIMA{SARIMA_ORDER}x{SARIMA_SEASONAL_ORDER} Forecast",
            color="#d62728", linestyle="--", linewidth=1.5)

    ax.set_title(
        f"7-Day Out-of-Sample Actual vs. SARIMA Forecast "
        f"(Full Test RMSE={sarima_metrics['rmse']:.2f}, "
        f"MAE={sarima_metrics['mae']:.2f})"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Traffic Volume (vehicles/hr)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    ax.legend(loc="upper right")
    plt.tight_layout()

    out_path = f"{PLOTS_DIR}/m3_sarima_forecast.png"
    plt.savefig(out_path)
    plt.close()
    print(f"[Plot] Saved 7-day forecast -> {out_path}")


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("MEMBER 2: Time Series Analysis & Forecasting")
    print("=" * 60)

    ensure_output_dirs()

    df = pd.read_csv(CLEAN_PATH, parse_dates=["date_time"])
    df = df.sort_values("date_time").reset_index(drop=True)
    print(f"[load] {df.shape[0]} rows from {CLEAN_PATH}\n")

    print("--- Step 1: Seasonal Decomposition ---")
    run_decomposition(df)

    print("\n--- Step 2: ADF Stationarity Test ---")
    run_adf_test(df["traffic_volume"])

    print("\n--- Step 3: Autocorrelation Function (ACF) ---")
    run_acf_plot(df["traffic_volume"])

    print("\n--- Steps 4 & 5: Chronological Split & Model Evaluation ---")
    metrics, test_dates, sarima_pred = evaluate_models(df)

    split_idx = int(len(df) * TRAIN_FRACTION)
    y_test = df["traffic_volume"].iloc[split_idx:].astype(float).values

    print("\n--- Step 6: 7-Day Forecast Plot ---")
    plot_sarima_forecast(test_dates, y_test, sarima_pred, metrics["sarima"])

    metrics_path = f"{MODELS_DIR}/m3_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[done] Saved metrics -> {metrics_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
