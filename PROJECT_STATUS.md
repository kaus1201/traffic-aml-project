# Traffic AML Project — Status (24AML154)

## ✅ Done: Phase 0 (shared) + Member 1

### Phase 0 — Data Cleaning (`00_phase0_cleaning.py`)
Produces `data/cleaned_traffic.csv` — the one file every member reads from.
- Raw: 48,204 rows → Cleaned: 40,551 rows
- Fixed: date parsing (DD-MM-YYYY), 7,629 duplicate timestamps removed (concurrent
  weather records), 10 zero-Kelvin sensor glitches interpolated, 1 rain_1h spike
  (9831mm) clipped to 100mm
- Engineered: `temp_c`, `hour`, `day_of_week`, `month`, `is_weekend`, `is_holiday`,
  `lag_1`, `lag_2`, `lag_24`

### Member 1 — PCA + Clustering (`01_member1_dimred_clustering.py`)
- **PCA:** 53 input features (numeric + one-hot weather) → 37 components for 95%
  variance
- **KMeans (k=3):** Chosen for interpretability over the silhouette-optimal k=6
  (scores were all close, 0.30–0.34 — no k gave a dramatically cleaner split).
  Finding: traffic volume is driven by **time of day**, not cloud cover — the two
  daytime clusters (clear-sky vs overcast) have nearly identical mean volume
  (~4220) despite opposite cloud cover (11% vs 82%)
- **DBSCAN (eps=0.220, min_samples=5):** 16 clusters, 616 anomalies (1.52%).
  Anomalies are specifically rain-linked (mean rain_1h ≈ 3.8mm vs near-zero
  baseline) — complements the KMeans finding: cloud cover alone doesn't move
  traffic, but rain specifically does, in a small tail of hours
- Outputs: `m1_pca_variance.png`, `m2_kmeans_selection.png`,
  `m2_dbscan_kdistance.png`, `m2_dbscan_anomalies.png`,
  `outputs/models/traffic_regimes.csv` (optional — cluster/anomaly labels per row)

---

## ✅ Done: Member 2 — Time Series Forecasting (`02_member2_timeseries.py`)

**Input:** `data/cleaned_traffic.csv` only — no dependency on Member 1's code.

- **Model:** `SARIMAX` with `order=(2, 0, 2)` and `seasonal_order=(1, 1, 1, 24)` (`period=24`), **not** plain ARMA.
- **Fit window tradeoff:** Fit on the most recent `8,760` hours (1 year) of training data rather than all `32,440` training rows — a deliberate runtime tradeoff (`33.8s`, `converged=True`) that also avoids the multi-month missing-data gap in 2014–2015.
- **Chronological 80/20 split (no shuffling):**
  - Train: `32,440` rows (`2012-10-03` to `2017-10-26`)
  - Test: `8,111` rows (`2017-10-26` to `2018-09-30`)
- **Seasonal decomposition (additive, `period=24`):** Daily peak-to-trough seasonal swing `~5,331.9 vehicles/hr` (`m3_decomposition.png`).
- **ADF stationarity test:** Test statistic `-26.8473`, `p-value ≈ 0.0` (`0.000000e+00`) — concludes series is **stationary** (rejects unit root at α = 0.05).
- **ACF (`48` lags):** `lag 1 = 0.896`, `lag 24 = 0.708`, `lag 48 = 0.544` (`m3_acf_plot.png`).
- **Final metrics on test set (`n = 8,111`), saved to `outputs/models/m3_metrics.json`:**
  - **Naive:** RMSE `811.69`, MAE `585.39`
  - **MA-3:** RMSE `1341.32`, MAE `1006.01`
  - **SARIMA:** RMSE `429.29`, MAE `295.76`
  - SARIMA beats both baselines clearly — confirms the SARIMA-over-ARMA fix made earlier in the project was correct.
- **Outputs:** `outputs/plots/m3_decomposition.png`, `outputs/plots/m3_acf_plot.png`, `outputs/plots/m3_sarima_forecast.png`, `outputs/models/m3_metrics.json` (now tracked in git via a `.gitignore` exception, **not** ignored like the rest of `outputs/models/`).

---

## ✅ Done: Member 3 — ANN + Benchmark + Streamlit Demo (`03_member3_mlp_benchmark.py`, `app.py`)

**Inputs:** `data/cleaned_traffic.csv` and `outputs/models/m3_metrics.json`.

- **Split & scaling (no leakage):** Exact same chronological 80/20 split as Member 2 (`32,440` train / `8,111` test), `StandardScaler` fit on training rows only (`mlp_scaler.pkl`), and chronological last `15%` of training data (`4,866` rows) used for validation.
- **Model:** Keras Sequential MLP (`Dense(128, relu) → Dropout(0.15) → Dense(64, relu) → Dense(32, relu) → Dense(1)`), Adam + MSE, trained up to `100` epochs with `EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)` (best epoch `98`, best `val_loss = 79,076.27`).
- **Features (`12`):** `temp_c, rain_1h, snow_1h, clouds_all, hour, day_of_week, month, is_weekend, is_holiday, lag_1, lag_2, lag_24` → target `traffic_volume`.
- **Test set evaluation (`n = 8,111`):**
  - **RMSE:** `302.03` (`302.0264`)
  - **MAE:** `191.90` (`191.9009`)
  - **R²:** `0.9765`
- **Final benchmark table (`outputs/models/final_benchmark_table.csv`):**
  - **Naive:** RMSE `811.69`, MAE `585.39`
  - **MA-3:** RMSE `1341.32`, MAE `1006.01`
  - **SARIMA:** RMSE `429.29`, MAE `295.76`
  - **MLP:** RMSE `302.03`, MAE `191.90`
  - **Conclusion:** MLP achieved the best test accuracy (RMSE `302.03`), improving RMSE by `29.6%` over SARIMA (`429.29`).
- **Streamlit demo (`app.py`):** Loads `keras_traffic_mlp.keras` and `mlp_scaler.pkl`, collects temporal, weather, and recent traffic lag inputs, predicts next-hour traffic volume, and displays the closest KMeans regime from Member 1 when `traffic_regimes.csv` is present.
- **Outputs:** `outputs/plots/m5_keras_loss_curve.png`, `outputs/models/keras_traffic_mlp.keras`, `outputs/models/mlp_scaler.pkl`, `outputs/models/final_benchmark_table.csv`.

---

## How to push this (for whoever's on Member 1 duty right now — you)

```bash
git add 00_phase0_cleaning.py 01_member1_dimred_clustering.py
git add outputs/plots/*.png
git status   # confirm nothing unexpected is staged
git commit -m "Phase 0 cleaning + Member 1: PCA, KMeans (k=3), DBSCAN anomaly detection"
git push
```

Note: `data/*.csv` and `outputs/models/*` are in `.gitignore`, with **one explicit exception**: `!outputs/models/m3_metrics.json` so Member 2's benchmark metrics are tracked in git for Member 3 without needing to re-run SARIMA. The raw dataset, `cleaned_traffic.csv`, `traffic_regimes.csv`, and trained model binaries remain ignored and regenerable by running the scripts. Each teammate needs their own copy of the raw CSV in `data/` and should run `python 00_phase0_cleaning.py` once locally before running their own script.

## For your two teammates, once they pull

```bash
git pull
python3 -m venv venv
source venv/bin/activate      # or venv\Scripts\activate on Windows
pip install -r requirements.txt
# drop Metro_Interstate_Traffic_Volume.csv into data/ themselves
python 00_phase0_cleaning.py  # regenerates cleaned_traffic.csv locally
# then work on their own file: 02_member2_timeseries.py or
# 03_member3_mlp_benchmark.py + app.py
```

Each of you pushes only your own file(s) plus any plots you generate — since the
scripts don't import each other, merge conflicts should be rare. Pull before you
push
