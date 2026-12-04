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

## 🔲 To do: Member 2 — Time Series Forecasting

**File:** `02_member2_timeseries.py`
**Input:** `data/cleaned_traffic.csv` only — no dependency on Member 1's code
**Depends on nothing. Can start immediately.**

Build:
1. Seasonal decomposition (additive, `period=24`) → `m3_decomposition.png`
2. ADF stationarity test (print statistic + p-value, state whether series is
   stationary)
3. ACF plot (48 lags) → `m3_acf_plot.png`
4. Strict chronological 80/20 train/test split (no shuffling — the `lag_24`
   column already exists from Phase 0, so don't re-split before computing lags)
5. Three models evaluated on the same test window, scored by RMSE + MAE:
   - Naive persistence baseline (predict `t` = value at `t-1`)
   - Moving Average (MA-3)
   - **SARIMA**, not plain ARMA — seasonal order should reflect the 24-hour cycle
     (e.g. `order=(2,0,2)`, `seasonal_order=(1,0,1,24)`). Plain ARMA will lose to
     the naive baseline on this seasonal data; this was corrected from the
     original spec.
6. Plot: 7-day actual vs. SARIMA forecast → `m3_sarima_forecast.png`
7. Save metrics: `outputs/models/m3_metrics.json` with RMSE/MAE for all three
   models — **Member 3 reads this file** for the final benchmark table, so the
   keys need to be predictable, e.g.:
   ```json
   {"naive": {"rmse": ..., "mae": ...},
    "ma3": {"rmse": ..., "mae": ...},
    "sarima": {"rmse": ..., "mae": ...}}
   ```

**Heads up on a known gotcha:** SARIMA on 40k+ hourly points can be slow to fit.
Consider fitting on a recent subset (e.g. last 1–2 years) rather than the full
history if runtime becomes a problem — document that choice if you make it.

---

## 🔲 To do: Member 3 — ANN + Benchmark + Streamlit Demo

**Files:** `03_member3_mlp_benchmark.py`, `app.py`
**Input:** `data/cleaned_traffic.csv` only for the MLP itself.
**Soft dependency:** needs Member 2's `outputs/models/m3_metrics.json` — but only
for the final comparison table step at the very end. Can build and train the MLP
immediately in parallel; just stub the final table with placeholder numbers
until that file exists, then swap in the real one.

Build:
1. Keras Sequential MLP: `Dense(128, relu) → Dropout(0.15) → Dense(64, relu) →
   Dense(32, relu) → Dense(1)`, with `EarlyStopping`
2. Features: `temp_c, rain_1h, snow_1h, clouds_all, hour, day_of_week, month,
   is_weekend, is_holiday, lag_1, lag_2, lag_24` (same chronological 80/20 split
   as Member 2 — not random shuffle)
3. Training/validation loss curve → `m5_keras_loss_curve.png`
4. Save model (`keras_traffic_mlp.keras`) + scaler (`mlp_scaler.pkl`) to
   `outputs/models/`
5. Report test RMSE, MAE, R²
6. **Final benchmark table** (`final_benchmark_table.csv`): read
   `outputs/models/m3_metrics.json`, combine with MLP's own metrics into one
   table — Naive / MA-3 / SARIMA / MLP, each with RMSE and MAE
7. `app.py` (Streamlit): inputs for hour, day, weather params, recent lags →
   outputs predicted next-hour volume + which KMeans regime it falls into
   (optional — can read `outputs/models/traffic_regimes.csv` if useful, but not
   required)

---

## How to push this (for whoever's on Member 1 duty right now — you)

```bash
git add 00_phase0_cleaning.py 01_member1_dimred_clustering.py
git add outputs/plots/*.png
git status   # confirm nothing unexpected is staged
git commit -m "Phase 0 cleaning + Member 1: PCA, KMeans (k=3), DBSCAN anomaly detection"
git push
```

Note: `data/*.csv` and `outputs/models/*` are in `.gitignore`, so the raw dataset,
`cleaned_traffic.csv`, and `traffic_regimes.csv` will NOT be pushed — that's
intentional, they're regenerable by running the scripts. Each teammate needs
their own copy of the raw CSV in `data/` and should run
`python 00_phase0_cleaning.py` once locally before running their own script.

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
