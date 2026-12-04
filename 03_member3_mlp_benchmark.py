"""
Member 3: Artificial Neural Network (MLP) + Final Benchmark Table
Module 5 of the syllabus.

Input:  data/cleaned_traffic.csv       (produced by 00_phase0_cleaning.py)
        outputs/models/m3_metrics.json (produced by 02_member2_timeseries.py)
Output: outputs/plots/m5_keras_loss_curve.png
        outputs/models/keras_traffic_mlp.keras
        outputs/models/mlp_scaler.pkl
        outputs/models/final_benchmark_table.csv
"""

import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input

CLEAN_PATH = "data/cleaned_traffic.csv"
M3_METRICS_PATH = "outputs/models/m3_metrics.json"
PLOTS_DIR = "outputs/plots"
MODELS_DIR = "outputs/models"

TRAIN_FRACTION = 0.8
VAL_FRACTION_OF_TRAIN = 0.15
EXPECTED_TRAIN_ROWS = 32440
EXPECTED_TEST_ROWS = 8111

FEATURES = [
    "temp_c",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_holiday",
    "lag_1",
    "lag_2",
    "lag_24",
]
TARGET = "traffic_volume"

RANDOM_SEED = 42
EPOCHS = 100
BATCH_SIZE = 64
PATIENCE = 10

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 300


def ensure_output_dirs() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def load_and_split(path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Phase 0 data and apply the exact chronological 80/20 split."""
    df = pd.read_csv(path, parse_dates=["date_time"])
    df = df.sort_values("date_time").reset_index(drop=True)

    split_idx = int(len(df) * TRAIN_FRACTION)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)

    print(f"[load] {len(df)} rows from {path}")
    print(f"[Split] Train: {len(train_df)} rows "
          f"({train_df['date_time'].iloc[0]} -> {train_df['date_time'].iloc[-1]})")
    print(f"[Split] Test : {len(test_df)} rows "
          f"({test_df['date_time'].iloc[0]} -> {test_df['date_time'].iloc[-1]})")

    if len(train_df) != EXPECTED_TRAIN_ROWS or len(test_df) != EXPECTED_TEST_ROWS:
        raise ValueError(
            f"Split mismatch! Expected {EXPECTED_TRAIN_ROWS}/{EXPECTED_TEST_ROWS}, "
            f"got {len(train_df)}/{len(test_df)}."
        )
    print(f"[Split] Confirmed exact match with Member 2 "
          f"({EXPECTED_TRAIN_ROWS} train / {EXPECTED_TEST_ROWS} test)")
    return train_df, test_df


def build_mlp(n_features: int) -> tf.keras.Model:
    """Build the specified Keras Sequential MLP regressor."""
    model = Sequential([
        Input(shape=(n_features,)),
        Dense(128, activation="relu"),
        Dropout(0.15),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def plot_loss_curve(history: tf.keras.callbacks.History, out_path: str) -> None:
    """Plot training and validation MSE loss across epochs."""
    epochs_ran = range(1, len(history.history["loss"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs_ran, history.history["loss"], label="Training Loss (MSE)",
            color="#1f77b4", linewidth=1.8)
    ax.plot(epochs_ran, history.history["val_loss"], label="Validation Loss (MSE)",
            color="#d62728", linewidth=1.8, linestyle="--")
    ax.set_title("Keras MLP Training vs. Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"[Plot] Saved loss curve -> {out_path}")


def build_benchmark_table(
    m3_metrics_path: str, mlp_rmse: float, mlp_mae: float
) -> pd.DataFrame:
    """Combine Member 2's JSON metrics with the MLP evaluation metrics."""
    with open(m3_metrics_path, "r", encoding="utf-8") as f:
        m3 = json.load(f)

    rows = [
        {"model": "Naive", "rmse": round(float(m3["naive"]["rmse"]), 4),
         "mae": round(float(m3["naive"]["mae"]), 4)},
        {"model": "MA-3", "rmse": round(float(m3["ma3"]["rmse"]), 4),
         "mae": round(float(m3["ma3"]["mae"]), 4)},
        {"model": "SARIMA", "rmse": round(float(m3["sarima"]["rmse"]), 4),
         "mae": round(float(m3["sarima"]["mae"]), 4)},
        {"model": "MLP", "rmse": round(float(mlp_rmse), 4),
         "mae": round(float(mlp_mae), 4)},
    ]
    return pd.DataFrame(rows, columns=["model", "rmse", "mae"])


def main() -> None:
    print("=" * 60)
    print("MEMBER 3: Keras MLP & Final Model Benchmark")
    print("=" * 60)

    tf.keras.utils.set_random_seed(RANDOM_SEED)
    ensure_output_dirs()

    # 1. Load & chronological split
    train_df, test_df = load_and_split(CLEAN_PATH)

    X_train_raw = train_df[FEATURES].astype(float).values
    y_train = train_df[TARGET].astype(float).values
    X_test_raw = test_df[FEATURES].astype(float).values
    y_test = test_df[TARGET].astype(float).values

    # 2. Scale using train-only StandardScaler (no test leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    scaler_path = f"{MODELS_DIR}/mlp_scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"[Scaler] Fitted on training data only -> {scaler_path}")

    # Chronological train/validation split carved strictly from training data
    val_split_idx = int(len(X_train_scaled) * (1.0 - VAL_FRACTION_OF_TRAIN))
    X_fit, X_val = X_train_scaled[:val_split_idx], X_train_scaled[val_split_idx:]
    y_fit, y_val = y_train[:val_split_idx], y_train[val_split_idx:]
    print(f"[Val Split] Fit: {len(X_fit)} rows, Val: {len(X_val)} rows "
          f"(chronological last {int(VAL_FRACTION_OF_TRAIN * 100)}% of train)")

    # 3 & 4. Build and train Keras Sequential MLP
    model = build_mlp(len(FEATURES))
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True,
    )

    print(f"\n[MLP] Training (max epochs={EPOCHS}, batch_size={BATCH_SIZE}, "
          f"patience={PATIENCE})...")
    history = model.fit(
        X_fit,
        y_fit,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=2,
    )

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    best_val_loss = float(min(history.history["val_loss"]))
    print(f"[MLP] Stopped after {len(history.history['loss'])} epochs "
          f"(best epoch={best_epoch}, best val_loss={best_val_loss:.2f})")

    # 5 & 6. Save loss plot and trained model
    plot_loss_curve(history, f"{PLOTS_DIR}/m5_keras_loss_curve.png")

    model_path = f"{MODELS_DIR}/keras_traffic_mlp.keras"
    model.save(model_path)
    print(f"[Model] Saved Keras MLP -> {model_path}")

    # 7 & 8. Evaluate on held-out test set
    y_pred = model.predict(X_test_scaled, verbose=0).ravel()
    mlp_rmse = float(root_mean_squared_error(y_test, y_pred))
    mlp_mae = float(mean_absolute_error(y_test, y_pred))
    mlp_r2 = float(r2_score(y_test, y_pred))

    print("\n--- Test Set Evaluation (n = 8,111) ---")
    print(f"[MLP] RMSE = {mlp_rmse:.4f}")
    print(f"[MLP] MAE  = {mlp_mae:.4f}")
    print(f"[MLP] R^2  = {mlp_r2:.4f}")

    # 9. Build and save final benchmark table
    benchmark_df = build_benchmark_table(M3_METRICS_PATH, mlp_rmse, mlp_mae)
    benchmark_path = f"{MODELS_DIR}/final_benchmark_table.csv"
    benchmark_df.to_csv(benchmark_path, index=False)

    print(f"\n--- Final Benchmark Table ({benchmark_path}) ---")
    print(benchmark_df.to_string(index=False))

    # 10. One-line conclusion
    sarima_rmse = float(
        benchmark_df.loc[benchmark_df["model"] == "SARIMA", "rmse"].iloc[0]
    )
    if mlp_rmse < sarima_rmse:
        pct = (sarima_rmse - mlp_rmse) / sarima_rmse * 100.0
        print(f"\n[Conclusion] MLP achieved the best test accuracy (RMSE {mlp_rmse:.2f}), "
              f"improving RMSE by {pct:.1f}% over SARIMA ({sarima_rmse:.2f}).")
    elif sarima_rmse < mlp_rmse:
        pct = (mlp_rmse - sarima_rmse) / mlp_rmse * 100.0
        print(f"\n[Conclusion] SARIMA achieved the best test accuracy (RMSE {sarima_rmse:.2f}), "
              f"improving RMSE by {pct:.1f}% over MLP ({mlp_rmse:.2f}).")
    else:
        print(f"\n[Conclusion] SARIMA and MLP tied on test RMSE ({mlp_rmse:.2f}).")


if __name__ == "__main__":
    main()
