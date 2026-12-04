"""
Phase 0: Data Cleaning & Feature Engineering
Shared foundation script — run this once before any member script.
Produces data/cleaned_traffic.csv which Members 1, 2, and 3 all read from.
"""

import pandas as pd
import numpy as np

RAW_PATH = "data/Metro_Interstate_Traffic_Volume.csv"
CLEAN_PATH = "data/cleaned_traffic.csv"


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date_time"] = pd.to_datetime(df["date_time"], dayfirst=True)
    return df


def deduplicate_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    # Multiple weather alerts can share the same timestamp. Keep the first
    # record per timestamp, then sort chronologically for time-series validity.
    before = len(df)
    df = df.drop_duplicates(subset="date_time", keep="first")
    df = df.sort_values("date_time").reset_index(drop=True)
    print(f"[dedup] Removed {before - len(df)} duplicate timestamps "
          f"({before} -> {len(df)} rows)")
    return df


def fix_temperature(df: pd.DataFrame) -> pd.DataFrame:
    # temp == 0.0 Kelvin is a sensor glitch (absolute zero is not a real reading
    # for a weather station). Treat as missing and interpolate linearly.
    glitch_count = (df["temp"] == 0.0).sum()
    df.loc[df["temp"] == 0.0, "temp"] = np.nan
    df["temp"] = df["temp"].interpolate(method="linear", limit_direction="both")
    df["temp_c"] = df["temp"] - 273.15
    print(f"[temp] Fixed {glitch_count} zero-Kelvin sensor glitches via interpolation")
    return df


def fix_rain_spike(df: pd.DataFrame) -> pd.DataFrame:
    # A single rain_1h == 9831.3 mm reading is physically impossible
    # (worst 1-hour rainfall on record is ~305mm). Clip at 100mm.
    spike_count = (df["rain_1h"] > 100.0).sum()
    df["rain_1h"] = df["rain_1h"].clip(upper=100.0)
    print(f"[rain] Clipped {spike_count} rain_1h sensor spikes to 100.0mm")
    return df


def engineer_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hour"] = df["date_time"].dt.hour
    df["day_of_week"] = df["date_time"].dt.day_of_week  # 0=Monday
    df["month"] = df["date_time"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = (df["holiday"] != "None").astype(int)
    return df


def engineer_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    # IMPORTANT: compute lags on the full chronological series BEFORE any
    # train/test split happens downstream. Splitting first would starve the
    # test set's early rows of valid history and create NaN lags.
    df["lag_1"] = df["traffic_volume"].shift(1)
    df["lag_2"] = df["traffic_volume"].shift(2)
    df["lag_24"] = df["traffic_volume"].shift(24)
    before = len(df)
    df = df.dropna(subset=["lag_1", "lag_2", "lag_24"]).reset_index(drop=True)
    print(f"[lags] Dropped {before - len(df)} rows with incomplete lag history "
          f"(first 24 hours of series)")
    return df


def main():
    print("=" * 60)
    print("PHASE 0: Data Cleaning & Feature Engineering")
    print("=" * 60)

    df = load_raw(RAW_PATH)
    print(f"[load] Raw dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    df = deduplicate_and_sort(df)
    df = fix_temperature(df)
    df = fix_rain_spike(df)
    df = engineer_temporal_features(df)
    df = engineer_lag_features(df)

    df.to_csv(CLEAN_PATH, index=False)
    print(f"\n[done] Saved cleaned dataset -> {CLEAN_PATH}")
    print(f"[done] Final shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"[done] Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
