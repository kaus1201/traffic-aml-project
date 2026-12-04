"""
Member 3: Streamlit Traffic Volume Prediction Demo

Loads the trained Keras MLP model and StandardScaler produced by
03_member3_mlp_benchmark.py to predict next-hour traffic volume from
temporal, weather, and recent traffic lag inputs.
"""

import os

import joblib
import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model

MODEL_PATH = "outputs/models/keras_traffic_mlp.keras"
SCALER_PATH = "outputs/models/mlp_scaler.pkl"
REGIMES_PATH = "outputs/models/traffic_regimes.csv"

DAY_NAMES = [
    "Monday (0)",
    "Tuesday (1)",
    "Wednesday (2)",
    "Thursday (3)",
    "Friday (4)",
    "Saturday (5)",
    "Sunday (6)",
]


@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def infer_kmeans_regime(hour: int, clouds_all: float) -> str:
    """Classify into Member 1's KMeans regime based on hour and cloud cover."""
    # Night regime centers around ~03:00 (roughly 22:00 - 06:00); daytime
    # splits into Clear Skies (~11% clouds) vs. Overcast (~82% clouds).
    if hour < 6 or hour >= 22:
        return "Off-Peak Night"
    if clouds_all < 46.5:
        return "Daytime — Clear Skies"
    return "Daytime — Overcast"


def main() -> None:
    st.set_page_config(page_title="I-94 Traffic Volume Predictor", layout="centered")
    st.title("Metro Interstate I-94 Traffic Volume Predictor")
    st.caption("24AML154 Course Project — Keras MLP Next-Hour Forecast")

    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        st.error(
            "Model artifacts not found. Run `python 03_member3_mlp_benchmark.py` "
            "first to generate `keras_traffic_mlp.keras` and `mlp_scaler.pkl`."
        )
        return

    model, scaler = load_artifacts()

    with st.form("traffic_prediction_form"):
        st.subheader("Time & Calendar")
        col1, col2, col3 = st.columns(3)
        with col1:
            hour = st.slider("Hour of day (0–23)", min_value=0, max_value=23, value=8)
            month = st.slider("Month (1–12)", min_value=1, max_value=12, value=10)
        with col2:
            day_label = st.selectbox("Day of week", options=DAY_NAMES, index=2)
            day_of_week = DAY_NAMES.index(day_label)
            is_weekend = int(st.checkbox("Is weekend?", value=(day_of_week >= 5)))
        with col3:
            is_holiday = int(st.checkbox("Is public holiday?", value=False))

        st.subheader("Weather Conditions")
        wcol1, wcol2 = st.columns(2)
        with wcol1:
            temp_c = st.number_input(
                "Temperature (°C)", min_value=-35.0, max_value=45.0, value=10.0, step=0.5
            )
            clouds_all = st.slider(
                "Cloud cover (%)", min_value=0, max_value=100, value=40
            )
        with wcol2:
            rain_1h = st.number_input(
                "Rain in last hour (mm)", min_value=0.0, max_value=100.0, value=0.0, step=0.5
            )
            snow_1h = st.number_input(
                "Snow in last hour (mm)", min_value=0.0, max_value=50.0, value=0.0, step=0.1
            )

        st.subheader("Recent Traffic History")
        lcol1, lcol2, lcol3 = st.columns(3)
        with lcol1:
            lag_1 = st.number_input(
                "Traffic volume 1 hour ago", min_value=0, max_value=8000, value=3800, step=50
            )
        with lcol2:
            lag_2 = st.number_input(
                "Traffic volume 2 hours ago", min_value=0, max_value=8000, value=2900, step=50
            )
        with lcol3:
            lag_24 = st.number_input(
                "Traffic volume 24 hours ago", min_value=0, max_value=8000, value=4100, step=50
            )

        submitted = st.form_submit_button("Predict Next-Hour Traffic Volume")

    if submitted:
        # Exact feature order expected by 03_member3_mlp_benchmark.py:
        # temp_c, rain_1h, snow_1h, clouds_all, hour, day_of_week, month,
        # is_weekend, is_holiday, lag_1, lag_2, lag_24
        features = np.array(
            [[
                float(temp_c),
                float(rain_1h),
                float(snow_1h),
                float(clouds_all),
                float(hour),
                float(day_of_week),
                float(month),
                float(is_weekend),
                float(is_holiday),
                float(lag_1),
                float(lag_2),
                float(lag_24),
            ]],
            dtype=float,
        )
        features_scaled = scaler.transform(features)
        raw_pred = float(model.predict(features_scaled, verbose=0)[0, 0])
        predicted_volume = max(0.0, raw_pred)

        st.success(f"Predicted Next-Hour Traffic Volume: **{predicted_volume:,.0f} vehicles/hr**")

        if os.path.exists(REGIMES_PATH):
            regime = infer_kmeans_regime(hour, float(clouds_all))
            st.info(f"Closest KMeans Traffic Regime (from Member 1): **{regime}**")


if __name__ == "__main__":
    main()
