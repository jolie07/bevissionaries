import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AquaGrid-DC | Kampala Sustainability Twin", layout="wide")

GRID_PROFILES = {
    "Kampala, Uganda (90%+ Hydropower)": {"carbon_intensity": 0.059, "indirect_water_m3_mwh": 1.8},
    "Nairobi, Kenya (Geothermal + Hydro)": {"carbon_intensity": 0.120, "indirect_water_m3_mwh": 2.4},
    "US Grid Average (Fossil-Heavy)": {"carbon_intensity": 0.430, "indirect_water_m3_mwh": 5.3},
}


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["water_lag_24h"] = df["total_water_m3"].shift(24)
    df["blowdown_ratio"] = df["blowdown_m3"] / df["evaporation_m3"]
    return df.dropna().reset_index(drop=True)


@st.cache_resource
def load_artifacts(path: str):
    return joblib.load(path)


df = load_data("kampala_dc_telemetry.csv")
artifacts = load_artifacts("aquagrid_models.pkl")
forecaster = artifacts["forecaster"]
scaler = artifacts["scaler"]
detector = artifacts["detector"]
cfg = artifacts["config"]

X_scaled = scaler.transform(df[cfg["forecast_features"]])
df["predicted_water_m3"] = forecaster.predict(X_scaled)
df["detected_fault"] = (detector.predict(df[cfg["anomaly_features"]]) == -1).astype(int)

st.title("AquaGrid-DC: Predictive Water & Carbon Intelligence")
st.caption("Open-Source Cooling Decision Support System | Anchored in Kampala, Uganda (1.5 MW Facility)")

tab1, tab2, tab3 = st.tabs([
    "1. Water Demand Forecaster",
    "2. Silent Leak & Fault Catcher",
    "3. Water–Energy–Carbon Trade-Off",
])

with tab1:
    st.subheader("Short-Term Cooling Water Demand Forecast")
    days = st.slider("Select Forecast Window (Days)", min_value=3, max_value=30, value=7)
    test_slice = df.tail(days * 24)

    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Period Demand", f"{test_slice['predicted_water_m3'].sum():,.0f} m³")
    col2.metric("Actual Metered Demand", f"{test_slice['total_water_m3'].sum():,.0f} m³")
    mae = np.mean(np.abs(test_slice["total_water_m3"] - test_slice["predicted_water_m3"]))
    col3.metric("Forecast Error (MAE)", f"{mae:.3f} m³/hr")

    chart_df = test_slice.set_index("timestamp")[["total_water_m3", "predicted_water_m3"]]
    chart_df.columns = ["Actual Water (m³/hr)", "AI Predicted Water (m³/hr)"]
    st.line_chart(chart_df)

with tab2:
    st.subheader("Automated Mechanical Leak & Blowdown Valve Detection")
    fault_rows = df[df["detected_fault"] == 1]
    excess_water_m3 = np.maximum(0, fault_rows["total_water_m3"] - fault_rows["predicted_water_m3"]).sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Anomalous Hours Flagged", f"{len(fault_rows)} hrs")
    c2.metric("Preventable Water Waste Caught", f"{excess_water_m3 * 1000:,.0f} Liters")
    c3.metric("Detection Latency", "< 1 Hour (vs. 30-Day Bill)")

    window = df.iloc[7850:7950].set_index("timestamp")
    st.write("Live Fault Detection Zoom-In (Pipe Leak Event):")
    st.line_chart(window[["total_water_m3", "predicted_water_m3"]])
    st.dataframe(
        fault_rows[["timestamp", "fault_type", "total_water_m3", "predicted_water_m3", "wue_l_per_kwh"]].head(10),
        use_container_width=True,
    )

with tab3:
    st.subheader("Cooling Strategy & Regional Grid Trade-Off Simulator")
    left, right = st.columns([1, 2])

    with left:
        region = st.selectbox("Select Regional Power Grid", list(GRID_PROFILES.keys()))
        dry_shift_pct = st.slider("Shift to Dry / Hybrid Cooling (%)", min_value=0, max_value=100, value=60)

    profile = GRID_PROFILES[region]
    annual_it_mwh = df["it_load_mw"].sum()
    base_direct_water = df["total_water_m3"].sum()
    base_pue = df["pue"].mean()

    new_pue = base_pue + (0.18 * (dry_shift_pct / 100.0))
    extra_power_mwh = annual_it_mwh * (new_pue - base_pue)
    direct_water_saved = base_direct_water * (dry_shift_pct / 100.0)
    indirect_water_added = extra_power_mwh * profile["indirect_water_m3_mwh"]
    net_water_saved = direct_water_saved - indirect_water_added
    carbon_penalty_tons = extra_power_mwh * profile["carbon_intensity"]

    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Freshwater Saved / Yr", f"{net_water_saved:,.0f} m³", f"{net_water_saved * 1000:,.0f} Liters")
        m2.metric("Extra Chiller Power", f"+{extra_power_mwh:,.0f} MWh/yr")
        m3.metric("Net Carbon Change", f"+{carbon_penalty_tons:,.1f} tons CO₂/yr")

        st.info(
            f"At **{dry_shift_pct}% dry/hybrid cooling** on the **{region}** grid, the facility saves "
            f"**{net_water_saved * 1000:,.0f} liters** of local municipal water annually with a carbon trade-off of "
            f"**{carbon_penalty_tons:,.1f} tons CO₂e/yr**."
        )
