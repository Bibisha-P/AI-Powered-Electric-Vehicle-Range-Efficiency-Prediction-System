# ================================
# ⚡ EV Smart Range & Efficiency Predictor (Auto Dataset Version)
# ================================

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
import time
import os

# ============================================
# 1️⃣ Load and Clean Dataset Automatically
# ============================================

st.title("🚗 EV Smart Range & Efficiency Predictor (Telemetry-based)")

DATA_PATH = "cleaned_electric_vehicles_2025.csv"

if not os.path.exists(DATA_PATH):
    st.error("❌ cleaned_dataset.csv not found in the current directory. Please place it beside this file.")
    st.stop()

# Load dataset
df = pd.read_csv(DATA_PATH)
st.success("✅ Cleaned dataset loaded successfully!")
st.dataframe(df.head())

# Basic cleaning
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
df = df.dropna(subset=["range_km", "battery_capacity_kwh"], how="any")

# Derived column
df["efficiency_km_per_kwh"] = df["range_km"] / df["battery_capacity_kwh"]

# ============================================
# 2️⃣ Train Models (Offline Learning)
# ============================================

st.subheader("📊 Training Models...")

feature_cols = [c for c in df.columns if c not in ["range_km", "efficiency_km_per_kwh", "brand", "model"]]
X = df[feature_cols].select_dtypes(include=[np.number]).fillna(0)

# Model for Range
y_range = df["range_km"]
X_train, X_test, y_train, y_test = train_test_split(X, y_range, test_size=0.2, random_state=42)
rf_range = RandomForestRegressor(n_estimators=100, random_state=42)
rf_range.fit(X_train, y_train)

preds_range = rf_range.predict(X_test)
st.write(f"🔋 Range Model R²: {r2_score(y_test, preds_range):.3f} | MAE: {mean_absolute_error(y_test, preds_range):.2f} km")

# Model for Efficiency
y_eff = df["efficiency_km_per_kwh"]
X_train, X_test, y_train, y_test = train_test_split(X, y_eff, test_size=0.2, random_state=42)
rf_eff = RandomForestRegressor(n_estimators=100, random_state=42)
rf_eff.fit(X_train, y_train)

preds_eff = rf_eff.predict(X_test)
st.write(f"⚡ Efficiency Model R²: {r2_score(y_test, preds_eff):.3f} | MAE: {mean_absolute_error(y_test, preds_eff):.2f} km/kWh")

joblib.dump(rf_range, "ev_range_model.pkl")
joblib.dump(rf_eff, "ev_eff_model.pkl")

st.success("✅ Models trained successfully and saved!")

# ============================================
# 3️⃣ Real-Time Telemetry Simulation (Driver View)
# ============================================

st.header("🚘 Real-Time Telemetry Simulation")

st.markdown("""
Simulate **live driving conditions** and watch how range & efficiency change  
with speed, battery, and driving style — just like a real EV dashboard.
""")

# Telemetry Inputs
speed = st.slider("Current Speed (km/h)", 0, 150, 60)
battery = st.slider("Battery Level (%)", 0, 100, 80)
weight = st.slider("Vehicle Weight (kg)", 800, 2500, 1600)
drag_coeff = st.slider("Aerodynamic Drag Coefficient (Cd)", 0.2, 0.4, 0.3)
acc_time = st.slider("Acceleration (0–100 km/h in sec)", 3, 15, 8)
ac_on = st.selectbox("AC Usage", ["Off", "On"])
mode = st.selectbox("Driving Mode", ["Eco", "Normal", "Sport"])

# Physics-based Efficiency Logic (demo realistic)
base_eff = 6.0  # base efficiency (km/kWh)
eff = base_eff

# Speed effect
if speed > 100:
    eff -= 0.8
elif speed > 80:
    eff -= 0.5
elif speed < 40:
    eff += 0.3

# Weight & drag impact
eff *= (1600 / weight)
eff *= (0.3 / drag_coeff)

# AC & driving mode impact
if ac_on == "On":
    eff -= 0.3
if mode == "Sport":
    eff -= 0.7
elif mode == "Eco":
    eff += 0.4

eff = max(eff, 2.0)  # realistic lower bound
battery_kwh = 75 * (battery / 100)
predicted_range = eff * battery_kwh

# Display metrics
st.metric("⚡ Predicted Efficiency", f"{eff:.2f} km/kWh")
st.metric("🔋 Predicted Range", f"{predicted_range:.1f} km")

# Eco Index
eco_index = (eff / 6.0) * 100
eco_status = "Excellent" if eco_index > 110 else "Good" if eco_index > 90 else "Low"
st.write(f"🌱 **Eco Index:** {eco_index:.1f}% — {eco_status}")

# Simulation Visualization
st.subheader("📈 Simulated Driving Session")
if st.button("Start Simulation"):
    st.info("Simulation running for 10 steps...")
    chart = st.line_chart()
    progress = st.empty()

    for i in range(10):
        speed = np.random.randint(30, 120)
        battery -= np.random.uniform(2.0, 4.0)
        battery = max(battery, 0)
        eff_live = eff - np.random.uniform(-0.2, 0.2)
        range_live = eff_live * 75 * (battery / 100.0)

        chart.add_rows({"Speed (km/h)": [speed], "Predicted Range (km)": [range_live]})
        progress.text(f"Speed: {speed} km/h | Battery: {battery:.1f}% | Range: {range_live:.1f} km")
        time.sleep(1.5)

st.success("✅ Ready! Adjust sliders and see real-time predictions.")
