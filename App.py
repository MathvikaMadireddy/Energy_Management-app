import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

st.set_page_config(page_title="Energy Consumption App", layout="wide")
st.title("🏠 Household Energy Analytics & Forecasting")

@st.cache_data
def load_data():
    df = pd.read_csv("household_energy.csv", parse_dates=['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day'] = df['timestamp'].dt.day
    df['weekday'] = df['timestamp'].dt.dayofweek
    df['date'] = df['timestamp'].dt.date
    return df

df = load_data()

# Sidebar to choose
option = st.sidebar.radio("Select Mode", ["📊 Analytics", "🔮 Prediction"])

# ===============================
# 📊 ANALYTICS SECTION
# ===============================
if option == "📊 Analytics":
    st.subheader("📈 Summary and Trends")
    st.write(df.describe())

    st.markdown("### Daily Energy Trend")
    daily_sum = df.groupby('date')['energy_consumption'].sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily_sum.index, daily_sum.values, marker='o', color='orange')
    ax.set_xlabel("Date")
    ax.set_ylabel("Energy (kWh)")
    ax.set_title("Daily Energy Consumption")
    st.pyplot(fig)

    st.markdown("### Inefficiency Detection")
    df['moving_avg'] = df['energy_consumption'].rolling(window=6, min_periods=1).mean()
    df['inefficient'] = df['energy_consumption'] > 1.25 * df['moving_avg']
    ineff_df = df[df['inefficient']]
    st.dataframe(ineff_df[['timestamp', 'energy_consumption', 'moving_avg']].head())

    st.markdown("### Smart Recommendations")
    recommendations = []
    for _, row in ineff_df.iterrows():
        if row['device_usage'] > 0:
            recommendations.append("🔌 Turn off idle devices when not needed.")
        if row['outside_temperature'] > 30:
            recommendations.append("🌞 It's hot outside—adjust thermostat or blinds.")
        if row['hour'] in [0, 1, 2, 3, 4] and row['energy_consumption'] > 2:
            recommendations.append("🌙 High night-time usage—check appliances.")
    unique_recs = list(set(recommendations))
    if unique_recs:
        st.write(unique_recs)
    else:
        st.success("✅ Energy usage looks efficient!")

# ===============================
# 🔮 PREDICTION SECTION
# ===============================
if option == "🔮 Prediction":
    st.subheader("📌 Provide Inputs for Prediction")

    temp = st.number_input("Room Temperature (°C)", 0.0, 50.0, 24.0)
    out_temp = st.number_input("Outside Temperature (°C)", 0.0, 50.0, 30.0)
    usage = st.number_input("Device Usage (on=1/off=0)", 0.0, 5.0, 1.0)
    hr = st.slider("Hour", 0, 23, 12)
    wk = st.selectbox("Day of the Week (0=Mon, 6=Sun)", list(range(7)))

    input_df = pd.DataFrame([[temp, out_temp, usage, hr, wk]],
                            columns=['temperature', 'outside_temperature', 'device_usage', 'hour', 'weekday'])

    st.write("📄 Input Features")
    st.dataframe(input_df)

    # Train and Predict
    features = ['temperature', 'outside_temperature', 'device_usage', 'hour', 'weekday']
    X = df[features]
    y = df['energy_consumption']
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(x_train, y_train)

    pred = model.predict(input_df)[0]
    rmse = np.sqrt(mean_squared_error(y_test, model.predict(x_test)))

    st.success(f"🔋 Predicted Energy Consumption: {pred:.2f} kWh")
    st.info(f"📉 Model RMSE: {rmse:.2f} kWh")

