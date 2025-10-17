import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split

# --- Page config ---
st.set_page_config(page_title="AI Biodiesel Predictor", page_icon="⚗️", layout="centered")

# --- Styling ---
st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(#f0fbf5, #e8f7ef); }
    .title {font-size:22px; font-weight:600;}
    .subtitle {font-size:12px; color: #2f6f4e;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Header ---
col1, col2 = st.columns([0.9, 0.1])
with col1:
    st.markdown("<div class='title'>🌿 AI-based Biodiesel Property Predictor</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Chemical Engineering Graduation Project – AI & Renewable Energy</div>", unsafe_allow_html=True)
with col2:
    st.empty()  # logo placeholder - add an image file named 'logo.png' in the app folder to show it here.

st.write("")

# --- Sidebar / Inputs ---
st.header("🔧 Input Reaction Parameters (experimental)")
methanol = st.number_input("Methanol-to-oil ratio", min_value=3.0, max_value=10.0, value=6.0, step=0.1, format="%.1f")
catalyst = st.number_input("Catalyst concentration (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1, format="%.1f")
temp = st.slider("Reaction Temperature (°C)", 30, 70, 55)
time = st.slider("Reaction Time (min)", 10, 180, 60)
catalyst_type = st.selectbox("Catalyst Type", ["NaOH", "KOH", "Basic resin"])

# --- Synthetic dataset and simple AI models (trained on app start) ---
@st.cache_data(show_spinner=False)
def train_models(random_state=42):
    np.random.seed(random_state)
    N = 600
    # Features
    meth = np.random.uniform(3.0, 10.0, N)
    cat = np.random.uniform(0.1, 3.0, N)
    temp_arr = np.random.uniform(30, 70, N)
    time_arr = np.random.uniform(10, 180, N)
    cat_type_arr = np.random.choice(["NaOH", "KOH", "Basic resin"], size=N, p=[0.45,0.45,0.10])

    # Build DataFrame
    df = pd.DataFrame({
        "methanol": meth,
        "catalyst": cat,
        "temp": temp_arr,
        "time": time_arr,
        "catalyst_type": cat_type_arr
    })

    # Create synthetic targets with realistic-looking relationships + noise
    # Yield depends positively on methanol, catalyst (to a point), temp (optimal ~55), time (more time => better up to a limit), catalyst type affects offset.
    def temp_effect(t):
        # peak near 55C
        return -0.02*(t-55)**2 + 8.0

    base_yield = 40 + 2.2*df.methanol + 6.0*(1 - np.exp(-0.8*df.catalyst)) + temp_effect(df.temp) + 0.03*df.time
    # catalyst type offsets:
    offsets = {"NaOH": 2.0, "KOH": 1.5, "Basic resin": -1.0}
    base_yield += df.catalyst_type.map(offsets)
    yield_target = base_yield + np.random.normal(0, 3.5, N)  # add noise

    # Density: slightly decreases with higher methanol ratio, small catalyst effect, small temp effect
    density = 0.90 - 0.002*df.methanol + 0.0005*df.catalyst - 0.0008*(df.temp-50) + np.random.normal(0, 0.004, N)

    # Viscosity: decreases with methanol, increases with catalyst and time slightly
    viscosity = 6.0 - 0.28*df.methanol + 0.25*df.catalyst + 0.002*df.time + np.random.normal(0, 0.4, N)

    df["yield"] = yield_target
    df["density"] = density
    df["viscosity"] = viscosity

    # Preprocess categorical features
    cat_features = ["catalyst_type"]
    numeric_features = ["methanol", "catalyst", "temp", "time"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", sparse=False), cat_features)
        ], remainder="passthrough"
    )

    # Models for yield, density, viscosity
    X = df[["catalyst_type","methanol","catalyst","temp","time"]]
    y_yield = df["yield"]
    y_density = df["density"]
    y_visc = df["viscosity"]

    model_yield = make_pipeline(preprocessor, LinearRegression())
    model_density = make_pipeline(preprocessor, LinearRegression())
    model_visc = make_pipeline(preprocessor, LinearRegression())

    model_yield.fit(X, y_yield)
    model_density.fit(X, y_density)
    model_visc.fit(X, y_visc)

    return model_yield, model_density, model_visc, df

model_yield, model_density, model_visc, df_data = train_models()

# --- Prediction ---
input_df = pd.DataFrame([{
    "catalyst_type": catalyst_type,
    "methanol": methanol,
    "catalyst": catalyst,
    "temp": temp,
    "time": time
}])

y_pred = model_yield.predict(input_df)[0]
density_pred = model_density.predict(input_df)[0]
visc_pred = model_visc.predict(input_df)[0]

# Cap outputs to realistic ranges
y_pred = float(np.clip(y_pred, 0, 100))
density_pred = float(np.clip(density_pred, 0.6, 1.2))
visc_pred = float(np.clip(visc_pred, 0.1, 50.0))

# --- Display results ---
if st.button("🔮 Predict Yield"):
    st.subheader("Prediction Results")
    st.success(f"✅ Predicted Biodiesel Yield: {y_pred:.2f} %")
    st.info(f"💧 Predicted Density: {density_pred:.3f} g/cm³")
    st.warning(f"🧪 Predicted Viscosity: {visc_pred:.2f} cSt")

    # Simple textual explanation based on feature contributions (approximate)
    explanation = []
    if methanol >= 6.0:
        explanation.append("Higher methanol ratio contributed positively to yield.")
    else:
        explanation.append("Lower methanol ratio may limit yield; consider increasing it slightly.")

    if 50 <= temp <= 60:
        explanation.append("Temperature is near optimal (50–60°C) for better conversion.")
    elif temp < 50:
        explanation.append("Temperature is lower than optimal; increasing temperature may improve yield.")
    else:
        explanation.append("Temperature is higher than optimal; too high may reduce selectivity.")

    if catalyst >= 1.5:
        explanation.append("Catalyst concentration is relatively high and helps conversion.")
    else:
        explanation.append("Catalyst concentration is modest; increasing it may improve yield up to a point.")

    if time >= 60:
        explanation.append("Sufficient reaction time to approach completion.")
    else:
        explanation.append("Short reaction time may limit conversion; consider longer reaction time.")

    # Catalyst type comment
    if catalyst_type == "NaOH":
        explanation.append("NaOH typically gives good yields in transesterification.")
    elif catalyst_type == "KOH":
        explanation.append("KOH is also effective; yields similar to NaOH.")
    else:
        explanation.append("Basic resins are milder catalysts and may give slightly lower yields.")

    st.write("**Interpretation:** " + " ".join(explanation))

    # --- Plot selection ---
    st.markdown("---")
    st.subheader("Interactive plot: choose a variable to plot vs Predicted Yield")
    var = st.selectbox("Select variable for X-axis", options=["Temperature (°C)","Methanol-to-oil ratio","Reaction Time (min)","Catalyst Type"])

    # Prepare data for plotting: vary chosen variable across typical range, hold others fixed at input
    def make_plot_data(var_name):
        base = {
            "methanol": methanol,
            "catalyst": catalyst,
            "temp": temp,
            "time": time,
            "catalyst_type": catalyst_type
        }
        if var_name == "Temperature (°C)":
            xs = np.linspace(30,70,40)
            X_plot = pd.DataFrame([{"catalyst_type": base["catalyst_type"], "methanol": base["methanol"], "catalyst": base["catalyst"], "temp": x, "time": base["time"]} for x in xs])
        elif var_name == "Methanol-to-oil ratio":
            xs = np.linspace(3.0,10.0,40)
            X_plot = pd.DataFrame([{"catalyst_type": base["catalyst_type"], "methanol": x, "catalyst": base["catalyst"], "temp": base["temp"], "time": base["time"]} for x in xs])
        elif var_name == "Reaction Time (min)":
            xs = np.linspace(10,180,40)
            X_plot = pd.DataFrame([{"catalyst_type": base["catalyst_type"], "methanol": base["methanol"], "catalyst": base["catalyst"], "temp": base["temp"], "time": x} for x in xs])
        else:  # Catalyst Type
            xs = ["NaOH","KOH","Basic resin"]
            X_plot = pd.DataFrame([{"catalyst_type": x, "methanol": base["methanol"], "catalyst": base["catalyst"], "temp": base["temp"], "time": base["time"]} for x in xs])
        return xs, X_plot

    xs, X_plot = make_plot_data(var)

    y_plot = model_yield.predict(X_plot)

    fig, ax = plt.subplots(figsize=(6,3))
    if var == "Catalyst Type":
        ax.bar(xs, y_plot, edgecolor="black")
    else:
        ax.plot(xs, y_plot, marker="o", linewidth=2)
    ax.set_xlabel(var)
    ax.set_ylabel("Predicted Yield (%)")
    ax.set_title(f"{var} vs Predicted Yield")
    ax.grid(True)
    st.pyplot(fig)

    st.markdown("---")
    st.caption("Note: Model trained on synthetic data to simulate expected trends. Replace with experimental dataset for production-grade predictions.")

else:
    st.info("Enter reaction parameters and click 'Predict Yield' to get predictions and plots.")

# --- Footer ---
st.markdown("---")
st.caption("Chemical Engineering Graduation Project – AI & Renewable Energy")