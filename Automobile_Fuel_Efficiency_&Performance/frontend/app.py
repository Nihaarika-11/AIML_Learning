import textwrap
import streamlit as st
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AutoPredict AI",
    page_icon="🚗",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Automobile_performance_predictive_model.pkl"

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = None

if MODEL_PATH.exists():
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Unable to load model: {e}")

# ==========================================
# CUSTOM CSS - AUTOMOTIVE THEME
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background-color: #F2EDE3;
    color: #243B40;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header */

.hero {
    background: linear-gradient(120deg, #172D35, #25434A);
    padding: 34px;
    border-radius: 18px;
    margin-bottom: 25px;
    border-bottom: 5px solid #C47B48;
}

.hero-tag {
    color: #E9A66B;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
    margin-top: 12px;
    line-height: 1.2;
}

.hero-desc {
    color: #D1DEDC;
    font-size: 14px;
    margin-top: 12px;
    line-height: 1.6;
}

/* Section titles */

.section-title {
    color: #243B40;
    font-size: 21px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 6px;
}

.section-subtitle {
    color: #697675;
    font-size: 13px;
    margin-bottom: 18px;
}

/* Input panels */

.input-panel {
    background: #FFFFFF;
    border: 1px solid #DED9CF;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
}

.panel-heading {
    color: #3E8177;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-bottom: 14px;
}

/* Inputs */

div[data-baseweb="input"] {
    background-color: #FAF9F6;
    border-radius: 8px;
    border: 1px solid #D8D2C7;
}

div[data-baseweb="input"] input {
    color: #243B40 !important;
}

div[data-baseweb="select"] > div {
    background-color: #FAF9F6;
    border-color: #D8D2C7;
}

/* Buttons */

.stFormSubmitButton > button {
    background-color: #C47B48;
    color: white !important;
    border: none;
    border-radius: 9px;
    height: 49px;
    font-size: 15px;
    font-weight: 700;
    transition: 0.2s;
}

.stFormSubmitButton > button:hover {
    background-color: #A96537;
    transform: translateY(-2px);
}

/* Results */

.result-card {
    padding: 23px;
    border-radius: 13px;
    min-height: 145px;
}

.mileage-card {
    background: #E1EEE8;
    border-left: 5px solid #3E8177;
}

.speed-card {
    background: #F7E7D8;
    border-left: 5px solid #C47B48;
}

.acceleration-card {
    background: #E7EAF2;
    border-left: 5px solid #6477A0;
}

.result-label {
    color: #586B68;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-value {
    color: #243B40;
    font-size: 32px;
    font-weight: 800;
    margin-top: 15px;
}

.result-unit {
    color: #697675;
    font-size: 12px;
}

/* Info */

.info-box {
    background: #E6E0D5;
    border-radius: 12px;
    padding: 18px;
    color: #465652;
    font-size: 13px;
    line-height: 1.7;
}

.footer {
    text-align: center;
    color: #78827D;
    font-size: 12px;
    padding: 25px;
}

hr {
    border-color: #D8D2C7;
}
.stNumberInput label,
.stSelectbox label {
    color: #243B40 !important;
    font-weight: 600 !important;
}

.stNumberInput input {
    color: #243B40 !important;
    background-color: #FFFFFF !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================




st.markdown(
    """
<div class="hero">
<div class="hero-tag">AUTOMOTIVE ENGINEERING / MACHINE LEARNING</div>
<div class="hero-title">AutoPredict AI</div>
<div style="color:#E9A66B; font-size:22px; font-weight:600;">
Vehicle Performance Estimator
</div>
<div class="hero-desc">
Explore how vehicle specifications influence fuel efficiency,
maximum speed and acceleration. Configure your vehicle and
generate performance estimates.
</div>
</div>
""",
    unsafe_allow_html=True
)



# ==========================================
# VEHICLE INPUT FORM
# ==========================================

# ==========================================
# VEHICLE INPUT FORM
# ==========================================

with st.form("vehicle_inputs"):

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("#### 🛠️ ENGINE SPECIFICATIONS")

        engine_cc = st.number_input(
            "Engine Capacity (CC)",
            min_value=500,
            max_value=8000,
            value=2000,
            step=100
        )

        horsepower = st.number_input(
            "Horsepower (HP)",
            min_value=30,
            max_value=1500,
            value=180,
            step=10
        )

        cylinders = st.selectbox(
            "Number of Cylinders",
            [3, 4, 5, 6, 8, 10, 12, 16],
            index=1
        )

    with col2:

        st.markdown("#### 🚘 VEHICLE SPECIFICATIONS")

        vehicle_weight = st.number_input(
            "Vehicle Weight (KG)",
            min_value=500,
            max_value=5000,
            value=1450,
            step=50
        )

        aerodynamic_drag = st.number_input(
            "Aerodynamic Drag Coefficient (Cd)",
            min_value=0.10,
            max_value=1.00,
            value=0.29,
            step=0.01,
            format="%.2f"
        )

        transmission_gears = st.selectbox(
            "Transmission Gears",
            [4, 5, 6, 7, 8, 9, 10],
            index=2
        )

    st.markdown("")

    predict_button = st.form_submit_button(
        "Calculate Vehicle Performance  →",
        use_container_width=True
    )


# ==========================================
# PREDICTION
# ==========================================

if predict_button:

    if model is None:

        st.error(
            "Model file not found or could not be loaded. "
            "Check your model filename and folder."
        )

    else:

        try:

            input_data = pd.DataFrame(
                [[
                    engine_cc,
                    horsepower,
                    vehicle_weight,
                    cylinders,
                    aerodynamic_drag,
                    transmission_gears
                ]],
                columns=[
                    "Engine_CC",
                    "Horsepower",
                    "Vehicle_Weight",
                    "Cylinders",
                    "Aerodynamic_Drag",
                    "Transmission_Gears"
                ]
            )

            prediction = np.asarray(
                model.predict(input_data)
            ).reshape(-1)

            if len(prediction) != 3:
                raise ValueError(
                    "Expected exactly three model outputs. "
                    "Check your model's target configuration."
                )

            mileage = float(prediction[0])
            max_speed = float(prediction[1])
            acceleration = float(prediction[2])

            if not np.all(np.isfinite(prediction)):
                raise ValueError("Model returned invalid predictions.")

            if mileage < 0 or max_speed < 0 or acceleration < 0:
                st.warning(
                    "The model returned a negative performance "
                    "estimate. Review your training data and model."
                )

            st.markdown("---")

            st.markdown(
                '<div class="section-title">Performance Estimates</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-subtitle">'
                'Predictions generated from your vehicle specifications.'
                '</div>',
                unsafe_allow_html=True
            )

            r1, r2, r3 = st.columns(3, gap="medium")

            with r1:
                st.markdown(f"""
                <div class="result-card mileage-card">
                    <div class="result-label">FUEL EFFICIENCY</div>
                    <div class="result-value">{mileage:.2f}</div>
                    <div class="result-unit">KMPL</div>
                </div>
                """, unsafe_allow_html=True)

            with r2:
                st.markdown(f"""
                <div class="result-card speed-card">
                    <div class="result-label">MAXIMUM SPEED</div>
                    <div class="result-value">{max_speed:.2f}</div>
                    <div class="result-unit">KM/H</div>
                </div>
                """, unsafe_allow_html=True)

            with r3:
                st.markdown(f"""
                <div class="result-card acceleration-card">
                    <div class="result-label">0–100 KM/H</div>
                    <div class="result-value">{acceleration:.2f}</div>
                    <div class="result-unit">SECONDS</div>
                </div>
                """, unsafe_allow_html=True)

            # Vehicle summary

            st.markdown("---")

            st.markdown("### Configuration Summary")

            summary = pd.DataFrame({
                "Vehicle Parameter": [
                    "Engine Capacity",
                    "Horsepower",
                    "Vehicle Weight",
                    "Cylinders",
                    "Aerodynamic Drag",
                    "Transmission Gears"
                ],
                "Selected Value": [
                    f"{engine_cc} CC",
                    f"{horsepower} HP",
                    f"{vehicle_weight} KG",
                    cylinders,
                    f"{aerodynamic_drag:.2f} Cd",
                    transmission_gears
                ]
            })

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            # Download prediction

            report = pd.DataFrame({
                "Mileage_KMPL": [mileage],
                "Max_Speed_KMPH": [max_speed],
                "Acceleration_0_100_Sec": [acceleration]
            })

            st.download_button(
                "Download Prediction Report",
                data=report.to_csv(index=False),
                file_name="vehicle_performance_report.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# ==========================================
# PROJECT INFORMATION
# ==========================================

with st.expander("About this prediction system"):

    st.write("""
    AutoPredict AI is a machine learning application
    designed to estimate vehicle performance using
    historical automobile data.

    **Input features**
    - Engine CC
    - Horsepower
    - Vehicle Weight
    - Cylinders
    - Aerodynamic Drag
    - Transmission Gears

    **Predicted outputs**
    - Mileage (KMPL)
    - Maximum Speed (KMPH)
    - Acceleration (0–100 KM/H)

    The application uses your trained machine learning
    model. Predictions are estimates and should not be
    treated as certified vehicle test results.
    """)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    AutoPredict AI · Automotive Performance Prediction
    <br>
    Machine Learning Engineering Project
</div>
""", unsafe_allow_html=True)
