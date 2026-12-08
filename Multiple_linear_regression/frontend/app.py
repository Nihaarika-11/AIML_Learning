
import streamlit as st
import pandas as pd
import joblib
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title="ProfitAI | Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# LOAD MODEL
# --------------------------------
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "MLR_predictive_model.pkl"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model file not found. Place MLR_predictive_model.pkl beside app.py.")
    st.stop()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# --------------------------------
# CUSTOM CSS
# --------------------------------
st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #172338;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #60A5FA;
    margin-bottom: 0px;
}

.subtitle {
    color: #94A3B8;
    font-size: 16px;
    margin-bottom: 25px;
}

.metric-card {
    background: #1E293B;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #334155;
}

.result {
    font-size: 38px;
    font-weight: bold;
    color: #34D399;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

h2, h3 {
    color: #E2E8F0;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR
# --------------------------------
with st.sidebar:
    st.title("📊 ProfitAI")
    st.caption("Business Intelligence System")

    st.divider()

    st.subheader("About the Model")

    st.write("""
    This application uses Multiple Linear
    Regression to predict startup profit
    based on business investment inputs.
    """)

    st.divider()

    st.caption("Model: Multiple Linear Regression")
    st.caption("Algorithm: Supervised Learning")
    st.caption("Output: Predicted Profit")

# --------------------------------
# HEADER
# --------------------------------
st.markdown(
    '<div class="main-title">Profit Prediction Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Analyze business investments and estimate expected profit using Machine Learning.</div>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------
# INPUT SECTION
# --------------------------------
st.subheader("💼 Enter Investment Details")

col1, col2 = st.columns(2)

with col1:
    rd_spend = st.number_input(
        "R&D Spend ($)",
        min_value=0.0,
        value=100000.0,
        step=1000.0
    )

    administration = st.number_input(
        "Administration ($)",
        min_value=0.0,
        value=100000.0,
        step=1000.0
    )

with col2:
    marketing_spend = st.number_input(
        "Marketing Spend ($)",
        min_value=0.0,
        value=150000.0,
        step=1000.0
    )

    state = st.selectbox(
        "Select Startup State",
        ["California", "Florida", "New York"]
    )

st.divider()

# --------------------------------
# STATE ENCODING
# --------------------------------
state_florida = 1 if state == "Florida" else 0
state_new_york = 1 if state == "New York" else 0

# --------------------------------
# PREDICTION
# --------------------------------
st.subheader("🚀 Generate Prediction")

if st.button("Predict Profit"):

    # Maintain exact training feature order
    input_data = pd.DataFrame([[
        rd_spend,
        administration,
        marketing_spend,
        state_florida,
        state_new_york
    ]], columns=[
        "R&D Spend",
        "Administration",
        "Marketing Spend",
        "State_Florida",
        "State_New York"
    ])

    try:
        prediction = float(model.predict(input_data).flatten()[0])

        st.success("Prediction generated successfully!")

        st.markdown("### 📈 Predicted Business Profit")

        st.markdown(
            f'<div class="metric-card">'
            f'<div class="result">${prediction:,.2f}</div>'
            f'<p>Estimated Profit</p>'
            f'</div>',
            unsafe_allow_html=True
        )

        st.divider()

        st.subheader("Investment Summary")

        summary1, summary2, summary3 = st.columns(3)

        summary1.metric("R&D Spend", f"${rd_spend:,.2f}")
        summary2.metric("Administration", f"${administration:,.2f}")
        summary3.metric("Marketing", f"${marketing_spend:,.2f}")

        st.info(f"Selected State: {state}")

        st.caption(
            "Prediction generated using your trained "
            "Multiple Linear Regression model."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# --------------------------------
# FOOTER
# --------------------------------
st.divider()

st.caption(
    "ProfitAI | Built using Python, Streamlit and Scikit-learn"
)
