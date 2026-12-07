
import streamlit as st
import numpy as np
import joblib
from pathlib import Path

# =========================================
# 1. PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="SalaryIQ | Salary Predictor",
    page_icon="📊",
    layout="wide"
)

# =========================================
# 2. LOAD TRAINED MODEL
# =========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "SLR_predictive_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model = None
    model_loaded = False
    st.error(f"Model loading error: {e}")

# =========================================
# 3. DARK MODE DESIGN
# =========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

.stApp {
    background-color: #0B1020;
    color: #F1F5F9;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main headings */

h1 {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #E2E8F0 !important;
}

p, label {
    color: #CBD5E1;
}

/* Hero section */

.hero {
    background: linear-gradient(120deg, #172554, #312E81, #172033);
    border: 1px solid #394B80;
    border-radius: 20px;
    padding: 38px;
    margin-bottom: 30px;
}

.hero-tag {
    color: #93C5FD;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 38px;
    font-weight: 800;
    margin-top: 15px;
    line-height: 1.3;
}

.hero-description {
    color: #C7D2FE;
    font-size: 15px;
    margin-top: 12px;
}

/* Cards */

.panel {
    background: linear-gradient(145deg, #17233D, #111C30);
    border: 1px solid #2B3E5C;
    border-radius: 15px;
    padding: 24px;
    margin-bottom: 15px;
}

.panel-title {
    color: #93C5FD;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 1px;
}

/* Prediction result */

.result-card {
    background: linear-gradient(135deg, #10352D, #123B52);
    border: 1px solid #18785B;
    border-radius: 16px;
    padding: 28px;
    margin-bottom: 18px;
}

.result-label {
    color: #86EFAC;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.result-value {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
    margin: 15px 0;
}

.result-subtitle {
    color: #A7F3D0;
    font-size: 13px;
}

/* Metrics */

div[data-testid="stMetric"] {
    background: #17233D;
    border: 1px solid #2B3E5C;
    border-radius: 12px;
    padding: 18px;
}

div[data-testid="stMetricLabel"] {
    color: #93C5FD !important;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

/* Input fields */

div[data-baseweb="input"] {
    background: #17233D;
    border: 1px solid #334766;
    border-radius: 9px;
}

div[data-baseweb="input"] input {
    color: #FFFFFF !important;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #2563EB, #7C3AED);
    color: #FFFFFF !important;
    border: none;
    border-radius: 10px;
    height: 48px;
    font-weight: 700;
    transition: 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #3B82F6, #8B5CF6);
    transform: translateY(-2px);
}

/* Alerts */

div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Divider */

hr {
    border-color: #263550;
}

/* Expanders */

div[data-testid="stExpander"] {
    background: #141F32;
    border: 1px solid #2B3E5C;
    border-radius: 12px;
}

/* Captions */

.stCaption {
    color: #8495AE !important;
}

/* Footer */

footer {
    visibility: hidden;
}

@media(max-width: 768px) {
    .hero {
        padding: 23px;
    }

    .hero-title {
        font-size: 28px;
    }

    .result-value {
        font-size: 28px;
    }
}

</style>
""", unsafe_allow_html=True)

# =========================================
# 4. HERO SECTION
# =========================================

st.markdown("""
<div class="hero">

    <div class="hero-tag">
        SALARYIQ / MACHINE LEARNING
    </div>

    <div class="hero-title">
        Know Your Worth.<br>
        Predict Your Future.
    </div>

    <div class="hero-description">
        An intelligent salary estimation platform
        powered by Linear Regression Machine Learning.
    </div>

</div>
""", unsafe_allow_html=True)

# =========================================
# 5. MAIN DASHBOARD
# =========================================

left, right = st.columns([1, 1.15], gap="large")

with left:

    st.markdown("### 01 / Employee Information")

    st.markdown("""
    <div class="panel">
        <div class="panel-title">
            EXPERIENCE DETAILS
        </div>
        <p>
            Enter your professional experience
            to estimate your potential salary.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("salary_form"):

        experience = st.number_input(
            "Years of Experience",
            min_value=0.0,
            max_value=50.0,
            value=1.0,
            step=0.5
        )

        st.caption("Enter experience in years.")

        submit = st.form_submit_button(
            "✦  Generate Salary Prediction",
            use_container_width=True
        )

with right:

    st.markdown("### 02 / Prediction Results")

    if submit:

        if not model_loaded:

            st.error("Please check your trained model file.")

        else:

            try:

                input_data = np.array([[experience]])

                prediction = float(
                    np.asarray(
                        model.predict(input_data)
                    ).reshape(-1)[0]
                )

                st.markdown(f"""
                <div class="result-card">

                    <div class="result-label">
                        YOUR ESTIMATED SALARY
                    </div>

                    <div class="result-value">
                        {prediction:,.2f}
                    </div>

                    <div class="result-subtitle">
                        ✓ Prediction generated successfully
                    </div>

                </div>
                """, unsafe_allow_html=True)

                metric1, metric2 = st.columns(2)

                metric1.metric(
                    "Experience",
                    f"{experience} Years"
                )

                metric2.metric(
                    "Predicted Salary",
                    f"{prediction:,.2f}"
                )

                st.success(
                    "Your salary prediction is ready!"
                )

                st.caption(
                    "This estimate is generated using your "
                    "trained Linear Regression model."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")

    else:

        st.markdown("""
        <div class="panel" style="
            min-height: 250px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            text-align: center;
        ">

            <div style="font-size: 45px;">
                📈
            </div>

            <h3 style="color:#FFFFFF;">
                Your prediction awaits
            </h3>

            <p style="color:#94A3B8;">
                Enter your experience and generate
                a prediction to see your estimated salary.
            </p>

        </div>
        """, unsafe_allow_html=True)

# =========================================
# 6. MODEL INFORMATION
# =========================================

st.divider()

st.markdown("### 03 / Model Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">ALGORITHM</div>
        <h3>Linear Regression</h3>
        <p>Supervised Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">INPUT FEATURE</div>
        <h3>Experience</h3>
        <p>Years of professional experience</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="panel">
        <div class="panel-title">OUTPUT</div>
        <h3>Salary</h3>
        <p>Predicted salary value</p>
    </div>
    """, unsafe_allow_html=True)

# =========================================
# 7. TECHNICAL DETAILS
# =========================================

with st.expander("View Technical Details"):

    st.write("**Project:** Salary Prediction")

    st.write("**Dataset:** Salary_Data.csv")

    st.write("**Trained Model:** SLR_predictive_model.pkl")

    st.write("**Algorithm:** Simple Linear Regression")

    st.write("**Frontend:** Streamlit")

    st.write("**Libraries:** Python, NumPy, Scikit-learn, Joblib")

# =========================================
# 8. FOOTER
# =========================================

st.divider()

st.markdown("""
<center style="
    color:#64748B;
    font-size:12px;
">
    SALARYIQ © 2026
    <br>
    Built with Python & Streamlit
</center>
""", unsafe_allow_html=True)
