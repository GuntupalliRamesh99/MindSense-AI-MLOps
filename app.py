
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="MindSense AI Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# Updated model path for local and cloud deployment
MODEL_PATH = BASE_DIR / "deployment" / "model.pkl"


# ============================================================
# 2. CUSTOM COLORFUL DASHBOARD THEME
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #172554;
    --muted: #64748b;
    --purple: #7c3aed;
    --blue: #2563eb;
    --cyan: #0891b2;
    --pink: #db2777;
    --green: #059669;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 8% 4%, rgba(196,181,253,.34), transparent 26%),
        radial-gradient(circle at 94% 12%, rgba(125,211,252,.30), transparent 24%),
        linear-gradient(135deg, #f8faff 0%, #eef2ff 52%, #fdf2f8 100%);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: rgba(255,255,255,0.65);
}

.block-container {
    max-width: 1380px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #172554 !important;
    letter-spacing: -0.5px;
}

p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
    color: #334155;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 34px 38px;
    border-radius: 26px;
    margin-bottom: 26px;
    color: white;
    background: linear-gradient(115deg, #5b21b6 0%, #6d28d9 38%, #2563eb 75%, #0891b2 100%);
    box-shadow: 0 16px 40px rgba(79,70,229,.22);
}

.hero:after {
    content: "✦";
    position: absolute;
    right: 5%;
    top: -42px;
    font-size: 190px;
    color: rgba(255,255,255,.10);
}

.hero h1 {
    color: white !important;
    font-size: 2.35rem !important;
    margin: 0 0 8px 0;
    font-weight: 800 !important;
}

.hero p {
    color: #ede9fe !important;
    font-size: 1.02rem;
    margin: 4px 0;
}

.eyebrow {
    color: #ddd6fe;
    font-size: .78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.6px;
    margin-bottom: 8px;
}

.section-heading {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 18px 0 12px 0;
    font-weight: 800;
    color: #1e1b4b;
    font-size: 1.15rem;
}

.info-card {
    background: rgba(255,255,255,.88);
    border: 1px solid #e0e7ff;
    border-radius: 20px;
    padding: 20px 22px;
    box-shadow: 0 8px 24px rgba(30,41,59,.055);
    margin-bottom: 14px;
}

.metric-card {
    background: white;
    border: 1px solid #e0e7ff;
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 8px 24px rgba(30,41,59,.06);
    min-height: 112px;
}

.metric-label {
    color: #64748b;
    font-size: .83rem;
    font-weight: 600;
    margin-bottom: 7px;
}

.metric-value {
    color: #312e81;
    font-size: 1.8rem;
    font-weight: 800;
}

.metric-icon {
    font-size: 1.35rem;
    margin-bottom: 6px;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background: #ffffff !important;
    border-radius: 11px !important;
}

div[data-testid="stNumberInput"] input {
    color: #172554 !important;
}

div[data-testid="stSelectbox"] span {
    color: #172554 !important;
}

.stButton > button {
    background: linear-gradient(100deg, #7c3aed, #2563eb 58%, #0891b2);
    color: white !important;
    border: 0;
    border-radius: 13px;
    min-height: 3.1rem;
    font-size: 1rem;
    font-weight: 750;
    box-shadow: 0 8px 18px rgba(79,70,229,.22);
    transition: all .2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 24px rgba(79,70,229,.28);
}

.result-panel {
    background: linear-gradient(120deg, #047857, #0d9488 55%, #0891b2);
    border-radius: 24px;
    padding: 28px;
    text-align: center;
    color: white;
    box-shadow: 0 14px 30px rgba(5,150,105,.20);
    margin: 18px 0;
}

.result-panel .result-title {
    color: #ccfbf1;
    font-size: 1rem;
    font-weight: 650;
}

.result-panel .result-value {
    color: white;
    font-size: 3.2rem;
    line-height: 1.2;
    font-weight: 800;
    margin: 8px 0;
}

.result-panel .result-note {
    color: #d1fae5;
    font-size: .9rem;
}

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #312e81 0%, #4c1d95 55%, #1e40af 100%);
}

div[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

div[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255,255,255,.08);
    border-radius: 10px;
    padding: 8px 10px;
    margin-bottom: 5px;
}

div[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.22);
}

div[data-testid="stAlert"] {
    border-radius: 13px;
}

.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #7c3aed, #2563eb, #06b6d4);
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: .85rem;
    padding: 18px 0 4px 0;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================
@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


model = load_model()


# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:

    st.markdown("# 🧠 MindSense AI")
    st.caption("MENTAL TIREDNESS PREDICTION")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        ["🏠 Prediction Dashboard", "ℹ️ About Project"]
    )

    st.markdown("---")
    st.markdown("### ✨ Project overview")

    st.write(
        "A machine-learning application that estimates "
        "a mental tiredness score from work, lifestyle "
        "and environment inputs."
    )

    st.markdown("---")
    st.caption("Built with Python • Scikit-learn • Streamlit")


# ============================================================
# 5. HERO HEADER
# ============================================================
st.markdown("""
<div class="hero">
    <div class="eyebrow">MACHINE LEARNING • REGRESSION</div>
    <h1>🧠 MindSense AI Dashboard</h1>
    <p>Understand patterns in work activity, lifestyle and environment.</p>
    <p>Enter the information below to generate a model-based mental tiredness score estimate.</p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# 6. ABOUT PAGE
# ============================================================
if page == "ℹ️ About Project":

    st.markdown("## 📌 About MindSense AI")

    st.markdown("""
    <div class="info-card">
        <h3>🎯 Project objective</h3>

        <p>
        This application demonstrates a regression model
        that estimates a mental tiredness score using the
        input features supplied by the user.
        </p>

        <h3>🧩 Input categories</h3>

        <ul>
            <li><b>Work activity:</b> decisions, context switching, notifications, screen time and deep work.</li>
            <li><b>Lifestyle:</b> sleep, deep sleep, hydration, mood and caffeine.</li>
            <li><b>Environment:</b> work type, work environment, noise level and temperature.</li>
            <li><b>Workload:</b> task complexity and workload score.</li>
        </ul>

        <h3>⚠️ Important note</h3>

        <p>
        The output is a machine-learning estimate for project
        demonstration. It is not a medical assessment or diagnosis.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 7. PREDICTION DASHBOARD
# ============================================================
else:

    if model is None:

        st.error(
            "Model file not found. "
            "Please check deployment/model.pkl."
        )

        st.code(str(MODEL_PATH))
        st.stop()

    st.markdown("## 📊 Prediction workspace")

    st.write(
        "Complete the fields in both sections, "
        "then select **Predict Mental Tiredness**."
    )

    # Top dashboard information cards
    top1, top2, top3 = st.columns(3)

    with top1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-icon">🧠</div>
            <div class="metric-label">PREDICTION TYPE</div>
            <div class="metric-value">Regression</div>
        </div>
        """, unsafe_allow_html=True)

    with top2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-icon">📋</div>
            <div class="metric-label">INPUT GROUPS</div>
            <div class="metric-value">3 categories</div>
        </div>
        """, unsafe_allow_html=True)

    with top3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-icon">⚡</div>
            <div class="metric-label">MODEL OUTPUT</div>
            <div class="metric-value">Score estimate</div>
        </div>
        """, unsafe_allow_html=True)


    # --------------------------------------------------------
    # WORK ACTIVITY
    # --------------------------------------------------------
    st.markdown(
        '<div class="section-heading">💼 Work activity</div>',
        unsafe_allow_html=True
    )

    work_col1, work_col2, work_col3 = st.columns(3)

    with work_col1:

        number_of_decisions_made = st.number_input(
            "Number of Decisions Made",
            min_value=0,
            value=110
        )

        context_switch_count = st.number_input(
            "Context Switch Count",
            min_value=0,
            value=14
        )

        notifications_received = st.number_input(
            "Notifications Received",
            min_value=0,
            value=70
        )

    with work_col2:

        screen_time_min = st.number_input(
            "Screen Time (Minutes)",
            min_value=0.0,
            value=196.5
        )

        deep_work_min = st.number_input(
            "Deep Work (Minutes)",
            min_value=0.0,
            value=65.1
        )

        task_complexity_avg = st.number_input(
            "Average Task Complexity",
            min_value=0.0,
            value=7.0
        )

    with work_col3:

        caffeine_mg = st.number_input(
            "Caffeine (mg)",
            min_value=0.0,
            value=136.1
        )

        break_frequency = st.number_input(
            "Break Frequency",
            min_value=0,
            value=1
        )

        workload_score = st.number_input(
            "Workload Score",
            min_value=0.0,
            value=3.3
        )


    # --------------------------------------------------------
    # LIFESTYLE AND ENVIRONMENT
    # --------------------------------------------------------
    st.markdown(
        '<div class="section-heading">🌱 Lifestyle & environment</div>',
        unsafe_allow_html=True
    )

    life_col1, life_col2, life_col3 = st.columns(3)

    with life_col1:

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=0.0,
            max_value=24.0,
            value=7.84
        )

        deep_sleep_pct = st.number_input(
            "Deep Sleep Percentage",
            min_value=0.0,
            max_value=100.0,
            value=26.75
        )

        hydration_l = st.number_input(
            "Hydration (Litres)",
            min_value=0.0,
            value=2.05
        )

    with life_col2:

        mood = st.selectbox(
            "Mood",
            ["Happy", "Low", "Neutral"]
        )

        work_type = st.selectbox(
            "Work Type",
            ["Remote", "Office", "Manual", "Student"]
        )

        work_environment = st.selectbox(
            "Work Environment",
            ["Moderate Noise", "Noisy", "Quiet"]
        )

    with life_col3:

        noise_level_db = st.number_input(
            "Noise Level (dB)",
            min_value=0.0,
            value=53.8
        )

        temperature_c = st.number_input(
            "Temperature (°C)",
            value=19.8
        )

        st.markdown("""
        <div class="info-card">
            <b>💡 Tip</b>
            <p style="margin-bottom:0">
            Enter values that match the feature ranges and
            categories used when training your model.
            </p>
        </div>
        """, unsafe_allow_html=True)


    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------
    st.markdown("---")
    st.markdown("## 🚀 Generate prediction")

    if st.button(
        "✨ Predict Mental Tiredness",
        use_container_width=True
    ):

        input_data = pd.DataFrame({

            "number_of_decisions_made": [
                number_of_decisions_made
            ],

            "context_switch_count": [
                context_switch_count
            ],

            "notifications_received": [
                notifications_received
            ],

            "screen_time_min": [
                screen_time_min
            ],

            "deep_work_min": [
                deep_work_min
            ],

            "task_complexity_avg": [
                task_complexity_avg
            ],

            "caffeine_mg": [
                caffeine_mg
            ],

            "break_frequency": [
                break_frequency
            ],

            "sleep_hours": [
                sleep_hours
            ],

            "deep_sleep_pct": [
                deep_sleep_pct
            ],

            "hydration_l": [
                hydration_l
            ],

            "mood": [
                mood
            ],

            "work_type": [
                work_type
            ],

            "work_environment": [
                work_environment
            ],

            "noise_level_db": [
                noise_level_db
            ],

            "temperature_c": [
                temperature_c
            ],

            "workload_score": [
                workload_score
            ]
        })

        try:

            prediction = float(
                model.predict(input_data)[0]
            )

            st.markdown(f"""
            <div class="result-panel">
                <div class="result-title">
                    🎯 PREDICTED MENTAL TIREDNESS SCORE
                </div>

                <div class="result-value">
                    {prediction:.2f}
                </div>

                <div class="result-note">
                    Prediction generated successfully
                </div>
            </div>
            """, unsafe_allow_html=True)


            result_col1, result_col2 = st.columns([1, 2])

            with result_col1:

                st.metric(
                    "Predicted score",
                    f"{prediction:.2f}"
                )

            with result_col2:

                st.write("**Visual score indicator**")

                # Assumes the target score is on a 0–100 scale.
                st.progress(
                    min(max(prediction / 100, 0.0), 1.0)
                )

            st.info(
                "This is a machine-learning estimate for "
                "demonstration, not a medical assessment "
                "or diagnosis."
            )

        except Exception as e:

            st.error(f"Prediction error: {e}")


# ============================================================
# 8. FOOTER
# ============================================================
st.markdown("---")

st.markdown(
    '<div class="footer">🧠 MindSense AI | Built with Python, Machine Learning & Streamlit | 2026</div>',
    unsafe_allow_html=True
)
