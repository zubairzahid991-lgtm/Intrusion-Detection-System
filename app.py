import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Sentinel | NSL-KDD Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = "NSL_KDD_SMOTE_Model.joblib"

# ============================================================
# MODERN CYBERSECURITY THEME
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #07111f;
        --panel: #0d1b2d;
        --panel2: #10233a;
        --line: rgba(91, 173, 255, .18);
        --cyan: #35d7ff;
        --blue: #3988ff;
        --muted: #91a8c2;
        --white: #edf6ff;
        --green: #36e6a0;
        --red: #ff647c;
        --purple: #a78bfa;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
          radial-gradient(ellipse at 12% 0%, rgba(24, 104, 190, .19), transparent 34%),
          radial-gradient(ellipse at 90% 12%, rgba(73, 48, 160, .14), transparent 28%),
          var(--bg);
        color: var(--white);
    }

    [data-testid="stHeader"] {
        background: rgba(7, 17, 31, .72);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0b1a2d 0%, #081321 100%);
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] * {
        color: #dcecff;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: var(--white) !important;
        letter-spacing: -.4px;
    }

    p, label, .stMarkdown {
        color: #c4d5e8;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 27px 30px;
        border: 1px solid rgba(53, 215, 255, .35);
        border-radius: 22px;
        background:
          radial-gradient(circle at 88% 50%, rgba(29, 154, 255, .23), transparent 25%),
          linear-gradient(115deg, rgba(13, 48, 83, .98), rgba(10, 25, 48, .96) 60%, rgba(31, 28, 76, .94));
        box-shadow: 0 16px 50px rgba(0, 0, 0, .22);
        margin: 8px 0 22px 0;
    }

    .hero-kicker {
        color: var(--cyan);
        text-transform: uppercase;
        letter-spacing: 2px;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .hero h1 {
        font-size: clamp(26px, 3vw, 40px);
        margin: 0 0 8px 0;
        line-height: 1.15;
    }

    .hero p {
        color: #b8cde4;
        margin: 0;
        font-size: 14px;
    }

    .hero-shield {
        font-size: 76px;
        text-align: center;
        filter: drop-shadow(0 0 20px rgba(53, 215, 255, .55));
    }

    .eyebrow {
        color: var(--cyan);
        text-transform: uppercase;
        letter-spacing: 1.7px;
        font-size: 11px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        color: #eff7ff;
        font-size: 19px;
        font-weight: 700;
        margin: 15px 0 13px 0;
    }

    .metric-card {
        min-height: 116px;
        padding: 17px 18px;
        border: 1px solid var(--line);
        border-radius: 17px;
        background: linear-gradient(145deg, rgba(17, 39, 64, .96), rgba(10, 25, 43, .96));
        box-shadow: 0 8px 25px rgba(0, 0, 0, .13);
    }

    .metric-label {
        color: #9eb4cd;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 9px;
    }

    .metric-value {
        color: #f3f8ff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 27px;
        font-weight: 700;
    }

    .metric-note {
        color: #7892ad;
        font-size: 11px;
        margin-top: 4px;
    }

    .panel {
        padding: 19px 20px;
        border: 1px solid var(--line);
        border-radius: 18px;
        background: linear-gradient(145deg, rgba(15, 34, 56, .97), rgba(9, 23, 40, .97));
        box-shadow: 0 10px 30px rgba(0, 0, 0, .14);
        margin-bottom: 15px;
    }

    .result-safe {
        padding: 22px;
        border: 1px solid rgba(54, 230, 160, .42);
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(8, 75, 62, .42), rgba(10, 35, 43, .8));
    }

    .result-danger {
        padding: 22px;
        border: 1px solid rgba(255, 100, 124, .5);
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(100, 24, 48, .43), rgba(37, 20, 39, .8));
    }

    .result-unknown {
        padding: 22px;
        border: 1px solid rgba(167, 139, 250, .4);
        border-radius: 16px;
        background: rgba(48, 37, 82, .35);
    }

    .result-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 22px;
        font-weight: 700;
        margin-bottom: 7px;
    }

    .result-sub {
        color: #b4c7dc;
        font-size: 13px;
    }

    div.stButton > button, div.stDownloadButton > button {
        width: 100%;
        border: 0;
        border-radius: 11px;
        color: white;
        font-weight: 700;
        min-height: 44px;
        background: linear-gradient(100deg, #087fce, #2868e8 58%, #7951dc);
        box-shadow: 0 7px 22px rgba(35, 119, 226, .22);
    }

    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border: 1px solid rgba(53, 215, 255, .7);
        color: white;
        filter: brightness(1.12);
    }

    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"],
    .stFileUploader section {
        background: #10243c !important;
        border-color: #294664 !important;
        color: #edf6ff !important;
        border-radius: 10px !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }

    .sidebar-brand {
        text-align: center;
        padding: 8px 0 18px 0;
    }

    .sidebar-brand .shield {
        font-size: 48px;
        filter: drop-shadow(0 0 13px rgba(53, 215, 255, .55));
    }

    .sidebar-brand .name {
        font-family: 'Space Grotesk', sans-serif;
        color: #f0f7ff;
        font-size: 20px;
        font-weight: 700;
    }

    .sidebar-brand .desc {
        color: #8ea8c5;
        font-size: 11px;
        letter-spacing: 1px;
    }

    .status-pill {
        display: inline-block;
        padding: 6px 11px;
        border: 1px solid rgba(54, 230, 160, .35);
        border-radius: 30px;
        color: #65f0b7;
        background: rgba(54, 230, 160, .08);
        font-size: 11px;
        font-weight: 700;
    }

    .footer {
        text-align: center;
        color: #627d99;
        font-size: 11px;
        border-top: 1px solid var(--line);
        padding-top: 17px;
        margin-top: 28px;
    }

    #MainMenu, footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model(path):
    return joblib.load(path)


if not os.path.isfile(MODEL_PATH):
    st.error(
        f"Model file not found: `{MODEL_PATH}`. "
        "Upload the model file to the same GitHub repository as app.py."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.info(
        "Check that the scikit-learn version in requirements.txt "
        "matches the version used when this model was trained."
    )
    st.stop()

feature_names = getattr(model, "feature_names_in_", None)
expected_features = getattr(model, "n_features_in_", None)
model_classes = getattr(model, "classes_", None)

# ============================================================
# SESSION STATE
# ============================================================
if "history" not in st.session_state:
    st.session_state.history = []

# ============================================================
# PREDICTION HELPERS
# ============================================================
def classify_label(label):
    """Interpret common NSL-KDD labels without changing model output."""
    value = str(label).strip().lower()
    normal_names = {"normal", "normal.", "benign", "0", "0.0"}
    attack_names = {"attack", "anomaly", "intrusion", "malicious", "1", "1.0"}

    if value in normal_names:
        return "Normal"
    if value in attack_names:
        return "Attack"

    # NSL-KDD attack names are not always literally called 'attack'.
    if value not in {"normal", "normal.", "benign"}:
        return "Attack"
    return "Normal"


def get_attack_probability(probabilities):
    """Return attack probability only when class mapping is identifiable."""
    if probabilities is None or model_classes is None:
        return None

    labels = [str(x).strip().lower() for x in model_classes]

    normal_indices = [
        i for i, label in enumerate(labels)
        if label in {"normal", "normal.", "benign"}
    ]
    if normal_indices:
        return float(1.0 - probabilities[normal_indices[0]])

    # Common binary convention: 0 = normal, 1 = attack.
    # Confirm this convention against the training notebook.
    if len(labels) == 2 and set(labels) == {"0", "1"}:
        attack_index = labels.index("1")
        return float(probabilities[attack_index])

    # If model uses named NSL-KDD attack categories, all non-normal
    # class probabilities are attack probabilities.
    if any(label in {"normal", "normal.", "benign"} for label in labels):
        return float(sum(
            probabilities[i] for i, label in enumerate(labels)
            if label not in {"normal", "normal.", "benign"}
        ))

    return None


def run_predictions(frame):
    predictions = model.predict(frame)
    try:
        probability_matrix = model.predict_proba(frame)
    except (AttributeError, NotImplementedError):
        probability_matrix = None

    rows = []
    for index, raw_prediction in enumerate(predictions):
        label = str(raw_prediction)
        status = classify_label(raw_prediction)
        risk = None

        if probability_matrix is not None:
            risk = get_attack_probability(probability_matrix[index])

        # For named multi-class labels, infer attack probability as
        # 1 - P(normal), if a normal class exists.
        rows.append({
            "Prediction": label,
            "Status": status,
            "Attack Risk (%)": round(risk * 100, 2) if risk is not None else None,
        })

    return pd.DataFrame(rows)


def add_to_history(result, source):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for _, row in result.iterrows():
        st.session_state.history.insert(0, {
            "Time": now,
            "Source": source,
            "Prediction": row["Prediction"],
            "Status": row["Status"],
            "Attack Risk (%)": row["Attack Risk (%)"],
        })
    st.session_state.history = st.session_state.history[:100]


def show_result(result):
    row = result.iloc[0]
    status = row["Status"]
    risk = row["Attack Risk (%)"]

    if status == "Normal":
        st.markdown(
            f"""
            <div class="result-safe">
              <div class="eyebrow">Threat assessment · Safe</div>
              <div class="result-title">🟢 Normal Network Traffic</div>
              <div class="result-sub">Model prediction: {row['Prediction']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif status == "Attack":
        st.markdown(
            f"""
            <div class="result-danger">
              <div class="eyebrow">Threat assessment · Alert</div>
              <div class="result-title">🚨 Potential Intrusion Detected</div>
              <div class="result-sub">Model prediction: {row['Prediction']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="result-unknown">
              <div class="eyebrow">Model output</div>
              <div class="result-title">Prediction: {row['Prediction']}</div>
              <div class="result-sub">Check the training label mapping to interpret this output.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if pd.notna(risk):
        st.metric("Estimated attack probability", f"{risk:.2f}%")
    else:
        st.caption(
            "Attack probability is unavailable or the model's class mapping "
            "could not be identified. The predicted class is shown above."
        )


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <div class="shield">🛡️</div>
          <div class="name">SENTINEL</div>
          <div class="desc">NSL-KDD THREAT MONITOR</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Single Analysis", "Batch Analysis", "Model Details"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown(
        '<span class="status-pill">● MODEL LOADED</span>',
        unsafe_allow_html=True,
    )
    st.caption(f"Engine: {type(model).__name__}")
    st.caption("Detect  ·  Prevent  ·  Secure")

# ============================================================
# HEADER / HERO
# ============================================================
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">NETWORK DEFENSE PLATFORM</div>
      <h1>Intrusion Detection System</h1>
      <p>Intelligent network traffic classification powered by your NSL-KDD trained model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# OVERVIEW
# ============================================================
if page == "Overview":
    st.markdown('<div class="section-title">Security Overview</div>', unsafe_allow_html=True)

    history = pd.DataFrame(st.session_state.history)
    total = len(history)
    attacks = int((history["Status"] == "Attack").sum()) if total else 0
    normal = int((history["Status"] == "Normal").sum()) if total else 0
    features_count = expected_features if expected_features is not None else "Unknown"

    m1, m2, m3, m4 = st.columns(4)
    cards = [
        ("ANALYSES THIS SESSION", str(total), "Predictions made in this session"),
        ("ATTACKS FLAGGED", str(attacks), "Predicted attack records"),
        ("NORMAL RECORDS", str(normal), "Predicted normal records"),
        ("MODEL FEATURES", str(features_count), "Expected input columns"),
    ]
    for col, (label, value, note) in zip([m1, m2, m3, m4], cards):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                  <div class="metric-label">{label}</div>
                  <div class="metric-value">{value}</div>
                  <div class="metric-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    left, right = st.columns([1.05, 1.45], gap="large")
    with left:
        st.markdown('<div class="section-title">Detection Snapshot</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        if total:
            chart_data = pd.DataFrame({
                "Traffic": ["Normal", "Attack"],
                "Records": [normal, attacks],
            }).set_index("Traffic")
            st.bar_chart(chart_data, color="#35d7ff")
        else:
            st.info("No predictions yet. Run a single or batch analysis to populate this panel.")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-title">Recent Activity</div>', unsafe_allow_html=True)
        if total:
            st.dataframe(history.head(8), use_container_width=True, hide_index=True)
        else:
            st.markdown(
                '<div class="panel"><p style="color:#91a8c2">Your recent prediction activity will appear here.</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-title">Quick Start</div>', unsafe_allow_html=True)
    q1, q2 = st.columns(2)
    with q1:
        st.markdown('<div class="panel"><b>⚡ Single Analysis</b><br><span style="color:#91a8c2">Inspect one network connection by entering its feature values.</span></div>', unsafe_allow_html=True)
    with q2:
        st.markdown('<div class="panel"><b>▤ Batch Analysis</b><br><span style="color:#91a8c2">Upload a CSV file to classify multiple network records.</span></div>', unsafe_allow_html=True)

# ============================================================
# SINGLE ANALYSIS
# ============================================================
elif page == "Single Analysis":
    st.markdown('<div class="section-title">Single Traffic Inspection</div>', unsafe_allow_html=True)

    if feature_names is None:
        st.warning(
            "This model does not expose feature_names_in_. "
            "Use Batch Analysis with a CSV containing the exact training columns. "
            "For a manual form, provide the ordered feature list from your training notebook."
        )
    else:
        feature_list = list(feature_names)
        st.markdown(
            '<div class="panel"><div class="eyebrow">INPUT CONFIGURATION</div>'
            '<p>Enter values for the model features. Use the same encoding and scaling used during training.</p></div>',
            unsafe_allow_html=True,
        )

        categorical_options = {
            "protocol_type": ["tcp", "udp", "icmp"],
            "service": ["http", "ftp", "ftp_data", "smtp", "ssh", "telnet", "private", "domain_u", "other"],
            "flag": ["SF", "S0", "REJ", "RSTR", "RSTO", "SH", "S1", "S2", "S3", "OTH"],
        }

        with st.form("single_prediction_form"):
            input_values = {}
            columns = st.columns(2)
            for i, feature in enumerate(feature_list):
                name = str(feature)
                key = name.strip().lower()
                with columns[i % 2]:
                    if key in categorical_options:
                        input_values[name] = st.selectbox(
                            name,
                            categorical_options[key],
                            key=f"single_{i}",
                        )
                    else:
                        input_values[name] = st.number_input(
                            name,
                            value=0.0,
                            format="%.6f",
                            key=f"single_{i}",
                        )

            submitted = st.form_submit_button("🔍  ANALYZE NETWORK TRAFFIC")

        if submitted:
            try:
                input_frame = pd.DataFrame([input_values], columns=feature_list)
                result = run_predictions(input_frame)
                add_to_history(result, "Single")
                st.markdown('<div class="section-title">Threat Assessment</div>', unsafe_allow_html=True)
                show_result(result)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.info(
                    "Confirm that all values use the same feature order, categorical encoding, "
                    "and preprocessing as the model's training data."
                )

# ============================================================
# BATCH ANALYSIS
# ============================================================
elif page == "Batch Analysis":
    st.markdown('<div class="section-title">Batch Traffic Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel"><div class="eyebrow">BULK SCAN</div>'
        '<p>Upload a CSV containing the model input features. Do not include the target/label column unless it was part of training.</p></div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Choose a network traffic CSV file", type=["csv"])

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            st.caption(f"Uploaded dataset · {data.shape[0]} rows × {data.shape[1]} columns")
            st.dataframe(data.head(10), use_container_width=True)

            prepared = data.copy()
            if feature_names is not None:
                required = list(feature_names)
                missing = [col for col in required if col not in prepared.columns]
                if missing:
                    st.error(f"Missing model input columns: {missing}")
                    st.stop()
                prepared = prepared[required]
            elif expected_features is not None:
                if prepared.shape[1] != expected_features:
                    st.error(
                        f"The model expects {expected_features} columns, "
                        f"but the CSV has {prepared.shape[1]}."
                    )
                    st.stop()
                st.warning(
                    "Feature names are unavailable. Columns will be passed in their current CSV order. "
                    "Confirm this order matches training."
                )

            if st.button("🚀  RUN BATCH DETECTION"):
                output = run_predictions(prepared)
                add_to_history(output, "Batch")
                combined = pd.concat(
                    [data.reset_index(drop=True), output.reset_index(drop=True)],
                    axis=1,
                )

                st.markdown('<div class="section-title">Scan Results</div>', unsafe_allow_html=True)
                total_rows = len(output)
                attack_rows = int((output["Status"] == "Attack").sum())
                normal_rows = int((output["Status"] == "Normal").sum())

                a, b, c = st.columns(3)
                a.metric("Records Scanned", total_rows)
                b.metric("Potential Attacks", attack_rows)
                c.metric("Normal Records", normal_rows)

                st.dataframe(combined, use_container_width=True, hide_index=True)

                csv_bytes = combined.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️  DOWNLOAD ANALYSIS REPORT",
                    data=csv_bytes,
                    file_name="nsl_kdd_intrusion_results.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not process this CSV: {exc}")

# ============================================================
# MODEL DETAILS
# ============================================================
elif page == "Model Details":
    st.markdown('<div class="section-title">Model & Runtime Details</div>', unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**MODEL FILE**")
        st.code(MODEL_PATH)
        st.markdown("**ESTIMATOR**")
        st.write(type(model).__name__)
        st.markdown("**EXPECTED FEATURES**")
        st.write(expected_features if expected_features is not None else "Not exposed by model")
        st.markdown("</div>", unsafe_allow_html=True)

    with b:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("**MODEL CLASSES**")
        st.write(list(model_classes) if model_classes is not None else "Not exposed by model")
        st.markdown("**FEATURE NAMES**")
        if feature_names is not None:
            st.write(list(feature_names))
        else:
            st.write("Not exposed by model")
        st.markdown("</div>", unsafe_allow_html=True)

    st.warning(
        "A model file does not necessarily contain the original preprocessing steps. "
        "If encoding, scaling, or feature selection was performed separately during training, "
        "the same steps must also be applied before prediction."
    )
    st.caption(
        "For reliable risk percentages, verify the class-to-label mapping in the training notebook. "
        "This app does not claim a model accuracy score unless that metric is measured and supplied."
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown(
    """
    <div class="footer">
      🛡️ SENTINEL · NSL-KDD INTRUSION DETECTION SYSTEM<br>
      Detect · Prevent · Secure &nbsp; | &nbsp; Machine Learning Security Project
    </div>
    """,
    unsafe_allow_html=True,
)
