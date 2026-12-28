from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "NSL_KDD_SMOTE_Model.joblib"

st.title("NSL-KDD Intrusion Detection")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as e:
    st.exception(e)
    st.stop()

cols = list(model.feature_names_in_)
text_cols = ["protocol_type", "service", "flag"]
encoder = model.named_steps["preprocessor"].named_transformers_["cat"]
choices = {c: list(v) for c, v in zip(text_cols, encoder.categories_)}

tab1, tab2 = st.tabs(["Single record", "CSV file"])

with tab1:
    row = {}
    for c in cols:
        if c in text_cols:
            row[c] = st.selectbox(c, choices[c])
        else:
            row[c] = st.number_input(c, min_value=0.0, value=0.0)
    if st.button("Predict"):
        st.success(f"Prediction: {model.predict(pd.DataFrame([row]))[0]}")

with tab2:
    file = st.file_uploader("CSV with column names in the first row", type="csv")
    if file:
        df = pd.read_csv(file)
        missing = [c for c in cols if c not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            df["prediction"] = model.predict(df[cols])
            st.dataframe(df)
            st.download_button("Download results", df.to_csv(index=False), "predictions.csv")
