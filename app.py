"""Team 62 exam app. Inference only, using the Week 4 pipeline."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Heart disease classification · Team 62", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "week4.joblib")


@st.cache_data
def load_examples():
    data = json.loads((ROOT / "src/cleveland-model.json").read_text())
    return {row["id"]: row for row in data["cases"]}, data["bounds"]


def prepare(rows):
    frame = pd.DataFrame(rows)
    frame["ca_thal_missing"] = frame[["ca", "thal"]].isna().any(axis=1).astype(int)
    for key in ["chol", "oldpeak"]:
        frame[key + "_log1p"] = np.log1p(frame.pop(key))
    return frame


model = load_model()
examples, bounds = load_examples()
st.title("Heart disease classification")
st.write("Logistic regression uses 13 measurements to predict the recorded Cleveland "
         "class. Class 0 means no diagnosed heart disease in the record, while "
         "classes 1–4 represent disease categories.")
st.caption("RetakeRunners · Team 62 · Week 4 model · For education only. Do not use for diagnosis.")

numeric = {
    "age": "Age (years)", "thalach": "Peak heart rate (bpm)",
    "trestbps": "Resting blood pressure (mmHg)", "chol": "Cholesterol (mg/dL)",
    "oldpeak": "ST depression", "ca": "Major vessels",
}
binary = {0: "No", 1: "Yes"}
categories = {
    "sex": ("Sex", {0: "Female", 1: "Male"}),
    "cp": ("Chest pain type", {1: "Typical angina", 2: "Atypical angina",
                               3: "Non-anginal pain", 4: "Asymptomatic"}),
    "fbs": ("Fasting blood glucose > 120 mg/dL", binary),
    "restecg": ("Resting ECG", {0: "Normal", 1: "ST–T changes", 2: "Left ventricular hypertrophy"}),
    "exang": ("Exercise-induced angina", binary),
    "slope": ("Peak exercise ST slope", {1: "Upsloping", 2: "Flat", 3: "Downsloping"}),
    "thal": ("Thallium test", {3: "Normal", 6: "Fixed defect", 7: "Reversible defect", -1: "Missing"}),
}


def reset():
    row = examples[st.session_state.record]["x"]
    for key, value in row.items():
        if value is None:
            value = -1 if key == "thal" else 0
        st.session_state[key] = float(value) if key == "oldpeak" else int(value)
    st.session_state.missing_ca = row["ca"] is None
    st.session_state.pop("submitted", None)


if "record" not in st.session_state:
    st.session_state.record = 57
    reset()

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Patient measurements")
    st.selectbox("Start with a test record", sorted(examples), key="record",
                 format_func=lambda i: f"Record #{i}", on_change=reset)
    st.button("Reset inputs", on_click=reset)
    x = {}
    for i, (key, label) in enumerate(numeric.items()):
        if i % 2 == 0:
            pair = st.columns(2)
        cast = float if key == "oldpeak" else int
        lo, hi = map(cast, bounds[key])
        x[key] = pair[i % 2].slider(label, lo, hi, step=0.1 if cast is float else 1,
                                    key=key, disabled=key == "ca" and st.session_state.missing_ca)
    if st.checkbox("Vessel count is missing", key="missing_ca"):
        x["ca"] = np.nan
    for i, (key, (label, options)) in enumerate(categories.items()):
        if i % 2 == 0:
            pair = st.columns(2)
        choice = pair[i % 2].selectbox(label, list(options), format_func=options.get, key=key)
        x[key] = np.nan if choice == -1 else choice
    if st.button("Predict", type="primary", width="stretch"):
        st.session_state.submitted = True

with right:
    st.subheader("Prediction")
    if st.session_state.get("submitted"):
        base = examples[st.session_state.record]
        frame = prepare([x, base["x"]])
        current, original = model.predict_proba(frame)
        winner = int(current.argmax())
        st.success(f"Predicted class {winner} · {current[winner]:.1%} model probability")
        if frame.iloc[0].equals(frame.iloc[1]):
            st.write(f"Recorded class for #{base['id']} · **{base['actual']}**")
        st.caption("The result updates as you move the sliders. Changes are relative to the selected record.")
        for i, prob in enumerate(current):
            st.progress(float(prob), text=f"Class {i} · {prob:.1%} ({100*(prob-original[i]):+.1f} pp)")
        if frame.isna().any().any():
            st.caption("Missing values use the training mode and activate a missing-value indicator.")
        st.subheader("Why the prediction changed")
        old = int(original.argmax())
        other = old if winner != old else int(current.argsort()[-2])
        st.write(f"Positive changes favor class {winner} over class {other}. "
                 f"Negative changes favor class {other}.")
        features = model[0].transform(frame)
        weights = model[-1].coef_[winner] - model[-1].coef_[other]
        changes = (features[0] - features[1]) * weights
        labels = {**numeric, **{k: v[0] for k, v in categories.items()},
                  "ca_thal_missing": "Missing-value indicator"}
        effects = {}
        for name, delta in zip(model[0].get_feature_names_out(), changes):
            feature = name.split("__")[-1]
            key = feature if feature in labels else feature.split("_")[0]
            effects[key] = effects.get(key, 0) + delta
        for key, delta in sorted(effects.items(), key=lambda pair: -abs(pair[1])):
            if delta:
                st.write(f"{labels[key]} · **{delta:+.4f}**")
        if not any(effects.values()):
            st.caption("Change an input to see its effect on the score difference.")
        else:
            st.caption("Values are changes in the difference between two scores before softmax. "
                       "They explain the model, not medical causes.")
    else:
        st.info("Choose a record or adjust the measurements, then click Predict.")
    st.divider()
    st.subheader("Test results")
    st.write("37 of 61 correct · 60.7% accuracy · 0.357 macro F1")
    st.write("The model identified 29 of 33 class 0 records but missed all three class 4 records.")
    st.caption("UCI Cleveland · 242 training records · 61 test records · Stratified split with seed 42")
    st.link_button("UCI Heart Disease dataset", "https://archive.ics.uci.edu/dataset/45/heart+disease")
