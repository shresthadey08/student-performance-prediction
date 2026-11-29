from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "student_performance_model.pkl"

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Prediction")
st.write("Estimate a student's Performance Index using a trained machine-learning model.")

if not MODEL_PATH.exists():
    st.error("Model file not found. Train the model first using src/train_model.py.")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("prediction_form"):
    hours = st.slider("Hours Studied per day", 0.0, 12.0, 5.0, 0.5)
    previous = st.slider("Previous Scores", 0, 100, 70)
    extra = st.selectbox("Extracurricular Activities", ["Yes", "No"])
    sleep = st.slider("Sleep Hours per day", 0, 12, 7)
    papers = st.slider("Sample Question Papers Practiced", 0, 20, 5)
    submitted = st.form_submit_button("Predict Performance")

if submitted:
    input_df = pd.DataFrame([{
        "Hours Studied": hours,
        "Previous Scores": previous,
        "Extracurricular Activities": extra,
        "Sleep Hours": sleep,
        "Sample Question Papers Practiced": papers,
    }])
    prediction = float(model.predict(input_df)[0])
    st.success(f"Predicted Performance Index: **{prediction:.2f}**")
    st.caption("This is a model estimate, not an official grade or guarantee.")
