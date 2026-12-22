import streamlit as st
import pandas as pd
from pathlib import Path
from model_utils import load_or_train_model, predict_cost

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "medical_cost_model.joblib"
DATA_PATH = BASE_DIR / "data" / "insurance_sample.csv"

st.set_page_config(page_title="Medical Cost Estimator", page_icon="💙", layout="centered")
st.title("💙 Medical Cost Estimator")
st.write("Estimate an example insurance charge using age, BMI and smoking status.")
st.info("Educational mini-project only. This is not a medical diagnosis, hospital bill, insurance quote, or financial advice. The included dataset is synthetic demo data.")

@st.cache_resource
def get_model():
    return load_or_train_model(DATA_PATH, MODEL_PATH)

try:
    model, metrics = get_model()
except Exception as exc:
    st.error(f"Could not load/train the model: {exc}")
    st.stop()

st.subheader("Enter the details")
with st.form("estimate_form"):
    age = st.number_input("Age (years)", min_value=18, max_value=100, value=30, step=1)
    bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0, step=0.1, format="%.1f")
    smoker = st.selectbox("Smoking status", ["no", "yes"], format_func=lambda x: "Non-smoker" if x == "no" else "Smoker")
    submitted = st.form_submit_button("Estimate cost", type="primary", use_container_width=True)

if submitted:
    estimate = predict_cost(model, age, bmi, smoker)
    st.success("Estimated demo insurance charge")
    st.metric("Predicted amount", f"${estimate:,.2f} USD")
    st.caption("This is a model prediction based on synthetic training examples. Actual charges vary by insurer, location, coverage, and many other factors.")

with st.expander("Model information"):
    st.write("**Algorithm:** Random Forest Regression")
    st.write(f"**Training records:** {metrics['rows']:,}")
    st.write(f"**Test-set MAE:** ${metrics['mae']:,.2f}")
    st.write(f"**Test-set R² score:** {metrics['r2']:.3f}")
    st.write("The model uses only age, BMI and smoking status, matching the project description.")

with st.expander("Preview the dataset"):
    df = pd.read_csv(DATA_PATH)
    st.dataframe(df.head(10), use_container_width=True)
    st.caption(f"Dataset contains {len(df):,} synthetic sample records.")

st.divider()
st.caption("Python • Streamlit • Pandas • Scikit-learn")
