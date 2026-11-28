import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import zipfile

from io import BytesIO
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import brier_score_loss, log_loss, accuracy_score

st.set_page_config(page_title="Probability Scoring Dashboard", page_icon="📊", layout="wide")

st.title("📊 Calibrated Probability Scoring Model")
st.write("Compare classification models and explore calibrated probability predictions.")

# Load saved models from ZIP
@st.cache_resource
def load_models():
    with zipfile.ZipFile("project_models.zip", "r") as z:
        models = {}
        for name in ["logistic_model", "random_forest", "platt_model", "isotonic_model"]:
            with z.open(name + ".pkl") as f:
                models[name] = joblib.load(BytesIO(f.read()))

        comparison = pd.read_csv(z.open("model_comparison.csv"))

    return models, comparison

models, comparison = load_models()

# Recreate the original test dataset for evaluation
X, y = make_classification(
    n_samples=10000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.7, 0.3],
    random_state=42
)

X = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(1, 11)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Generate probabilities
probabilities = {
    "Logistic Regression": models["logistic_model"].predict_proba(X_test)[:, 1],
    "Random Forest": models["random_forest"].predict_proba(X_test)[:, 1],
    "Platt Scaling": models["platt_model"].predict_proba(X_test)[:, 1],
    "Isotonic Regression": models["isotonic_model"].predict_proba(X_test)[:, 1]
}

st.subheader("Model Performance Overview")

col1, col2, col3 = st.columns(3)
col1.metric("Test Samples", "2,000")
col2.metric("Classification Models", "2")
col3.metric("Calibration Methods", "2")

st.subheader("Model Comparison")
st.dataframe(comparison.round(4), use_container_width=True)

st.subheader("Interactive Probability Prediction")
st.write("Enter values for the ten input features.")

with st.form("prediction_form"):
    values = []
    cols = st.columns(2)

    for i in range(10):
        with cols[i % 2]:
            values.append(
                st.number_input(
                    f"Feature {i+1}",
                    value=0.0,
                    step=0.1,
                    key=f"feature_{i}"
                )
            )

    submitted = st.form_submit_button("Predict Probability")

if submitted:
    sample = pd.DataFrame(
        [values],
        columns=[f"feature_{i}" for i in range(1, 11)]
    )

    st.subheader("Predicted Probabilities")

    for name, model_key in [
        ("Logistic Regression", "logistic_model"),
        ("Random Forest", "random_forest"),
        ("Platt Scaling", "platt_model"),
        ("Isotonic Regression", "isotonic_model")
    ]:
        probability = models[model_key].predict_proba(sample)[0][1]
        st.write(f"**{name}: {probability:.2%}**")
        st.progress(float(probability))

# Reliability diagram
st.subheader("Reliability Diagram")

fig, ax = plt.subplots(figsize=(9, 6))

for name, probs in probabilities.items():
    CalibrationDisplay.from_predictions(
        y_test,
        probs,
        n_bins=10,
        name=name,
        ax=ax
    )

ax.set_title("Uncalibrated vs Calibrated Probabilities")
ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Fraction of Positive Outcomes")
plt.tight_layout()
st.pyplot(fig)

# ECE calculation
def calculate_ece(y_true, probs, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0

    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs < edges[i + 1])

        if i == n_bins - 1:
            mask = (probs >= edges[i]) & (probs <= edges[i + 1])

        if np.any(mask):
            ece += np.mean(mask) * abs(
                np.mean(y_true[mask]) - np.mean(probs[mask])
            )

    return ece

st.subheader("Calibration Metrics")

metrics = []

for name, probs in probabilities.items():
    metrics.append({
        "Model": name,
        "Brier Score": brier_score_loss(y_test, probs),
        "Log Loss": log_loss(y_test, probs),
        "ECE": calculate_ece(y_test, probs)
    })

st.dataframe(pd.DataFrame(metrics).round(4), use_container_width=True)

# Probability distribution
st.subheader("Probability Distribution Comparison")

fig2, ax2 = plt.subplots(figsize=(10, 5))

for name, probs in probabilities.items():
    ax2.hist(probs, bins=20, alpha=0.4, label=name)

ax2.set_xlabel("Predicted Probability")
ax2.set_ylabel("Frequency")
ax2.set_title("Comparison of Predicted Probabilities")
ax2.legend()
plt.tight_layout()
st.pyplot(fig2)

st.subheader("Project Conclusion")
st.write("""
Probability calibration helps make model predictions more meaningful.
Platt Scaling and Isotonic Regression adjust predicted probabilities
so that they better reflect observed outcome frequencies.

Lower Brier Score, Log Loss and ECE generally indicate better
probability estimation and calibration.
""")

st.caption("Developed using Logistic Regression, Random Forest, Platt Scaling and Isotonic Regression.")
