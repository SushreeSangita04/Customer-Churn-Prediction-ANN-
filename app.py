import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
model = tf.keras.models.load_model("churn_ann_model.h5")

scaler = joblib.load("scaler.pkl")

st.title("Customer Churn Prediction (ANN)")

inputs = []
feature_names = [
    "tenure","MonthlyCharges","TotalCharges",
    # add your remaining 17 feature names here
]

for name in feature_names:
    val = st.number_input(name)
    inputs.append(val)

if st.button("Predict"):
    X = np.array([inputs])
    X = scaler.transform(X)
    pred = model.predict(X)[0][0]

    if pred > 0.5:
        st.error(f"Churn (Probability: {pred:.2f})")
    else:
        st.success(f"Not Churn (Probability: {pred:.2f})")
