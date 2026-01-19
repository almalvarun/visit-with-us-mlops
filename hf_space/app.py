import streamlit as st
import pickle
import pandas as pd

model = pickle.load(open("best_model.pkl", "rb"))

st.title("Wellness Tourism Package Purchase Prediction")

input_data = {}
for col in model.feature_names_in_:
    input_data[col] = st.text_input(col)

if st.button("Predict"):
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    st.success(f"Prediction: {prediction}")
    st.info(f"Purchase Probability: {round(probability, 2)}")
