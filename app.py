import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model.pkl")

# Load dataset to get symptom list
data = pd.read_csv("dataset/model_data.csv")

symptoms = list(data.columns)
symptoms.remove("Disease")

st.title("🩺 AI Medical Diagnosis System")

st.write("Select symptoms and predict disease")

# Symptom selection
selected_symptoms = st.multiselect("Select Symptoms", symptoms)

# Prediction button
if st.button("Predict Disease"):

    # Create input vector
    input_data = [0] * len(symptoms)

    for symptom in selected_symptoms:
        index = symptoms.index(symptom)
        input_data[index] = 1

    prediction = model.predict([input_data])

    st.success(f"Predicted Disease: {prediction[0]}")
