import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000/predict")

st.set_page_config(page_title="Churn Prediction", page_icon="📊")
st.title("Prédiction de churn bancaire")
st.write("Renseigne les informations du client puis clique sur **Prédire**.")

col1, col2 = st.columns(2)

with col1:
    credit_score = st.number_input("CreditScore", 300, 900, 600)
    gender_label = st.selectbox("Gender", ["Female", "Male"], index=1)
    age = st.number_input("Age", 18, 100, 40)
    tenure = st.number_input("Tenure (années)", 0, 10, 3)
    balance = st.number_input("Balance", 0.0, 300000.0, 60000.0)

with col2:
    num_products = st.number_input("NumOfProducts", 1, 4, 2)
    has_card = st.selectbox("HasCrCard", [0, 1], index=1)
    is_active = st.selectbox("IsActiveMember", [0, 1], index=1)
    salary = st.number_input("EstimatedSalary", 0.0, 300000.0, 50000.0)

if st.button("Prédire"):
    payload = {
        "CreditScore": credit_score,
        "Gender": 0 if gender_label == "Female" else 1,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_card,
        "IsActiveMember": is_active,
        "EstimatedSalary": salary,
    }
    try:
        response = requests.post(API_URL, json=payload, timeout=30)
        if response.status_code == 200:
            st.success("Prédiction reçue")
            st.json(response.json())
        else:
            st.error(f"Erreur {response.status_code}")
            st.code(response.text)
    except requests.exceptions.RequestException as exc:
        st.error(f"Impossible de joindre l'API : {exc}")
