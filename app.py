import joblib
import pandas as pd
import streamlit as st

# Load the saved model once
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")
st.title("Titanic Survival Predictor")

# Inputs
pclass = st.selectbox("Ticket class", [1, 2, 3])
Gender = st.radio("Gender", ["male", "female"])
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare", 0, 500, 30)

# Prediction
if st.button("Predict"):
    try:
        model = load_model()
        row = pd.DataFrame([[pclass, 1 if Gender == "female" else 0, age, fare]],
                           columns=["pclass", "Gender", "age", "fare"])
        chance = model.predict_proba(row)[0][1]
        st.metric("Chance of survival", f"{chance:.0%}")
    except FileNotFoundError:
        st.error("Model file is missing.")
    except Exception:
        st.error("Could not make a prediction. Please check the model file and inputs.")
st.caption("Decision tree trained on Titanic passenger data. For learning only, not advice.")
