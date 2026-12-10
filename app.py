import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "titanic_model.pkl"
FEATURES_PATH = BASE_DIR / "model_features.pkl"

st.set_page_config(page_title="Titanic Predictor", page_icon="🚢", layout="centered")
st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to estimate the passenger's chance of survival.")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. Open the project folder in VS Code, run "
            "`python train_model.py`, then restart Streamlit."
        )
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    if not hasattr(model, "coef_") or not hasattr(model, "classes_"):
        raise ValueError(
            "The saved model is not fitted. Run `python train_model.py` to create a fresh model."
        )
    if list(getattr(model, "feature_names_in_", features)) != list(features):
        raise ValueError("Saved model and feature list do not match. Run `python train_model.py` again.")
    return model, features

try:
    model, model_features = load_model()
except Exception as exc:
    st.error(f"Model loading error: {exc}")
    st.stop()

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["male", "female"])
    age = st.slider("Age", 0.0, 80.0, 28.0, 0.5)
    embarked = st.selectbox("Embarkation Port", ["Southampton", "Cherbourg", "Queenstown"])
with col2:
    fare = st.number_input("Fare Paid ($)", min_value=0.0, value=15.0, step=1.0)
    sibsp = st.number_input("Siblings / Spouses aboard", min_value=0, max_value=10, value=0, step=1)
    parch = st.number_input("Parents / Children aboard", min_value=0, max_value=10, value=0, step=1)

if st.button("Predict Survival", type="primary"):
    is_male = int(sex == "male")
    is_alone = int(sibsp == 0 and parch == 0)
    is_adult = int(age >= 16)
    input_data = {
        "pclass": pclass,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "adult_male": int(is_male and is_adult),
        "alone": is_alone,
        "sex_male": is_male,
        "embarked_Q": int(embarked == "Queenstown"),
        "embarked_S": int(embarked == "Southampton"),
        "who_man": int(sex == "male" and is_adult),
        "who_woman": int(sex == "female" and is_adult),
    }
    try:
        input_df = pd.DataFrame([[input_data[name] for name in model_features]], columns=model_features)
        prediction = int(model.predict(input_df)[0])
        probabilities = model.predict_proba(input_df)[0]
        class_index = list(model.classes_).index(1)
        survival_probability = float(probabilities[class_index])
        st.divider()
        if prediction == 1:
            st.success(f"🎉 Predicted to survive — estimated chance: {survival_probability:.1%}")
        else:
            st.error(f"Predicted not to survive — estimated survival chance: {survival_probability:.1%}")
        st.progress(survival_probability)
        st.write(f"**Estimated survival probability:** {survival_probability:.1%}")
        st.caption("This is a statistical estimate from the training dataset, not a guarantee.")
    except Exception as exc:
        st.error(f"Prediction error: {exc}")
