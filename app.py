import streamlit as st
import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

st.set_page_config(page_title="Heart Disease Classifier")
st.title("Heart Disease Classifier")
st.write("Enter patient features to predict Heart Disease presence or absence.")

SEX_CODE = {"Female": 0, "Male": 1}
CP_CODE = {"typical angina": 1, "atypical angina": 2, "non-anginal pain": 3, "asymptomatic": 4}
BOOL_CODE = {"False": 0, "True": 1}
EKG_CODE = {"normal": 0, "ST-T wave abnormality": 1, "left ventricular hypertrophy": 2}
SLOPE_CODE = {"upsloping": 1, "flat": 2, "downsloping": 3}
THAL_CODE = {"normal": 3, "fixed defect": 6, "reversable defect": 7}

class HeartFeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, drop_first=True):
        self.drop_first = drop_first
        self.columns_ = None

    def _fe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "id" in df.columns:
            df = df.drop(columns=["id"])
        df = df.fillna(0)
        df = pd.get_dummies(df, drop_first=self.drop_first)
        return df

    def fit(self, X: pd.DataFrame, y=None):
        X_fe = self._fe(X)
        self.columns_ = X_fe.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame):
        X_fe = self._fe(X)
        X_fe = X_fe.reindex(columns=self.columns_, fill_value=0)
        return X_fe

@st.cache_resource
def load_models():
    try:
        gaussian = joblib.load("gaussian_pipeline.pkl")
        bernoulli = joblib.load("bernoulli_pipeline.pkl")
        return gaussian, bernoulli
    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None, None

gaussian_pipe, bernoulli_pipe = load_models()

if gaussian_pipe is not None:
    model_choice = st.selectbox("Model", ["BernoulliNB", "GaussianNB"])

    st.subheader("Patient Features")
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input("Age", 1, 120, 50)
        sex = st.selectbox("Sex", ["Male", "Female"])
        cp = st.selectbox("Chest Pain Type", ["typical angina", "atypical angina", "non-anginal pain", "asymptomatic"])
        bp = st.number_input("BP", 0, 300, 120)
        chol = st.number_input("Cholesterol", 0, 600, 200)
        fbs = st.selectbox("FBS over 120", ["True", "False"])
        ekg = st.selectbox("EKG Results", ["normal", "ST-T wave abnormality", "left ventricular hypertrophy"])

    with col2:
        max_hr = st.number_input("Max HR", 0, 300, 150)
        ex_ang = st.selectbox("Exercise Angina", ["False", "True"])
        st_dep = st.number_input("ST Depression", 0.0, 10.0, 1.0, 0.1)
        slope = st.selectbox("Slope of ST", ["upsloping", "flat", "downsloping"])
        vessels = st.number_input("Number of Vessels Fluro", 0, 3, 0)
        thal = st.selectbox("Thallium", ["normal", "fixed defect", "reversable defect"])

    if st.button("Predict"):
        X = pd.DataFrame([{
            "Age": age,
            "Sex": SEX_CODE[sex],
            "Chest pain type": CP_CODE[cp],
            "BP": bp,
            "Cholesterol": chol,
            "FBS over 120": BOOL_CODE[fbs],
            "EKG results": EKG_CODE[ekg],
            "Max HR": max_hr,
            "Exercise angina": BOOL_CODE[ex_ang],
            "ST depression": st_dep,
            "Slope of ST": SLOPE_CODE[slope],
            "Number of vessels fluro": vessels,
            "Thallium": THAL_CODE[thal]
        }])

        pipe = bernoulli_pipe if model_choice == "BernoulliNB" else gaussian_pipe
        if hasattr(pipe, "predict_proba"):
            p = float(pipe.predict_proba(X)[0][1])
        else:
            pred = int(pipe.predict(X)[0])
            p = 1.0 if pred == 1 else 0.0

        label = "Presence" if p >= 0.5 else "Absence"

        st.divider()
        st.subheader("Prediction")
        if p >= 0.5:
            st.error(f"**{label}**")
        else:
            st.success(f"**{label}**")

        col1, col2 = st.columns(2)
        col1.metric("P(Presence)", f"{p:.6f}")
        col2.metric("P(Presence) %", f"{p*100:.4f}%")
