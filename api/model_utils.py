import builtins
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "..", "models") if os.path.exists(os.path.join(BASE_DIR, "..", "models")) else BASE_DIR

xgb_model = joblib.load(os.path.join(MODELS_DIR, "xgb_model.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
kmeans_model = joblib.load(os.path.join(MODELS_DIR, "kmeans_model.pkl"))
cluster_risk_map = joblib.load(os.path.join(MODELS_DIR, "cluster_risk_map.pkl"))

# XGBoost 3.x serialises base_score as '[5E-1]' (bracket notation). SHAP calls
# float() on that string directly, which raises ValueError. The JSON round-trip
# fix doesn't help because XGBoost always re-serialises back to bracket notation
# via save_raw("json") before SHAP reads it. Instead we temporarily replace
# builtins.float with a bracket-safe wrapper just for TreeExplainer creation.
_real_float = builtins.float

def _safe_float(x=0):
    if isinstance(x, str):
        return _real_float(x.strip("[]"))
    return _real_float(x)

builtins.float = _safe_float
try:
    explainer = shap.TreeExplainer(xgb_model.get_booster())
finally:
    builtins.float = _real_float

FEATURE_COLS = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
    'BMI', 'DiabetesPedigreeFunction', 'Age',
    'Insulin_BMI',
    'BMI_Category_Obese', 'BMI_Category_Overweight', 'BMI_Category_Underweight',
    'Glucose_Category_Normal', 'Glucose_Category_Prediabetic',
    'Age_Group_Senior', 'Age_Group_Young'
]


def engineer_features(data: dict) -> pd.DataFrame:
    bmi = data["BMI"]
    glucose = data["Glucose"]
    age = data["Age"]
    insulin = data["Insulin"]

    bmi_cat = (
        "Underweight" if bmi < 18.5 else
        "Normal" if bmi < 25 else
        "Overweight" if bmi < 30 else
        "Obese"
    )
    glucose_cat = (
        "Normal" if glucose < 100 else
        "Prediabetic" if glucose < 126 else
        "Diabetic_Range"
    )
    age_group = (
        "Young" if age < 30 else
        "Middle" if age < 45 else
        "Senior"
    )

    row = {
        "Pregnancies": data["Pregnancies"],
        "Glucose": glucose,
        "BloodPressure": data["BloodPressure"],
        "SkinThickness": data["SkinThickness"],
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": data["DiabetesPedigreeFunction"],
        "Age": age,
        "Insulin_BMI": insulin * bmi,
        "BMI_Category_Obese": int(bmi_cat == "Obese"),
        "BMI_Category_Overweight": int(bmi_cat == "Overweight"),
        "BMI_Category_Underweight": int(bmi_cat == "Underweight"),
        "Glucose_Category_Normal": int(glucose_cat == "Normal"),
        "Glucose_Category_Prediabetic": int(glucose_cat == "Prediabetic"),
        "Age_Group_Senior": int(age_group == "Senior"),
        "Age_Group_Young": int(age_group == "Young"),
    }
    return pd.DataFrame([row], columns=FEATURE_COLS)


def predict_patient(data: dict) -> dict:
    df = engineer_features(data)
    scaled = scaler.transform(df)

    pred = int(xgb_model.predict(scaled)[0])
    proba = float(xgb_model.predict_proba(scaled)[0][pred])

    cluster = int(kmeans_model.predict(scaled)[0])
    risk_segment = cluster_risk_map.get(cluster, f"Cluster {cluster}")

    dmat = xgb.DMatrix(scaled)
    shap_vals = explainer.shap_values(dmat)
    # shap_vals shape: (1, n_features)
    if isinstance(shap_vals, list):
        sv = shap_vals[1][0] if len(shap_vals) > 1 else shap_vals[0][0]
    else:
        sv = np.array(shap_vals)[0]

    feature_impacts = sorted(
        zip(FEATURE_COLS, sv.tolist()),
        key=lambda x: abs(x[1]),
        reverse=True
    )
    top_factors = [
        {"feature": f, "impact": round(v, 4)}
        for f, v in feature_impacts[:4]
    ]

    return {
        "prediction": "Diabetic" if pred == 1 else "Not Diabetic",
        "confidence": round(proba, 3),
        "risk_segment": str(risk_segment),
        "top_factors": top_factors,
    }
