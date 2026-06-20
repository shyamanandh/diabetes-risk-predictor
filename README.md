# 🩺 Diabetes Risk Predictor

An end-to-end ML system that predicts a patient's diabetes risk from clinical features, explains predictions using SHAP, and segments patients by risk profile using K-Means clustering — built as part of the **Predigle × EsperHealth Patient Risk Intelligence** internship.

## Why Recall > Accuracy for Diabetes Screening

In medical screening, a **false negative** (predicting "Not Diabetic" when the patient is actually diabetic) is far more costly than a false positive. A missed diagnosis means a patient goes untreated, risking blindness, kidney failure, and amputation. Therefore, **recall (sensitivity)** is the primary metric — we tune the model to catch as many true positives as possible, even at the cost of some extra false alarms that a doctor can rule out with a follow-up test.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Model | XGBoost (sklearn wrapper) |
| Explainability | SHAP TreeExplainer |
| Patient Segmentation | K-Means (n=3 clusters) |
| Experiment Tracking | MLflow |
| API | FastAPI + Uvicorn |
| Containerisation | Docker |
| Frontend | Vanilla HTML/CSS/JS |
| Deployment | Render.com (Docker) |

---

## Project Structure

```
medico/
├── notebooks/
│   └── diabetes_risk_predictor.ipynb   # Full EDA + ML pipeline
├── models/
│   ├── xgb_model.pkl
│   ├── scaler.pkl
│   ├── kmeans_model.pkl
│   └── cluster_risk_map.pkl
├── api/
│   ├── main.py          # FastAPI app
│   ├── schemas.py       # Pydantic models
│   ├── model_utils.py   # Feature engineering + prediction
│   └── requirements.txt
├── frontend/
│   └── index.html       # Dark-theme SPA
├── data/
│   └── diabetes_dataset.csv
├── Dockerfile
├── render.yaml
└── .gitignore
```

---

## How to Run Locally

### 1. Notebook (EDA + Training)
```bash
cd notebooks
jupyter notebook diabetes_risk_predictor.ipynb
```

### 2. API (FastAPI)
```bash
pip install -r api/requirements.txt
uvicorn api.main:app --reload --port 8000
# Open http://localhost:8000 for the frontend
# Open http://localhost:8000/docs for Swagger UI
```

### 3. Docker
```bash
docker build -t diabetes-api .
docker run -p 8000:8000 diabetes-api
# Open http://localhost:8000
```

### 4. Test the API
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Pregnancies":2,"Glucose":148,"BloodPressure":72,"SkinThickness":35,"Insulin":0,"BMI":33.6,"DiabetesPedigreeFunction":0.627,"Age":35}'
```

---

## Key Results (Best Model — XGBoost)

| Metric | Score |
|--------|-------|
| Accuracy | ~79% |
| Precision | ~75% |
| **Recall** | **~82%** ← Primary metric |
| F1 Score | ~78% |
| ROC-AUC | ~85% |

---

## Pipeline Flow

```
CSV Data → EDA → Preprocessing (Scaling, Feature Engineering)
         → XGBoost Training → SHAP Explainability
         → K-Means Segmentation → MLflow Tracking
         → FastAPI Backend → Docker Container
         → Frontend UI → Render.com Deployment
```

---

## Screenshots

> **SHAP Summary Plot** — Feature importance across the dataset
> *(See notebooks/diabetes_risk_predictor.ipynb)*

> **Frontend Result Card** — Live prediction with SHAP feature bars
> *(See frontend/index.html)*

---

## Live Demo

> 🚀 **API:** https://diabetes-risk-api.onrender.com/predict
>
> ⚠️ *Free tier — first request after 15 min idle takes ~30–50 s cold start. This is expected, not a bug.*

---

## Known Limitations

- Trained on the Pima Indians Diabetes dataset (768 samples, female patients only)
- sklearn version mismatch warning (1.9.0 → 1.7.2) — non-fatal
- Render.com free tier cold-start latency (~30-50s after inactivity)
