# Diabetes Risk Predictor

End-to-end ML project for diabetes risk prediction and patient segmentation.
Built as part of Predigle Data Scientist intern interview preparation.
Maps to EsperHealth's explainable AI healthcare predictions product angle.

## Tech Stack
- Python, Pandas, NumPy, Scikit-learn, XGBoost, SHAP
- FastAPI, Docker, MLflow
- Pima Indians Diabetes Dataset

## Project Pipeline
Data → EDA → Preprocessing → Feature Engineering → Model Training → Evaluation → Hyperparameter Tuning → SHAP Explainability → MLflow Tracking → Patient Segmentation → FastAPI → Docker → Deployment

## Key Results
- Best Model: XGBoost (tuned via RandomizedSearchCV)
- Metric priority: Recall over Accuracy (False Negatives are dangerous in medical data)
- Patient Segmentation: K-Means (k=3) — Low / Moderate / Critical Risk clusters
- SHAP explainability: top factors per prediction returned in API response

## How to Run Locally
1. Install dependencies: pip install -r api/requirements.txt
2. Start API: cd api && uvicorn main:app --reload
3. Test: http://127.0.0.1:8000/docs

## How to Run via Docker
docker build -t diabetes-api -f api/Dockerfile .
docker run -p 8000:8000 diabetes-api

## API Endpoint
POST /predict
Input: 8 patient features (Glucose, BMI, BloodPressure, Age, Insulin, SkinThickness, Pregnancies, DiabetesPedigreeFunction)
Output: prediction, confidence, risk_segment, top_factors (SHAP)

## Live Demo
Frontend: https://diabetes-risk-frontend-oqbw.onrender.com
Backend API: https://diabetes-risk-api-65ta.onrender.com
API Docs (Swagger): https://diabetes-risk-api-65ta.onrender.com/docs

## Folder Structure
medico/
├── api/         FastAPI backend (main.py, model_utils.py, schemas.py, Dockerfile)
├── data/        Dataset (diabetes_dataset.csv)
├── models/      Trained model artifacts (4 .pkl files)
├── notebooks/   Jupyter notebook (Phases 1-11)
└── frontend/    Frontend UI (coming soon)
