from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from schemas import PatientInput
from model_utils import predict_patient

app = FastAPI(title="Diabetes Risk Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "API running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "API running"}

@app.post("/predict")
def predict(patient: PatientInput):
    try:
        result = predict_patient(patient.dict())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))