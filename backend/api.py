from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import os
import numpy as np

app = FastAPI(title="Heart Failure Risk Prediction API")

# CORS (so React can call FastAPI)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # Vite default
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------
# Load models
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODELS = {
    "knn_pca": joblib.load(os.path.join(MODELS_DIR, "knn_pca.joblib")),
    "logreg_pca": joblib.load(os.path.join(MODELS_DIR, "logreg_pca.joblib")),
}

# -----------------------
# Input schema
# -----------------------
class HeartInput(BaseModel):
    age: float
    sex: int          # 0=female, 1=male (UI can still show Male/Female)
    cp: int
    trestbps: float
    chol: float
    fbs: int
    restecg: int
    thalach: float
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

# -----------------------
# Helpers
# -----------------------
def risk_label(pred: int) -> str:
    return "High risk" if int(pred) == 1 else "Low risk"

@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODELS.keys())}

@app.post("/predict")
def predict(payload: HeartInput, model_name: str = Query("knn_pca")):
    if model_name not in MODELS:
        return {"error": f"Invalid model_name. Choose one of {list(MODELS.keys())}"}

    model = MODELS[model_name]

    # Order must match training feature order:
    features = np.array([[
        payload.age,
        payload.sex,
        payload.cp,
        payload.trestbps,
        payload.chol,
        payload.fbs,
        payload.restecg,
        payload.thalach,
        payload.exang,
        payload.oldpeak,
        payload.slope,
        payload.ca,
        payload.thal,
    ]], dtype=float)

    pred = int(model.predict(features)[0])

    # Probability (works when model supports predict_proba)
    prob = None
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(features)[0][1])

    return {
        "model_used": model_name,
        "prediction": pred,
        "probability": prob,
        "interpretation": risk_label(pred),
    }
