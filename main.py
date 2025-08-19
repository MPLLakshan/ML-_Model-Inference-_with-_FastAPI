from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
from typing import List, Optional, Literal, Dict, Any
import json
from pathlib import Path

APP_TITLE = "ML Model API - Iris Classifier"
APP_DESC = "FastAPI service for Iris species prediction"
APP_VERSION = "1.0.0"

app = FastAPI(title=APP_TITLE, description=APP_DESC, version=APP_VERSION)

# Load model and metadata on startup
MODEL_PATH = Path(__file__).parent / "model.pkl"
META_PATH = Path(__file__).parent / "model_meta.json"

model = joblib.load(MODEL_PATH)
meta: Dict[str, Any] = json.loads(Path(META_PATH).read_text())

target_names: List[str] = meta["target_names"]
feature_names: List[str] = meta["feature_names"]

class PredictionInput(BaseModel):
    sepal_length: float = Field(..., description="Sepal length in cm")
    sepal_width: float = Field(..., description="Sepal width in cm")
    petal_length: float = Field(..., description="Petal length in cm")
    petal_width: float = Field(..., description="Petal width in cm")

class PredictionOutput(BaseModel):
    prediction: str
    confidence: float | None = None
    raw_probabilities: List[float] | None = None

class BatchPredictionInput(BaseModel):
    items: List[PredictionInput]

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running", "model_loaded": True}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width
        ]], dtype=float)

        pred_idx = int(model.predict(features)[0])
        probs = model.predict_proba(features)[0].tolist()
        top_conf = float(max(probs))

        return PredictionOutput(
            prediction=target_names[pred_idx],
            confidence=top_conf,
            raw_probabilities=probs
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/batch-predict")
def batch_predict(batch: BatchPredictionInput):
    try:
        arr = np.array([[
            item.sepal_length,
            item.sepal_width,
            item.petal_length,
            item.petal_width
        ] for item in batch.items], dtype=float)

        pred_idxs = model.predict(arr).astype(int).tolist()
        probs = model.predict_proba(arr).tolist()
        preds = [target_names[i] for i in pred_idxs]

        return {
            "predictions": preds,
            "confidences": [max(p) for p in probs],
            "raw_probabilities": probs
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": meta.get("model_type"),
        "problem_type": meta.get("problem_type"),
        "features": feature_names,
        "labels": target_names,
        "test_accuracy": meta.get("test_accuracy"),
    }