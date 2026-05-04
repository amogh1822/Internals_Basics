from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np

app = FastAPI()

# Load trained model
model = joblib.load("models/best_model.pkl")

# Input validation
class InputData(BaseModel):
    gpu_memory_gb: float = Field(..., ge=8, le=80)
    batch_size: int = Field(..., ge=8, le=256)
    model_params_millions: float = Field(..., ge=10, le=7000)
    queue_depth: int = Field(..., ge=1, le=20)

# Health check
@app.get("/heartbeat")
def heartbeat():
    return {"status": "running", "model": "best_model", "version": "1.0"}

# Prediction
@app.post("/score")
def score(data: InputData):
    try:
        features = np.array([[ 
            data.gpu_memory_gb,
            data.batch_size,
            data.model_params_millions,
            data.queue_depth
        ]])

        prediction = model.predict(features)[0]

        return {"prediction": float(prediction)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))