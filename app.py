"""Model-only API serving the trained linear regression model (Auto MPG).

Endpoints
  GET  /         -> model info + metrics
  GET  /health   -> {"status": "ok"}
  POST /predict  -> {"predicted_mpg": float}
Interactive docs at /docs.

Runs on Vercel (zero-config FastAPI) or locally with: uvicorn app:app --reload
"""

import json
import os
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model", "model.joblib"))
with open(os.path.join(BASE_DIR, "model", "metadata.json")) as f:
    metadata = json.load(f)

FEATURE_ORDER = metadata["feature_order"]

app = FastAPI(title="Car MPG Predictor", version="1.0")

# Allow the frontend to call this API from the browser.
# Set ALLOWED_ORIGINS, e.g. "https://your-app.vercel.app" (comma-separated for several).
origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class CarFeatures(BaseModel):
    cylinders: float = Field(..., ge=1, le=16, examples=[4])
    displacement: float = Field(..., gt=0, examples=[120])
    horsepower: float = Field(..., gt=0, examples=[95])
    weight: float = Field(..., gt=0, examples=[2400])
    acceleration: float = Field(..., gt=0, examples=[15.5])
    model_year: float = Field(..., examples=[80])
    origin: Literal["usa", "europe", "japan"] = Field(..., examples=["japan"])


@app.get("/")
def info():
    return {
        "model": "LinearRegression (Auto MPG)",
        "features": FEATURE_ORDER,
        "origin_values": metadata["origin_values"],
        "test_metrics": metadata["test_metrics"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(car: CarFeatures):
    values = car.model_dump()
    X = np.array([[values[name] for name in FEATURE_ORDER]], dtype=object)
    return {"predicted_mpg": round(float(model.predict(X)[0]), 2)}
