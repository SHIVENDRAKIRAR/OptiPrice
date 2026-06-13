"""
main.py — OptiPrice FastAPI Backend
Endpoints:
  POST /predict          — single real-time inference (<50ms)
  POST /predict/batch    — batch inference
  GET  /metrics          — model performance metrics
  GET  /health           — health check
  POST /ab-test          — A/B pricing test scaffold
"""

import json
import time
import random
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

# ── Load model artifacts ──
BASE_DIR = Path(__file__).parent.parent
MODEL_PATH = BASE_DIR / "models" / "xgboost_model.pkl"
ENCODER_PATH = BASE_DIR / "models" / "encoders.pkl"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

model = None
encoders = None
metrics = None

def load_artifacts():
    global model, encoders, metrics
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
    if ENCODER_PATH.exists():
        encoders = joblib.load(ENCODER_PATH)
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            metrics = json.load(f)

load_artifacts()

app = FastAPI(
    title="OptiPrice API",
    description="AI-driven dynamic pricing & demand forecasting",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Schema ──
CATEGORIES = ["Electronics", "Fashion", "Home & Kitchen", "Sports", "Books", "Beauty", "Toys", "Grocery"]
REGIONS = ["North", "South", "East", "West", "Central"]

DEMAND_BASE = {
    "Electronics": 30, "Fashion": 80, "Home & Kitchen": 50,
    "Sports": 45, "Books": 100, "Beauty": 90, "Toys": 60, "Grocery": 200
}
REGION_MULT = {"North": 1.1, "South": 1.0, "East": 0.9, "West": 1.2, "Central": 0.95}
PRICE_MAP = {
    "Electronics": 250, "Fashion": 60, "Home & Kitchen": 80,
    "Sports": 70, "Books": 20, "Beauty": 40, "Toys": 35, "Grocery": 15
}

class PricingRequest(BaseModel):
    category: str = Field(..., example="Electronics")
    region: str = Field(..., example="North")
    listed_price: float = Field(..., gt=0, example=220.0)
    month: int = Field(..., ge=1, le=12, example=11)
    day_of_week: int = Field(..., ge=0, le=6, example=5)
    week_of_year: int = Field(..., ge=1, le=53, example=46)
    is_weekend: int = Field(..., ge=0, le=1, example=1)

    @validator("category")
    def validate_category(cls, v):
        if v not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}")
        return v

    @validator("region")
    def validate_region(cls, v):
        if v not in REGIONS:
            raise ValueError(f"region must be one of {REGIONS}")
        return v

class BatchRequest(BaseModel):
    items: List[PricingRequest]

class ABTestRequest(BaseModel):
    category: str
    region: str
    month: int
    day_of_week: int
    week_of_year: int
    is_weekend: int
    price_variants: List[float] = Field(..., min_items=2, max_items=5)

def build_features(req: PricingRequest) -> pd.DataFrame:
    base_price = PRICE_MAP.get(req.category, 50)
    price_ratio = req.listed_price / base_price
    category_enc = encoders["category"].transform([req.category])[0]
    region_enc = encoders["region"].transform([req.region])[0]

    return pd.DataFrame([{
        "month": req.month,
        "day_of_week": req.day_of_week,
        "week_of_year": req.week_of_year,
        "is_weekend": req.is_weekend,
        "base_price": base_price,
        "listed_price": req.listed_price,
        "price_ratio": price_ratio,
        "category_demand_base": DEMAND_BASE[req.category],
        "region_mult": REGION_MULT[req.region],
        "category_enc": category_enc,
        "region_enc": region_enc
    }])

def compute_optimal_price(req: PricingRequest, predicted_demand: float) -> float:
    """Adjust price upward when demand is predicted high."""
    base_price = PRICE_MAP.get(req.category, 50)
    demand_ratio = predicted_demand / DEMAND_BASE[req.category]
    # Elasticity-aware pricing: increase price when demand > average
    adjustment = 1 + 0.08 * (demand_ratio - 1)
    adjustment = max(0.85, min(1.20, adjustment))
    return round(req.listed_price * adjustment, 2)

# ── Endpoints ──

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "encoders_loaded": encoders is not None
    }

@app.get("/metrics")
def get_metrics():
    if metrics is None:
        raise HTTPException(status_code=404, detail="Metrics not found. Run training first.")
    return metrics

@app.post("/predict")
def predict(req: PricingRequest):
    if model is None or encoders is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    t0 = time.time()
    X = build_features(req)
    predicted_demand = float(model.predict(X)[0])
    optimal_price = compute_optimal_price(req, predicted_demand)
    latency_ms = round((time.time() - t0) * 1000, 2)

    current_revenue = round(req.listed_price * predicted_demand, 2)
    optimal_revenue = round(optimal_price * predicted_demand, 2)
    revenue_delta_pct = round((optimal_revenue - current_revenue) / current_revenue * 100, 2)

    return {
        "category": req.category,
        "region": req.region,
        "listed_price": req.listed_price,
        "predicted_demand": round(predicted_demand, 1),
        "optimal_price": optimal_price,
        "current_revenue_estimate": current_revenue,
        "optimal_revenue_estimate": optimal_revenue,
        "revenue_improvement_pct": revenue_delta_pct,
        "latency_ms": latency_ms
    }

@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    if model is None or encoders is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")
    if len(req.items) > 1000:
        raise HTTPException(status_code=400, detail="Batch size limit is 1000.")

    t0 = time.time()
    results = []
    for item in req.items:
        X = build_features(item)
        pred = float(model.predict(X)[0])
        optimal = compute_optimal_price(item, pred)
        results.append({
            "category": item.category,
            "region": item.region,
            "listed_price": item.listed_price,
            "predicted_demand": round(pred, 1),
            "optimal_price": optimal
        })

    total_ms = round((time.time() - t0) * 1000, 2)
    return {
        "count": len(results),
        "predictions": results,
        "total_latency_ms": total_ms
    }

@app.post("/ab-test")
def ab_test(req: ABTestRequest):
    """
    A/B pricing test scaffold.
    Returns predicted demand + revenue estimates for multiple price variants.
    Helps identify the revenue-maximising price point.
    """
    if model is None or encoders is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    variants = []
    for price in req.price_variants:
        pr = PricingRequest(
            category=req.category,
            region=req.region,
            listed_price=price,
            month=req.month,
            day_of_week=req.day_of_week,
            week_of_year=req.week_of_year,
            is_weekend=req.is_weekend
        )
        X = build_features(pr)
        pred = float(model.predict(X)[0])
        variants.append({
            "price": price,
            "predicted_demand": round(pred, 1),
            "predicted_revenue": round(price * pred, 2)
        })

    best = max(variants, key=lambda x: x["predicted_revenue"])
    return {
        "variants": variants,
        "recommended_price": best["price"],
        "expected_revenue": best["predicted_revenue"],
        "expected_demand": best["predicted_demand"]
    }