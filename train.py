"""
train.py
Multi-model evaluation framework:
  - Linear Regression (baseline)
  - Random Forest
  - XGBoost (winner, with GridSearchCV tuning)

Saves best model + encoders + metrics JSON.
"""

import json
import time
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

from features import engineer_features, save_encoders

warnings.filterwarnings("ignore")

DATA_PATH = "data/transactions.csv"
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def load_data(path: str = DATA_PATH, sample: int = None) -> pd.DataFrame:
    print(f"Loading data from {path}...")
    df = pd.read_csv(path)
    if sample:
        df = df.sample(sample, random_state=42)
    print(f"Loaded {len(df):,} rows")
    return df


def evaluate(name: str, model, X_test, y_test) -> dict:
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"  [{name}] RMSE: {rmse:.3f} | MAE: {mae:.3f} | R²: {r2:.4f}")
    return {"model": name, "rmse": round(rmse, 3), "mae": round(mae, 3), "r2": round(r2, 4)}


def compute_revenue_improvement(model, X_test, y_test, df_test) -> float:
    """
    Compare revenue: baseline (listed_price) vs optimal pricing strategy.
    Optimal price = listed_price adjusted by predicted demand signal.
    """
    pred_demand = model.predict(X_test)
    actual_demand = y_test.values
    base_prices = df_test["listed_price"].values

    baseline_revenue = (base_prices * actual_demand).sum()

    # Dynamic pricing: increase price slightly when predicted demand is high
    demand_factor = pred_demand / pred_demand.mean()
    optimal_prices = base_prices * (1 + 0.1 * (demand_factor - 1)).clip(0.85, 1.20)
    optimized_revenue = (optimal_prices * actual_demand).sum()

    improvement = (optimized_revenue - baseline_revenue) / baseline_revenue * 100
    return round(improvement, 2)


def train():
    df = load_data()

    X, y, encoders = engineer_features(df, fit=True)
    save_encoders(encoders)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    df_test = df.iloc[y_test.index] if hasattr(y_test, "index") else df.iloc[-len(y_test):]

    results = []

    # ── 1. Linear Regression (baseline) ──
    print("\nTraining Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    results.append(evaluate("LinearRegression", lr, X_test, y_test))

    # ── 2. Random Forest ──
    print("\nTraining Random Forest (n=100)...")
    rf = RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42)
    rf.fit(X_train, y_train)
    results.append(evaluate("RandomForest", rf, X_test, y_test))

    # ── 3. XGBoost with GridSearchCV ──
    print("\nTraining XGBoost with GridSearchCV...")
    t0 = time.time()
    xgb_base = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        verbosity=0
    )
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8],
        "colsample_bytree": [0.8]
    }
    # Use 20% of train set for fast grid search
    X_gs = X_train.sample(frac=0.2, random_state=42)
    y_gs = y_train.loc[X_gs.index]

    gs = GridSearchCV(xgb_base, param_grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1, verbose=0)
    gs.fit(X_gs, y_gs)
    print(f"  Best params: {gs.best_params_}")

    # Retrain best on full train set
    best_xgb = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
        **gs.best_params_
    )
    best_xgb.fit(X_train, y_train)
    print(f"  GridSearchCV done in {time.time()-t0:.1f}s")
    results.append(evaluate("XGBoost", best_xgb, X_test, y_test))

    # ── Revenue improvement ──
    print("\nComputing revenue improvement...")
    rev_imp = compute_revenue_improvement(best_xgb, X_test, y_test, df.iloc[X_test.index])
    print(f"  Revenue improvement over baseline pricing: {rev_imp}%")

    # ── Save best model ──
    joblib.dump(best_xgb, MODEL_DIR / "xgboost_model.pkl")
    print(f"\nModel saved to {MODEL_DIR}/xgboost_model.pkl")

# ── Feature importance ──
    # Convert numpy floats to standard Python floats for JSON serialization
    fi = {k: float(v) for k, v in zip(X.columns, best_xgb.feature_importances_.round(4))}
    fi_sorted = dict(sorted(fi.items(), key=lambda x: x[1], reverse=True))
    print("\nFeature importances:")
    for k, v in fi_sorted.items():
        print(f"  {k}: {v}")

    # ── Save metrics ──
    xgb_metrics = next(r for r in results if r["model"] == "XGBoost")
    summary = {
        "model_comparison": results,
        "best_model": "XGBoost",
        "best_params": gs.best_params_,
        "xgboost_rmse": xgb_metrics["rmse"],
        "xgboost_r2": xgb_metrics["r2"],
        "revenue_improvement_pct": rev_imp,
        "feature_importances": fi_sorted,
        "train_size": len(X_train),
        "test_size": len(X_test)
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nMetrics saved to {MODEL_DIR}/metrics.json")
    return summary


if __name__ == "__main__":
    summary = train()
    print("\n=== FINAL SUMMARY ===")
    print(json.dumps(summary["model_comparison"], indent=2))
    print(f"Revenue improvement: {summary['revenue_improvement_pct']}%")