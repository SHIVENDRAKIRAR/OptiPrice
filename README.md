# OptiPrice — Demand Forecasting & Dynamic Pricing

An ML pipeline + FastAPI service that predicts product demand and recommends
a price adjustment based on that prediction. Built to practice the full
loop — data generation, feature engineering, model comparison, and serving
a trained model behind a real API — end to end, not just notebook work.

## Results

Trained on 800K rows, evaluated on a held-out 200K test set (1M simulated
e-commerce transactions total).

| Model             | RMSE   | MAE   | R²     |
|-------------------|--------|-------|--------|
| Linear Regression | 25.51  | 17.82 | 0.852  |
| Random Forest      | 12.13  | 8.09  | 0.967  |
| **XGBoost**        | **11.66** | **7.69** | **0.969** |

XGBoost cut RMSE by 54% over the linear baseline. Selected and tuned with
`GridSearchCV` (3-fold CV):
`n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8`.

Top features by importance: `category_demand_base` (48%) and `base_price`
(35%) dominate — demand is mostly explained by product category and price
tier, with listed price, seasonality, and region contributing smaller
effects. Full breakdown is in `models/metrics.json` and rendered live on
the dashboard's Metrics tab.

**Revenue improvement from dynamic pricing vs. flat/base pricing: -0.68%**
on this synthetic dataset. The current pricing rule
(`main.py`'s `compute_optimal_price`) is a simple demand-ratio heuristic,
not a revenue-maximizing optimizer, so it doesn't reliably beat static
pricing — that's the next thing to fix (see Future Work).

## API Endpoints

| Method | Endpoint          | Description                              |
|--------|-------------------|-------------------------------------------|
| GET    | `/health`         | Health check + whether model is loaded    |
| GET    | `/metrics`        | Full training metrics (model comparison, feature importances) |
| POST   | `/predict`        | Single demand prediction + suggested price |
| POST   | `/predict/batch`  | Batch predictions (up to 1,000 items)     |
| POST   | `/ab-test`        | Compare predicted revenue across price variants |

## Tech Stack

- **ML**: Python, Pandas, NumPy, Scikit-Learn, XGBoost
- **Backend**: FastAPI, Uvicorn, Pydantic
- **Frontend**: HTML/CSS/JS (vanilla, no build step)
- **Deployment**: Docker

## Project Structure

```
optiprice/
├── data/                  # Generated dataset (gitignored, run generate_data.py)
├── models/                # Trained model, encoders, metrics.json (gitignored, run train.py)
├── features.py            # Feature engineering
├── generate_data.py       # Synthetic transaction data generator
├── train.py                # Trains LR / RF / XGBoost, saves best model + metrics
├── main.py                 # FastAPI app
├── index.html               # Dashboard (predict, A/B test, metrics — reads live /metrics)
├── requirements.txt
├── Dockerfile
└── README.md
```

## Running Locally

```bash
git clone https://github.com/SHIVENDRAKIRAR/OptiPrice.git
cd OptiPrice
pip install -r requirements.txt

# Generate data and train (creates models/xgboost_model.pkl, encoders.pkl, metrics.json)
python generate_data.py
python train.py

# Start the API
uvicorn main:app --reload
```

API: `http://127.0.0.1:8000` · Docs: `http://127.0.0.1:8000/docs`

Open `index.html` directly in a browser for the dashboard (it points at
`localhost:8000` by default).

## Running with Docker

```bash
docker build -t optiprice-api .
docker run -d -p 8000:8000 optiprice-api
```

## Future Work

- Replace the demand-ratio pricing heuristic with an actual optimizer
  (e.g. grid search over price for max predicted revenue) — this is what's
  needed to turn the current -0.68% into a real improvement.
- Validate on real (non-synthetic) transaction data.
- Persist prediction history to a database.
- CI pipeline for retraining and regression-testing model metrics.
