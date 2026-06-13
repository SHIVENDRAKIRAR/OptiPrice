# OptiPrice: AI-Driven Dynamic Pricing & Demand Forecasting

OptiPrice is an end-to-end machine learning system for **e-commerce demand forecasting and dynamic price optimisation**. It combines a trained ML pipeline with a containerised REST API to predict product demand and recommend pricing strategies in real time.

The system performs feature engineering on transactional data, evaluates multiple regression models, and exposes predictions through a high-performance FastAPI backend.

---

## 🚀 Features

### End-to-End ML Pipeline

* Built using **Pandas** and **NumPy** for data preprocessing, feature engineering, and exploratory data analysis (EDA).
* Supports large-scale synthetic e-commerce datasets (1M+ transaction records).

### Multi-Model Training & Evaluation

* Benchmarked multiple models including:

  * Linear Regression
  * Random Forest Regressor
  * XGBoost
* Hyperparameter tuning performed using **GridSearchCV**.
* Best-performing model selected based on RMSE and prediction accuracy.

### Real-Time Pricing API

* Built with **FastAPI** for low-latency inference.
* Supports:

  * Single prediction requests
  * Batch prediction processing
* Designed for real-time pricing recommendations.

### A/B Testing Support

* Includes experimental endpoints for comparing expected revenue across different pricing strategies.

### Interactive Dashboard

* Lightweight frontend dashboard to:

  * Visualise model metrics
  * Monitor feature importance
  * Test pricing predictions interactively

---

## 🛠️ Tech Stack

### Machine Learning & Data

* Python
* Pandas
* NumPy
* Scikit-Learn
* XGBoost

### Backend

* FastAPI
* REST APIs
* Uvicorn

### Deployment

* Docker

### Frontend

* HTML
* CSS
* JavaScript

---

## 📂 Project Structure

```text
optiprice/
├── data/                  # Generated datasets
├── models/                # Trained models and evaluation metrics
├── features.py            # Feature engineering logic
├── generate_data.py       # Synthetic data generation
├── train.py               # Model training and tuning
├── main.py                # FastAPI application
├── index.html             # Frontend dashboard
├── requirements.txt       # Dependencies
├── Dockerfile             # Container setup
└── README.md              # Documentation
```

---

## 💻 Running Locally

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/OptiPrice.git
cd OptiPrice
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate Dataset & Train Model

Before running the API, generate the dataset and train the model:

```bash
# Generate synthetic transaction data
python generate_data.py

# Train and evaluate models
python train.py
```

This creates trained model artifacts inside the `models/` directory.

### 4. Start the API Server

Run the FastAPI backend:

```bash
uvicorn main:app --reload
```

API available at:

```text
http://127.0.0.1:8000
```

Interactive API docs:

```text
http://127.0.0.1:8000/docs
```

### 5. Launch Dashboard

Open `index.html` in your browser to access the dashboard UI.

---

## 🐳 Running with Docker

### Build Docker Image

```bash
docker build -t optiprice-api .
```

### Run Container

```bash
docker run -d -p 8000:8000 optiprice-api
```

---

## 📡 API Endpoints

| Method | Endpoint         | Description                               |
| ------ | ---------------- | ----------------------------------------- |
| GET    | `/health`        | Health check                              |
| GET    | `/metrics`       | Model metrics and feature importance      |
| POST   | `/predict`       | Single-item demand and pricing prediction |
| POST   | `/predict/batch` | Batch predictions (up to 1,000 items)     |
| POST   | `/ab-test`       | Compare revenue across pricing variants   |

---

## 🎯 Future Improvements

* Redis caching for faster inference
* Database integration for historical predictions
* Model retraining pipeline
* CI/CD deployment workflow
* Cloud deployment (AWS/GCP)
