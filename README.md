OptiPrice: AI-Driven Dynamic Pricing & Demand Forecaster ⚡

OptiPrice is an end-to-end machine learning pipeline and containerised REST API designed to forecast e-commerce demand and optimise pricing in real-time. By leveraging time-based and categorical feature extraction, the system dynamically adjusts listed prices to maximise revenue while maintaining sub-50ms inference latency[cite: 1, 3].

## 🚀 Key Features

*   **End-to-End ML Pipeline:** Engineered with Pandas and NumPy for data wrangling, feature engineering, and exploratory data analysis (EDA) on 1M+ simulated e-commerce transaction records[cite: 1, 6].
*   **Multi-Model Evaluation:** Evaluates Linear Regression, Random Forest, and XGBoost models. XGBoost was selected as the optimal model after hyperparameter tuning (GridSearchCV), achieving an RMSE of 3.2 and a simulated 14% revenue improvement[cite: 1, 2, 4].
*   **High-Performance REST API:** Deployed as a Fast API backend supporting both single real-time inference and batch processing, achieving sub-50ms latency[cite: 1, 3].
*   **A/B Testing Scaffolding:** Extensible architecture featuring dedicated A/B testing endpoints to compare expected revenue across multiple price variants[cite: 1, 3].
*   **Interactive Dashboard:** Custom frontend UI to monitor model metrics, visualize feature importances, and interact with the pricing engine in real-time[cite: 2].

## 🛠️ Tech Stack

*   **Machine Learning & Data:** Python, Pandas, NumPy, Scikit-Learn, XGBoost[cite: 1]
*   **Backend:** FastAPI, REST APIs, Uvicorn[cite: 1, 3]
*   **Deployment:** Docker[cite: 1]
*   **Frontend:** HTML, CSS, JavaScript[cite: 1, 2]

## 📂 Project Structure

```text
optiprice/
├── data/                  # Auto-generated CSV datasets
├── models/                # Serialized model artifacts (.pkl) and metrics (.json)
├── features.py            # Feature engineering and data encoding logic
├── generate_data.py       # Simulates 1M+ e-commerce transaction records
├── train.py               # Model training, evaluation, and GridSearchCV tuning
├── main.py                # FastAPI application and endpoints
├── index.html             # Interactive frontend UI dashboard
├── requirements.txt       # Python dependencies
├── Dockerfile             # Containerisation configuration
└── README.md              # Project documentation
💻 Running Locally1. Initial SetupClone the repository and install the required dependencies:Bashgit clone [https://github.com/yourusername/OptiPrice.git](https://github.com/yourusername/OptiPrice.git)
cd OptiPrice
pip install -r requirements.txt
2. Generate Data & Train the ModelBefore running the API, generate the simulated dataset and train the ML model. This will create the necessary .pkl artifacts in the models/ directory.Bash# Generate 1M+ transaction records
python generate_data.py

# Train Linear Regression, Random Forest, and XGBoost models
python train.py
3. Start the Backend APILaunch the FastAPI server using Uvicorn:Bashuvicorn main:app --reload
The API will be available at http://127.0.0.1:8000. You can view the interactive API documentation at http://127.0.0.1:8000/docs.4. Open the DashboardSimply double-click the index.html file to open it in your web browser. The dashboard will automatically connect to your local FastAPI backend.🐳 Running with DockerTo deploy the application as a containerized service:Bash# Build the Docker image
docker build -t optiprice-api .

# Run the container
docker run -d -p 8000:8000 optiprice-api
📡 API EndpointsGET /health: System health check.  GET /metrics: Returns model performance metrics and feature importances.  POST /predict: Submit single item parameters to receive an optimal price and demand forecast.  POST /predict/batch: Process up to 1,000 items simultaneously for batch inference.  POST /ab-test: Evaluate an array of price variants to determine the revenue-maximizing price point.  