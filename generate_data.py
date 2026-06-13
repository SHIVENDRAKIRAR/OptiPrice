"""
generate_data.py
Generates ~1M simulated e-commerce transaction records with realistic
demand patterns, seasonal variation, pricing signals, and categorical features.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 1_000_000

CATEGORIES = ["Electronics", "Fashion", "Home & Kitchen", "Sports", "Books", "Beauty", "Toys", "Grocery"]
REGIONS = ["North", "South", "East", "West", "Central"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

def generate_dataset(n: int = N, save_path: str = "data/transactions.csv") -> pd.DataFrame:
    print(f"Generating {n:,} records...")

    # Timestamps spread over 2 years
    base_date = pd.Timestamp("2022-01-01")
    timestamps = base_date + pd.to_timedelta(
        np.random.uniform(0, 730, n), unit="D"
    )
    df = pd.DataFrame({"timestamp": timestamps})
    df["month"] = df["timestamp"].dt.month
    df["day_of_week"] = df["timestamp"].dt.dayofweek  # 0=Mon
    df["week_of_year"] = df["timestamp"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Categorical features
    df["category"] = np.random.choice(CATEGORIES, n)
    df["region"] = np.random.choice(REGIONS, n)

    # Base price per category
    price_map = {
        "Electronics": 250, "Fashion": 60, "Home & Kitchen": 80,
        "Sports": 70, "Books": 20, "Beauty": 40, "Toys": 35, "Grocery": 15
    }
    df["base_price"] = df["category"].map(price_map)

    # Price with random noise and discounts
    discount_factor = np.random.uniform(0.7, 1.1, n)
    df["listed_price"] = (df["base_price"] * discount_factor).round(2)

    # Seasonal demand multiplier (peaks in Nov-Dec, dips in Feb)
    seasonal = 1 + 0.3 * np.sin((df["month"] - 2) * np.pi / 6)

    # Weekend boost
    weekend_boost = 1 + 0.15 * df["is_weekend"]

    # Price elasticity: demand falls as price rises
    price_ratio = df["listed_price"] / df["base_price"]
    elasticity = np.exp(-0.8 * (price_ratio - 1))

    # Category base demand
    demand_base = {
        "Electronics": 30, "Fashion": 80, "Home & Kitchen": 50,
        "Sports": 45, "Books": 100, "Beauty": 90, "Toys": 60, "Grocery": 200
    }
    df["category_demand_base"] = df["category"].map(demand_base)

    # Region multiplier
    region_mult = {"North": 1.1, "South": 1.0, "East": 0.9, "West": 1.2, "Central": 0.95}
    df["region_mult"] = df["region"].map(region_mult)

    # Final demand with noise
    noise = np.random.normal(1.0, 0.1, n)
    df["demand"] = (
        df["category_demand_base"]
        * seasonal.values
        * weekend_boost.values
        * elasticity.values
        * df["region_mult"]
        * noise
    ).clip(1).round().astype(int)

    # Optimal price (target): base * seasonal * slight premium
    df["optimal_price"] = (df["base_price"] * seasonal.values * 1.05 * np.random.uniform(0.97, 1.03, n)).round(2)

    # Revenue
    df["revenue"] = (df["listed_price"] * df["demand"]).round(2)

    df = df.drop(columns=["timestamp"])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Saved to {save_path} — shape: {df.shape}")
    return df

if __name__ == "__main__":
    df = generate_dataset()
    print(df.head())
    print(df.describe())