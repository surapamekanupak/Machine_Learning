# preprocess.py
# Step 2: Prepare data for clustering
# Input : results/meter_raw.csv
# Output: results/meter_features.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import skew, kurtosis

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_FILE = os.path.join(BASE_DIR, "results", "meter_raw.csv")
OUT_FILE = os.path.join(BASE_DIR, "results", "meter_features.csv")   


def preprocess_meter_data(df):
    df = df.copy()
    df = df.dropna(subset=["LCLid", "energy_sum"])
    df["day"] = pd.to_datetime(df["day"], errors="coerce")
    num_cols = [
        "energy_sum",
        "energy_mean",
        "energy_max",
        "energy_min",
        "energy_std",
        "energy_count", ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["LCLid", "energy_sum"])
    df["day_range"] = df["energy_max"] - df["energy_min"]
    df["is_weekend"] = df["day"].dt.dayofweek >= 5

    features = (
        df.groupby("LCLid")
        .agg(
            active_days=("day", "count"),
            avg_daily_sum=("energy_sum", "mean"),
            std_daily_sum=("energy_sum", "std"),
            max_daily_sum=("energy_sum", "max"),
            min_daily_sum=("energy_sum", "min"),
            avg_energy_mean=("energy_mean", "mean"),
            avg_day_range=("day_range", "mean"),
            avg_energy_std=("energy_std", "mean"),
            weekend_ratio=("is_weekend", "mean"),
        )
        .reset_index()
    )
    features["std_daily_sum"] = features["std_daily_sum"].fillna(0.0)
    features = features.fillna(0.0)
    return features

if __name__ == "__main__":
  raw = pd.read_csv(IN_FILE)
  print("Raw data shape:", raw.shape)

  features = preprocess_meter_data(raw)
  os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
  features.to_csv(OUT_FILE, index=False)

  print("Feature table shape:", features.shape)
  print("Saved ->", OUT_FILE)
