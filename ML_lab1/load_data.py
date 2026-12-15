# Step 1: load data
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IN_FLIE = os.path.join(BASE_DIR, "daily_dataset.csv", "daily_dataset.csv")
OUT_FILE = os.path.join(BASE_DIR, "results", "meter_raw.csv")

COLUMS = ["LCLid","day","energy_sum","energy_mean","energy_max","energy_min","energy_std","energy_count"]
Rows = 15000

def load_data(path,nrows=None,usecols=None):
    signal = pd.read_csv(path, nrows=nrows, usecols=usecols)
    return signal

if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)

    df = load_data(IN_FLIE, nrows=Rows, usecols=COLUMS)
    print("Data shape (rows, colums):", df.shape)
    print("LCLid:",df["LCLid"].nunique())
    print(df.head())

    df.to_csv(OUT_FILE, index=False)
    print("Saved ->", OUT_FILE)
