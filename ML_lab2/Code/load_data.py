
## load_data.py
## Step 1 : Load the raw data from the .csv file in data_ folder
## Dataset : ECG features (ECGCvdata.csv)
## Can run alone : python load_data.py

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
DATA_FILE = os.path.join(DATA_DIR, "ECGCvdata.csv")


def load_data(file_path=DATA_FILE):
    print("Loading data from :", file_path)
    df = pd.read_csv(file_path)

    if "RECORD" in df.columns:
        df = df.set_index("RECORD")

    print("Data shape :", df.shape)
    return df


def data_summary(df):
    num_df = df.select_dtypes(include="number")
    summary = pd.DataFrame(index=df.columns)
    summary["dtype"] = df.dtypes.astype(str)
    summary["count"] = df.count()
    summary["missing"] = df.isna().sum()
    summary["missing_%"] = (df.isna().mean() * 100).round(3)
    summary["mean"] = num_df.mean().round(4)
    summary["std"] = num_df.std().round(4)
    summary["min"] = df.min(numeric_only=False)
    summary["max"] = df.max(numeric_only=False)
    return summary


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()

    print("\n--- First 5 rows ---")
    print(df.head())

    if "ECG_signal" in df.columns:
        print("\n--- Class distribution (ECG_signal) ---")
        print(df["ECG_signal"].value_counts())

    summary = data_summary(df)
    print("\n--- Data summary ---")
    print(summary)

    ## save the result
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))
    df.head(20).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"))
    print("\nSaved summary to result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()
