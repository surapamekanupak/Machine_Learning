## preprocess.py
## Step 3 : Clean data, make features, encode class label,
##          and split into train / test set
## Can run alone : python preprocess.py

import os
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from load_data import load_data, CSV_DIR

TEST_SIZE = 0.2
RANDOM_STATE = 42
CLASS_NAMES = ["AFF", "ARR", "CHF", "NSR"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

TARGET = "ECG_signal"
TARGET_ID = "Label"

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")


def get_feature_cols(df):
    exclude = {TARGET, TARGET_ID, "RECORD"}
    return [c for c in df.select_dtypes(include="number").columns if c not in exclude]


def clean_data(df):
    df = df.copy()
    before = len(df)
    df = df.dropna(subset=[TARGET])
    print("Drop missing target rows :", before - len(df))

    feat_cols = get_feature_cols(df)
    if feat_cols:
        imputer = SimpleImputer(strategy="median")
        df[feat_cols] = imputer.fit_transform(df[feat_cols])

    print("Cleaned data shape :", df.shape)
    return df


def make_features(df):
    ## keep numeric ECG features as-is (hook for future feature engineering)
    return df.copy()


def make_label(df):
    df = df.copy()
    df[TARGET_ID] = df[TARGET].map(CLASS_TO_ID)
    if df[TARGET_ID].isna().any():
        unknown = sorted(df.loc[df[TARGET_ID].isna(), TARGET].unique().tolist())
        raise ValueError(f"Unknown ECG_signal classes: {unknown}")
    df[TARGET_ID] = df[TARGET_ID].astype(int)

    mapping_table = pd.DataFrame({
        "label_id": list(range(len(CLASS_NAMES))),
        "class_name": CLASS_NAMES,
    })
    return df, mapping_table


def preprocess(df):
    df = clean_data(df)
    df = make_features(df)
    df, mapping_table = make_label(df)

    features = get_feature_cols(df)
    X = df[features]
    y = df[TARGET_ID]

    ## stratify = keep the same class ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    return df, X_train, X_test, y_train, y_test, mapping_table


def load_train_test():
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)):
        print("Train/Test file not found -> run preprocess first")
        main()
    train = pd.read_csv(TRAIN_FILE, index_col=0)
    test = pd.read_csv(TEST_FILE, index_col=0)
    features = [c for c in train.columns if c != TARGET_ID]
    X_train, y_train = train[features], train[TARGET_ID].astype(int)
    X_test, y_test = test[features], test[TARGET_ID].astype(int)
    return X_train, X_test, y_train, y_test


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()
    df, X_train, X_test, y_train, y_test, mapping_table = preprocess(df)

    df.to_csv(os.path.join(CSV_DIR, "03_cleaned_data.csv"))
    mapping_table.to_csv(os.path.join(CSV_DIR, "03_class_mapping.csv"), index=False)
    pd.concat([X_train, y_train.rename(TARGET_ID)], axis=1).to_csv(TRAIN_FILE)
    pd.concat([X_test, y_test.rename(TARGET_ID)], axis=1).to_csv(TEST_FILE)

    ## class count in each set
    count = pd.DataFrame({
        "train": y_train.value_counts().reindex(range(len(CLASS_NAMES)), fill_value=0),
        "test": y_test.value_counts().reindex(range(len(CLASS_NAMES)), fill_value=0),
    })
    count.index = CLASS_NAMES
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))

    print("\nFeature count :", X_train.shape[1])
    print("Train size    :", X_train.shape)
    print("Test size     :", X_test.shape)
    print("\n--- Class count ---")
    print(count)
    print("\nSaved train_data.csv and test_data.csv in result_csv/")


if __name__ == "__main__":
    main()
