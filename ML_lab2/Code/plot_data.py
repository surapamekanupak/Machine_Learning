## plot_data.py
## Step 2 : Plot graphs
## Can run alone : python plot_data.py

import os
import matplotlib
matplotlib.use("Agg")   ## save image only, do not open a window
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, BASE_DIR

try:
    from preprocess import clean_data, make_features, make_label, CLASS_NAMES
    HAS_PREPROCESS = True
except ImportError:
    HAS_PREPROCESS = False
    CLASS_NAMES = ["AFF", "ARR", "CHF", "NSR"]

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")
TARGET_COL = "ECG_signal"
BOXPLOT_COLS = ["hbpermin", "RRmean", "SDRR", "RMSSD", "QRSarea", "pNN50"]


def save_fig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("Saved :", path)


def plot_histogram(df):
    ## distribution of numeric columns (sample up to 16 to keep readable)
    num_df = df.select_dtypes(include="number")
    cols = list(num_df.columns[:16])
    num_df[cols].hist(bins=30, figsize=(14, 9), color="steelblue", edgecolor="black")
    plt.suptitle("Histogram of ECG features (first 16 numeric columns)")
    save_fig("02_histogram.png")


def plot_correlation(df):
    ## correlation between numeric columns
    num_df = df.select_dtypes(include="number")
    cols = list(num_df.columns[:15])
    plt.figure(figsize=(11, 9))
    sns.heatmap(num_df[cols].corr(), annot=False, cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap (first 15 numeric columns)")
    save_fig("02_correlation.png")


def plot_missing_summary(df):
    ## top columns with missing values
    miss_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    miss_pct = miss_pct[miss_pct > 0].head(15)
    plt.figure(figsize=(10, 4))
    if len(miss_pct) > 0:
        plt.barh(miss_pct.index[::-1], miss_pct.values[::-1], color="coral")
        plt.xlabel("Missing (%)")
        plt.title("Top missing columns in ECG dataset")
    else:
        plt.text(0.5, 0.5, "No missing values", ha="center", va="center")
        plt.title("Missing values summary")
    save_fig("02_missing_summary.png")


def plot_class_distribution(df, target_col=TARGET_COL):
    ## how many samples in each class (AFF / ARR / CHF / NSR)
    count = df[target_col].value_counts().reindex(CLASS_NAMES).dropna()
    plt.figure(figsize=(6, 4))
    plt.bar(count.index.astype(str), count.values, color=["green", "gold", "orange", "red"][:len(count)])
    plt.title("Class distribution (ECG_signal)")
    plt.ylabel("Count")
    save_fig("02_class_distribution.png")


def plot_boxplot_by_class(df, target_col=TARGET_COL):
    ## look at selected ECG features for each class
    cols = [c for c in BOXPLOT_COLS if c in df.columns]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), cols):
        sns.boxplot(x=target_col, y=col, data=df, order=CLASS_NAMES, ax=ax)
        ax.set_title(col)
    plt.suptitle("ECG features by class")
    save_fig("02_boxplot_by_class.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = load_data()

    ## plots from raw data
    plot_histogram(df)
    plot_correlation(df)
    plot_missing_summary(df)

    ## plots with class label (use preprocess if available, otherwise raw df)
    data_for_plot = df
    label_col = TARGET_COL
    if HAS_PREPROCESS:
        try:
            cleaned = clean_data(df)
            feat_df = make_features(cleaned)
            labeled_df, _ = make_label(feat_df)
            data_for_plot = labeled_df
            if TARGET_COL not in data_for_plot.columns and "Label" in data_for_plot.columns:
                label_col = "Label"
        except Exception as exc:
            print(f"[WARN] Fallback to raw df for EDA plots: {exc}")

    if label_col in data_for_plot.columns:
        plot_class_distribution(data_for_plot, target_col=label_col)
        plot_boxplot_by_class(data_for_plot, target_col=label_col)


if __name__ == "__main__":
    main()
