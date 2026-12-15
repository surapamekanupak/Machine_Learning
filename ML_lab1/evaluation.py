# Step 4: Evaluate clustering result
#   Internal metrics (no label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)

# Input : results/meter_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/cluster_summary_k3.csv
#         results/cluster_summary_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (calinski_harabasz_score,
                            davies_bouldin_score,
                            silhouette_score)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FEATURES_F = os.path.join(OUT_DIR, "meter_features.csv")
CLUSTER_F = os.path.join(OUT_DIR, "cluster_result.csv")

def evaluate(X, cluster, name):
    unique_cluster = len(set(cluster))
    if unique_cluster < 2 or unique_cluster >= len(X):
        return {
            "model": name,
            "n_clusters": unique_cluster,
            "silhouette": None,
            "davies_bouldin": None,
            "calinski_harabasz": None
        }
    return {
        "model": name,
        "n_clusters": unique_cluster,
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster)
    }
    
def cluster_sum(merged_df, feature_cols, cluster_col):
    summary = merged_df.groupby(cluster_col)[feature_cols].mean()
    counts = merged_df[cluster_col].value_counts().rename("n_meters")
    summary = pd.concat([counts, summary], axis=1).reset_index()
    summary = summary.rename(columns={cluster_col: "cluster"})
    return summary


if __name__ == "__main__":
    features = pd.read_csv(FEATURES_F)
    result = pd.read_csv(CLUSTER_F)

    # use the same features as k_mean.py
    feature_cols = [c for c in features.columns if c != "LCLid"]
    X = StandardScaler().fit_transform(features[feature_cols])

    merged = pd.merge(features, result, on="LCLid", how="inner")

    scores = []
    if "cluster_k3" in merged.columns:
        scores.append(evaluate(X, merged["cluster_k3"], "KMeans k = 3"))
    if "cluster_k2" in merged.columns:
        scores.append(evaluate(X, merged["cluster_k2"], "KMeans k = 2"))

    scores_df = pd.DataFrame(scores).round(4)
    os.makedirs(OUT_DIR, exist_ok=True)
    eval_path = os.path.join(OUT_DIR, "evaluation.csv")
    scores_df.to_csv(eval_path, index=False)
    
    print("=== Evaluation ===")
    print(scores_df.to_string(index=False))

    if "cluster_k3" in merged.columns:
        sum3 = cluster_sum(merged, feature_cols, "cluster_k3")
        sum3.to_csv(os.path.join(OUT_DIR, "cluster_summary_k3.csv"), index=False)
        print("\n=== Cluster Summary (k=3) ===")
        print(sum3.round(4).to_string(index=False))

    if "cluster_k2" in merged.columns:
        sum2 = cluster_sum(merged, feature_cols, "cluster_k2")
        sum2.to_csv(os.path.join(OUT_DIR, "cluster_summary_k2.csv"), index=False)
        print("\n=== Cluster Summary (k=2) ===")
        print(sum2.round(4).to_string(index=False))

    print("\nSaved -> evaluation.csv, cluster_summary_k3.csv, cluster_summary_k2.csv")
