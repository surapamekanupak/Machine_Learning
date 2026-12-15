# k_mean.py
# Step 3: K-Means clustering
# Input : results/meter_features.csv
# Output: results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
IN_FILE = os.path.join(OUT_DIR, "meter_features.csv")

K_MAIN = 3
K_COMPARE = 2
RANDOM_STATE = 50

def load_features(path=IN_FILE):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c != "LCLid"]
    return df, feature_cols

def run_elbow(X, k_min=2, k_max=6):
    max_valid_k = min(k_max, len(X) - 1)
    if max_valid_k < k_min:
        raise ValueError("Not enough samples to run clustering with k >= 2.")
    result = []
    for k in range(k_min, max_valid_k + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print(f"k = {k}  inertia = {model.inertia_:.2f}  silhouette = {sil:.4f}")
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])

if __name__ == "__main__":
    df, feature_cols = load_features()
    print(f"Samples: {len(df)} | Use {len(feature_cols)} features: {feature_cols}")

    # standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    # elbow method
    print("\n--- Elbow method ---")
    elbow = run_elbow(X, k_min=2, k_max=6)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    print("\n--- Train K-Means k =", K_MAIN, "---")
    km_main = KMeans(n_clusters=K_MAIN, n_init=10, random_state=RANDOM_STATE)
    cluster_main = km_main.fit_predict(X)

    print(f"--- Train K-Means k = {K_COMPARE} ---")
    km_comp = KMeans(n_clusters=K_COMPARE, n_init=10, random_state=RANDOM_STATE)
    cluster_comp = km_comp.fit_predict(X)

    # PCA 2D for plotting
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    # save cluster result
    result = df[["LCLid"]].copy()
    result[f"cluster_k{K_MAIN}"] = cluster_main
    result[f"cluster_k{K_COMPARE}"] = cluster_comp
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # save cluster centers (back to original scale)
    centers = pd.DataFrame(scaler.inverse_transform(km_main.cluster_centers_), columns=feature_cols)
    centers.insert(0, "cluster", range(K_MAIN))
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print(f"\nCluster size (k={K_MAIN}): ")
    print(result[f"cluster_k{K_MAIN}"].value_counts().sort_index())
    print("\nSaved -> elbow_result.csv, cluster_result.csv, cluster_centers.csv" f" in {OUT_DIR}")
