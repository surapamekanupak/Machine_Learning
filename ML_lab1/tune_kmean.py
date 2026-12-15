# tune_kmean.py
# Step 5: Fine-tune K-Means by changing its parameters
# Experiment 1 - Grid search
# Experiment 2 - Stability test
# Input : results/meter_features.csv, results/cluster_result.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv

import os
import time
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,)
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FEATURES_FILE = os.path.join(OUT_DIR, "meter_features.csv")
CLUSTER_BASE_FILE = os.path.join(OUT_DIR, "cluster_result.csv")

RANDOM_STATE = 42
TARGET_K = 2
K_LIST = [2, 3, 4, 5]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]

def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()

def run_one(X, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(n_clusters=k,init=init,
            n_init=n_init,max_iter=max_iter,
            algorithm=algorithm,random_state=seed)
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    unique_cluster = len(set(cluster))
    sil = (silhouette_score(X, cluster)
        if 1 < unique_cluster < len(X)
        else float("nan"))
    db = (davies_bouldin_score(X, cluster)
        if 1 < unique_cluster < len(X)
        else float("nan"))
    ch = (calinski_harabasz_score(X, cluster)
        if 1 < unique_cluster < len(X)
        else float("nan"))
    return ({"inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch},cluster)

if __name__ == "__main__":
    df = pd.read_csv(FEATURES_FILE)
    feature_cols = [c for c in df.columns if c != "LCLid"]
    k_list = [k for k in K_LIST if 2 <= k < len(df)]

    X_scaled = {s: get_scaler(s).fit_transform(df[feature_cols]) for s in SCALER_LIST}

  # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = (len(SCALER_LIST)
        * len(k_list)
        * len(INIT_LIST)
        * len(N_INIT_LIST)
        * len(MAX_ITER_LIST)
        * len(ALGORITHM_LIST))
count = 0
for scaler in SCALER_LIST:
    for k in k_list:
      for init in INIT_LIST:
        for n_init in N_INIT_LIST:
          for max_iter in MAX_ITER_LIST:
            for algorithm in ALGORITHM_LIST:
                score, _ = run_one(X_scaled[scaler],k,init,
                        n_init,max_iter,algorithm,RANDOM_STATE)
                row = {"scaler": scaler,"k": k,
                "init": init,"n_init": n_init,
                "max_iter": max_iter,"algorithm": algorithm}
                row.update(score)
                rows.append(row)
                count += 1
    print(f"scaler {scaler} done ({count}/{total})")

os.makedirs(OUT_DIR, exist_ok=True)
tuning = pd.DataFrame(rows).round(4)
tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=[False, False, False])
best_per_k = (sorted_tuning.drop_duplicates(["scaler", "k"])
            .sort_values(["scaler", "k"]).reset_index(drop=True))
best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

print("\nBest setting for each scaler and k (by silhouette):")
show_cols = ["scaler","k","init","n_init","max_iter",
    "algorithm","silhouette","davies_bouldin","calinski_harabasz"]
print(best_per_k[show_cols].to_string(index=False))

  # ---------- Experiment 2: stability with 10 seeds ----------
print(f"\n=== Experiment 2: Stability (10 seeds, standard scaler, k={TARGET_K})"" ===")
rows = []
for init in INIT_LIST:
    for n_init in N_INIT_LIST:
      for seed in range(10):
        score, _ = run_one(X_scaled["standard"], TARGET_K, init, n_init, 300, "lloyd", seed)
        row = {"init": init, "n_init": n_init, "seed": seed}
        row.update(score)
        rows.append(row)
stability = pd.DataFrame(rows).round(4)
stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

summary = (stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"),
        inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"),
        silhouette_std=("silhouette", "std")).round(4))
print(summary)

  # ---------- Train the tuned model ----------
tuned_subset = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == TARGET_K)]
tuned = tuned_subset.iloc[0]
print(f"\nTuned model (standard, k={TARGET_K}): init={tuned['init']}, "
      f"n_init={int(tuned['n_init'])}, max_iter={int(tuned['max_iter'])}, "
      f"algorithm={tuned['algorithm']}")

_, cluster = run_one(
    X_scaled["standard"],
    TARGET_K,
    tuned["init"],
    int(tuned["n_init"]),
    int(tuned["max_iter"]),
    tuned["algorithm"],
    RANDOM_STATE,)

base = pd.read_csv(CLUSTER_BASE_FILE)
keep_cols = [c for c in ["LCLid", "pc1", "pc2"] if c in base.columns]
result = base[keep_cols].copy()
result["cluster_tuned"] = cluster
result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

print("\nSaved -> tuning_result.csv, tuning_best_per_k.csv,"
    " tuning_stability.csv, cluster_result_tuned.csv")
