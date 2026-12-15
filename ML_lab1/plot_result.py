# plot_result.py
# Step 5: Read CSV results from smart meter pipeline and save figures
# Input : results/*.csv
# Output: figures/*.png

import os
import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")

COLORS = ["tab:blue","tab:orange","tab:green","tab:red","tab:purple","tab:brown",]

def plot_elbow():
    path = os.path.join(OUT_DIR, "elbow_result.csv")
    if not os.path.exists(path):
        return
    elbow = pd.read_csv(path)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"],elbow["inertia"],
      "o-",color="tab:blue",label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"],elbow["silhouette"],"s--",color="tab:red",label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score (Smart Meters)")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_elbow.png"), dpi=150)
    plt.close()

def plot_cluster_pca():
    path = os.path.join(OUT_DIR, "cluster_result.csv")
    if not os.path.exists(path):
        return
    res = pd.read_csv(path)
    if not {"pc1", "pc2"}.issubset(res.columns):
        return

    cluster_cols = [c for c in ["cluster_k2", "cluster_k3"] if c in res.columns]
    if not cluster_cols:
        return
    cluster_labels = {"cluster_k2": { 
                    0: "Normal usage",
                    1: "High usage",},
                    "cluster_k3": {
                    0: "Normal usage",
                    1: "High usage",
                    2: "Short history (326days)"}}

    fig, axes = plt.subplots(1, len(cluster_cols), figsize=(7 * len(cluster_cols), 5.5))
    if len(cluster_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, cluster_cols):
        col_map = cluster_labels.get(col, {})
        for idx, c in enumerate(sorted(res[col].dropna().unique())):
            c_int = int(c) if float(c).is_integer() else c
            sub = res[res[col] == c]
            desc = col_map.get(c_int, "Other")
            ax.scatter(
                sub["pc1"],
                sub["pc2"],
                s=45,
                color=COLORS[idx % len(COLORS)],
                label=f"Cluster {c_int}: {desc} (n={len(sub)})")
        ax.set_title(f"PCA 2D ({col})")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_cluster_pca.png"), dpi=150)
    plt.close()


def plot_evaluation():
    path = os.path.join(OUT_DIR, "evaluation.csv")
    if not os.path.exists(path):
        return
    ev = pd.read_csv(path)
    metrics = [m
    for m in ["silhouette", "davies_bouldin", "calinski_harabasz"]
      if m in ev.columns]
    if not metrics:
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4.5))
    if len(metrics) == 1:
        axes = [axes]

    for ax, m in zip(axes, metrics):
        bars = ax.bar(ev["model"].astype(str),
            ev[m].astype(float),
            color=COLORS[: len(ev)])
        for b, v in zip(bars, ev[m].astype(float)):
            ax.text(b.get_x() + b.get_width() / 2,v,
            f"{v:.4f}",ha="center",va="bottom",fontsize=8)
        ax.set_title(m)
        ax.set_ylabel("Score")

    plt.suptitle("Internal clustering evaluation")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_evaluation.png"), dpi=150)
    plt.close()

def plot_tuning_scaler_k():
    path = os.path.join(OUT_DIR, "tuning_best_per_k.csv")
    if not os.path.exists(path):
        return
    best = pd.read_csv(path)
    metrics = [m for m in ["silhouette", "davies_bouldin", "calinski_harabasz"]
            if m in best.columns]
    if not metrics:
        return

    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), 4.5))
    if len(metrics) == 1:
        axes = [axes]

    for ax, m in zip(axes, metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler].sort_values("k")
            if not sub.empty:ax.plot(sub["k"],sub[m],"o-",
            color=COLORS[j % len(COLORS)],label=scaler)
        ax.set_title(f"{m} by k")
        ax.set_xlabel("k")
        ax.set_xticks(sorted(best["k"].dropna().unique()))
        ax.legend(fontsize=8)

    plt.suptitle("Tuning: effect of scaler and k (best per scaler & k)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    path = os.path.join(OUT_DIR, "tuning_result.csv")
    if not os.path.exists(path):
        return
    t = pd.read_csv(path)
    sub = t[(t["scaler"] == "standard") & (t["k"] == 2)]
    if sub.empty:
        sub = t

    params = ["init", "n_init", "max_iter", "algorithm"]
    fig, axes = plt.subplots(2, len(params), figsize=(4 * len(params), 7))

    for i, p in enumerate(params):
        mean_score = sub.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_title(f"{p} -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_title(f"{p} -> silhouette (higher better)")

    plt.suptitle("Tuning: average parameter effect")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    path = os.path.join(OUT_DIR, "tuning_stability.csv")
    if not os.path.exists(path):
        return
    st = pd.read_csv(path)
    groups = []
    names = []

    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            if not sub.empty:
                groups.append(sub)
                names.append(f"{init}\nn_init={n_init}")

    if not groups:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].boxplot([g["inertia"].dropna() for g in groups], tick_labels=names)
    axes[0].set_title("Inertia across 10 seeds (lower better)")

    axes[1].boxplot([g["silhouette"].dropna() for g in groups], tick_labels=names)
    axes[1].set_title("Silhouette across 10 seeds (higher better)")

    plt.suptitle("Tuning: stability of init and n_init across 10 seeds")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "6_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_elbow()
    plot_cluster_pca()
    plot_evaluation()
    plot_tuning_scaler_k()
    plot_tuning_params()
    plot_tuning_stability()
    print("Saved figures in folder:", FIG_DIR)
