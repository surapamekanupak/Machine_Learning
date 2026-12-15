# Smart Meter Clustering Pipeline

K-Means clustering workflow for smart meter daily energy data.

## Pipeline Order
1. 'load_data.py' - Load raw meter data (`15000` rows)
2. 'preprocess.py' - Aggregate and engineer meter features
3. 'k_mean.py' - Elbow/Silhouette analysis, K-Means (`k=2`, `k=3`), and PCA
4. 'evaluation.py' - Evaluate clustering metrics and cluster summaries
5. 'tune_kmean.py' - Grid search and stability test across random seeds
6. 'plot_result.py' - Save plots to 'figures/'
'requirement.txt' - Install the required Python packages before running the pipeline

## Run All
Run 'Run_all.py' to execute all steps sequentially.
