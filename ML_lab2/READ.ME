# ML_Lab2 — ECG Signal Classification (ใบงานที่ 3)

ECG Signal Classification is a modular Python project that uses a **Decision Tree Classifier** to classify Electrocardiogram (ECG) signals (`ECGCvdata.csv`) into four categories: **AFF**, **ARR**, **CHF**, and **NSR**. It follows a 6-step pipeline covering data loading, exploratory data analysis (EDA), preprocessing, baseline training, hyperparameter tuning with `GridSearchCV`, and evaluation, with outputs saved as `.csv`, `.png`, and `.pkl` artifacts.

## Dataset and Experiment Setup

| Setting | Value |
| :--- | :--- |
| Dataset | `ECG of Cardiac Ailments Dataset` (`https://www.kaggle.com/datasets/akki2703/ecg-of-cardiac-ailments-dataset `) |
| Raw data | 1,200 rows, 55 columns (300 samples per class: `AFF`, `ARR`, `CHF`, `NSR`) |
| Missing values | 0 missing target (`ECG_signal`) rows; numeric features imputed with median during preprocessing |
| Features | 54 numeric ECG features (excluding non-feature/target columns) |
| Class labels | 4 classes: `AFF` (0), `ARR` (1), `CHF` (2), `NSR` (3) |
| Train / Test | 80 / 20, stratified (`random_state=42`): 960 train (240/class) / 240 test (60/class) |
| Algorithm | `DecisionTreeClassifier` (`random_state=42`) |
| Models | Baseline (default parameters) and Tuned (`GridSearchCV`) |
| Tuning | `GridSearchCV`, 5-fold stratified CV, 256 parameter sets (1,280 fits), `scoring = accuracy` |
| Best parameters | `criterion='gini'`, `max_depth=10`, `min_samples_leaf=1`, `min_samples_split=2` (CV accuracy: `0.9729`) |
| Metrics | Accuracy, Precision, Recall, F1-score (macro & weighted), confusion matrix, tree depth & leaves |

## Workflow Flowchart

```mermaid
flowchart TD
    A["data/ECGCvdata.csv (1200 x 55)"] --> B["Step 1: load_data.py<br/>result_csv/01_*"]
    B --> C["Step 2: plot_data.py (EDA)<br/>result_plot/02_*.png"]
    B --> D["Step 3: preprocess.py<br/>Clean, Encode, Stratified 80/20 Split<br/>train_data.csv / test_data.csv"]
    D --> E["Step 4: decision_tree.py<br/>Baseline Decision Tree<br/>model/dt_base.pkl, result_csv/04_*"]
    D --> F["Step 5: fine_tune.py<br/>GridSearchCV (5-fold CV)<br/>model/dt_best.pkl, result_csv/05_*"]
    E --> G["Step 6: Evaluation & Comparison<br/>Confusion Matrix & Classification Report"]
    F --> G
