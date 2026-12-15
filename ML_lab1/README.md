# Smart Meter Clustering Pipeline

K-Means clustering workflow for smart meter daily energy data.

## Pipeline Order
1. `load_data.py` - Load raw meter data (15000 rows)
2. `preprocess.py` - Aggregate and engineer meter features
3. `k_mean.py` - Elbow/Silhouette analysis, K-Means (k=2, k=3), and PCA
4. `evaluation.py` - Evaluate clustering metrics and cluster summaries
5. `tune_kmean.py` - Grid search and stability test across random seeds
6. `plot_result.py` - Save plots to 'figures/'

`requirement.txt` - Install the required Python packages before running the pipeline   
Run `Run_all.py` to execute all steps sequentially.

## Experimental Results (Full Dataset: 5,561 Meters)

### 1. Cluster Selection (`k = 2` vs `k = 3`)

| Model | Clusters (`k`) | Silhouette | Davies-Bouldin | Calinski-Harabasz |
| :--- | :---: | :---: | :---: | :---: |
| **K-Means** | `k = 2` | **0.5153** | **0.9946** | **2784.0408** |
| **K-Means** | `k = 3` | 0.3607 | 1.1136 | 2265.4687 |

* โมเดล **K-Means (`k = 2`)** ให้ผลลัพธ์โดยรวมดีกว่า `k = 3` ในทุกตัวชี้วัดภายใน และสอดคล้องกับกราฟ Elbow & Silhouette (`1_elbow.png`) ที่ค่า Silhouette สูงสุดที่ `k = 2` (`0.5153`) ก่อนลดลงในช่วง `k = 3–6` (`0.3032–0.3655`)
* ทั้งนี้ `k = 3` ยังมีประโยชน์ในการจำแนกกลุ่มผู้ใช้น้ำหนักปานกลางและกลุ่มที่ใช้ไฟฟ้าสูงมากออกจากกันได้ละเอียดขึ้น

### 2. Cluster Characteristics

ทุกคลัสเตอร์มีระยะเวลาใช้งานเฉลี่ย (`active_days`) ใกล้เคียงกัน (~625–635 วัน) และสัดส่วนวันหยุดสุดสัปดาห์ (`weekend_ratio`) ใกล้เคียงกัน (~0.284) โดยความแตกต่างหลักอยู่ที่ **ระดับการใช้พลังงาน (`avg_daily_sum`, `avg_energy_mean`)** และความแปรปรวนรายวัน:

#### โมเดล `k = 2` (`cluster_summary_k2.csv`)
| Cluster | Meters (`n`) | Active Days (mean) | Avg Daily Sum | Avg Energy Mean | Max Daily Sum (mean) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 4,565 | 632.13 | 7.68 | 0.1607 | 20.03 |
| **1** | 996 | 627.24 | 21.60 | 0.4520 | 59.14 |

#### โมเดล `k = 3` (`cluster_summary_k3.csv`)
| Cluster | Meters (`n`) | Active Days (mean) | Avg Daily Sum | Avg Energy Mean | Max Daily Sum (mean) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 3,386 | 634.89 | 6.13 | 0.1283 | 16.00 |
| **2** | 1,842 | 625.30 | 14.00 | 0.2928 | 37.06 |
| **1** | 333 | 627.17 | 30.12 | 0.6303 | 83.85 |

### 3. Hyperparameter Tuning Summary

* **Scaler & `k` (`tuning_best_per_k.csv`, `4_tuning_scaler_k.png`):** บน `standard` scaler ที่ `k = 2` (`random`, `n_init=10`, `max_iter=10`, `lloyd`) ได้ Silhouette **0.5177**, Davies-Bouldin **0.9920** และ Calinski-Harabasz **2783.8921** ขณะที่ `robust` scaler ให้ Silhouette สูงสุดที่ `k = 2` (**0.9087**) และ `k = 3` (**0.9021**) รวมถึง Davies-Bouldin ต่ำสุดที่ `k = 3` (**0.4234**) เนื่องจากทนทานต่อค่าสุดโต่งได้ดีกว่า
* **Parameter Stability (`5_tuning_params.png`, `6_tuning_stability.png`):** ค่าเฉลี่ยของ `init` (`k-means++` vs `random`), `n_init` (`1, 10, 20`), `max_iter` (`10, 100, 300`) และ `algorithm` (`lloyd` vs `elkan`) ใกล้เคียงกันมาก และเมื่อใช้ `n_init=10` หรือ `20` ความแปรปรวนข้าม 10 seeds จะน้อยกว่าการใช้ `n_init=1`
* **Tuned Result (`cluster_result_tuned.csv`):** แบ่งเป็นกลุ่ม `0` จำนวน **4,582** มิเตอร์ และกลุ่ม `1` จำนวน **979** มิเตอร์ ซึ่งสอดคล้องกับโครงสร้างการแบ่งกลุ่มหลักของ `k = 2`
```[cite: 24, 25, 26, 27, 28, 29]
