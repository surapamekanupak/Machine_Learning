# ML_Lab2 — การจำแนกสัญญาณคลื่นไฟฟ้าหัวใจ (ECG Signal Classification)

โปรเจกต์นี้เป็นงานแลป **ใบงานที่ 3: Classification (พื้นฐานการจำแนก)** ที่ใช้โมเดล **Decision Tree Classifier** ในการจำแนกข้อมูลสัญญาณคลื่นไฟฟ้าหัวใจ (`ECGCvdata.csv`) ออกเป็น 4 คลาส ได้แก่ **AFF**, **ARR**, **CHF** และ **NSR** โดยพัฒนาโค้ดแบบแยกโมดูลเป็น 6 ขั้นตอน ตั้งแต่การโหลดข้อมูล สำรวจข้อมูล เตรียมข้อมูล เทรนโมเดลตั้งต้น จูนพารามิเตอร์ด้วย `GridSearchCV` ไปจนถึงการประเมินผล พร้อมบันทึกผลลัพธ์เป็นไฟล์ `.csv`, `.png` และ `.pkl`

## ข้อมูลชุดทดลองและการตั้งค่า (Dataset and Experiment Setup)

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| ชุดข้อมูล | `ECGCvdata.csv` (เก็บไว้ใน `data/ECGCvdata.csv`) |
| ขนาดข้อมูลดิบ | 1,200 แถว, 55 คอลัมน์ (แบ่งเป็นคลาสละ 300 แถว: `AFF`, `ARR`, `CHF`, `NSR`) |
| การจัดการค่าหาย | แถวที่ขาดคลาสเป้าหมาย (`ECG_signal`) มี 0 แถว; ฟีเจอร์ตัวเลขเติมค่าด้วยค่ามัธยฐาน (Median Imputation) |
| ฟีเจอร์ที่ใช้เทรน | ฟีเจอร์ตัวเลขของสัญญาณ ECG จำนวน 54 คอลัมน์ |
| คลาสเป้าหมาย | 4 คลาส: `AFF` (0), `ARR` (1), `CHF` (2), `NSR` (3) |
| การแบ่งข้อมูล | Train 80% / Test 20% แบบ Stratified (`random_state=42`): Train 960 แถว (คลาสละ 240) / Test 240 แถว (คลาสละ 60) |
| อัลกอริทึม | `DecisionTreeClassifier` (`random_state=42`) |
| โมเดลที่เปรียบเทียบ | โมเดลตั้งต้น (Baseline: ค่าพารามิเตอร์เริ่มต้น) และโมเดลที่จูนแล้ว (Tuned: `GridSearchCV`) |
| การจูนพารามิเตอร์ | `GridSearchCV`, 5-fold Stratified CV, ทดลอง 256 ชุดพารามิเตอร์ (รวม 1,280 fits), เกณฑ์ `scoring = accuracy` |
| พารามิเตอร์ที่ดีที่สุด | `criterion='gini'`, `max_depth=10`, `min_samples_leaf=1`, `min_samples_split=2` (CV accuracy: `0.9729`) |
| ตัวชี้วัด | Accuracy, Precision, Recall, F1-score (macro & weighted), Confusion Matrix, ความลึกของต้นไม้ และจำนวนใบ |

## ผังงานการทำงาน (Workflow Flowchart)

```mermaid
flowchart TD
    A["data/ECGCvdata.csv (1200 x 55)"] --> B["Step 1: load_data.py<br/>โหลดข้อมูล -> result_csv/01_*"]
    B --> C["Step 2: plot_data.py <br/>สร้างกราฟสำรวจข้อมูล -> result_plot/02_*.png"]
    C --> D["Step 3: preprocess.py<br/>เติมค่าหาย แปลงป้ายกำกับ แบ่ง 80/20"]
    D --> E["Step 4: decision_tree.py<br/>เทรน Baseline Decision Tree, result_csv/04_*"]
    E --> F["Step 5: fine_tune.py<br/>จูนด้วย GridSearchCV , result_csv/05_*"]
    F --> G["Step 6: ประเมินและเปรียบเทียบผล"]
```
# Project Structure
```text
ML_Lab2/
└── code/
    ├── run_proj.py           # Runs the whole project.
    ├── load_data.py          # Step 1: โหลดไฟล์ ECGCvdata.csv -> result_csv/01_*
    ├── plot_data.py          # Step 2: สร้างกราฟสำรวจข้อมูล (EDA) -> result_plot/02_*.png
    ├── preprocess.py         # Step 3: เตรียมข้อมูล แปลงคลาส และแบ่ง train/test -> result_csv/train_data.csv, test_data.csv
    ├── decision_tree.py      # Step 4: เทรนโมเดลตั้งต้น -> result_csv/04_*.csv, model/dt_base.pkl
    ├── fine_tune.py          # Step 5: จูนพารามิเตอร์ด้วย GridSearchCV -> result_csv/05_*.csv, model/dt_best.pkl
├── data/                     # เก็บชุดข้อมูลดิบ ECGCvdata.csv
├── result_csv/               # ตารางผลลัพธ์และรายงานการประเมิน (.csv)
├── result_plot/              # กราฟผลลัพธ์ทั้งหมด (.png)
└── model/                    # ไฟล์โมเดลไบนารี (.pkl): dt_base.pkl, dt_best.pkl
```
แต่ละไฟล์สามารถรันแยกเดี่ยวได้ โดยขั้นตอนถัดไปจะเรียกใช้ไฟล์ train_data.csv, test_data.csv หรือไฟล์โมเดล .pkl ที่บันทึกไว้ก่อนหน้า     

# classification performance
| Model | Accuracy | Precision | Recall | F1(macro) | Depth | Leaves |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
|Decision Tree, baseline | 0.95 | 0.95 | 0.95 | 0.95 | 11 | 24 |
Decision Tree, tuned | 0.95 | 0.95 | 0.95 | 0.95 | 10 | 23 |

| Class (tuned) | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `AFF` | 0.9167 | 0.9167 | 0.9167 | 60 |
| `ARR` | 0.9833 | 0.9833 | 0.9833 | 60 |
| `CHF` | 0.9000 | 0.9000 | 0.9000 | 60 |
| `NSR` | 1.0000 | 1.0000 | 1.0000 | 60 |

**Summary:** ทั้งโมเดล Baseline และ Tuned ทำคะแนนบนชุดทดสอบได้ **0.9500** ทั้ง Accuracy และ Macro F1 เท่ากัน โดยโมเดลที่จูนแล้วลดขนาดต้นไม้ลงเล็กน้อย (ความลึก 11 / 24 ใบ → ความลึก 10 / 23 ใบ) และได้ 5-fold CV accuracy ที่ **0.9729** ขณะที่ Baseline มีอาการ overfitting อ่อน ๆ (train = 1.0000, test = 0.9500)

| Confusion matrix (baseline) | Feature importance (tuned) |
| :---: | :---: |
| ![Confusion matrix](result_plot/06_confusion_matrix_baseline.png) | ![Feature importance](result_plot/05_best_feature_importance.png) |
| **Confusion matrix (baseline)**<br/>`NSR` ถูกครบ 60/60, `ARR` ถูก 59/60; จุดที่สับสนหลักคือ `AFF` กับ `CHF` (สลับกันฝั่งละ 5 ตัวอย่าง) | **Feature importance (tuned)**<br/>แสดงลำดับความสำคัญของฟีเจอร์ ECG (54 ตัว) ที่ใช้แบ่งโหนดในต้นไม้ที่จูนแล้ว |

## Fine-Tuning Decision Tree Parameters

| Parameter | Values tested | Effect on result |
| :--- | :--- | :--- |
| `max_depth` | `4, 6, 8, 10, 12, 15, 20, None` | `10` ให้ค่า CV accuracy สูงสุด (`0.9729`) และช่วยลดความลึกของต้นไม้จาก `11` เหลือ `10` |
| `min_samples_leaf` | `1, 5, 10, 20` | `1` ได้รับเลือกใน GridSearchCV โดยยังคงรักษาคะแนนชุดทดสอบไว้ที่ `0.9500` |
| `min_samples_split` | `2, 10, 20, 50` | `2` ช่วยคงความละเอียดในการแยกกลุ่มย่อยของสัญญาณ ECG |
| `criterion` | `gini`, `entropy` | `gini` ให้ผลลัพธ์ดีที่สุดใน 5-fold CV |

**Best parameters:** `criterion='gini'`, `max_depth=10`, `min_samples_leaf=1`, `min_samples_split=2` (CV accuracy = `0.9729`)

**Conclusion:** การจำกัดความลึกช่วยลดความซับซ้อนของต้นไม้ลงได้เล็กน้อย (24 → 23 ใบ) ส่วนกราฟ `Accuracy vs max_depth` แสดงให้เห็นว่าคะแนน Validation (5-fold) นิ่งแถว ~0.97 ในขณะที่ Train ไต่ขึ้นไปแตะ 1.00

| Accuracy vs max_depth | Baseline vs Tuned |
| :---: | :---: |
| ![Accuracy vs max_depth](result_plot/05_depth_curve.png) | ![Baseline vs Tuned](result_plot/06_compare_models.png) |
| **Accuracy vs max_depth**<br/>Validation นิ่งแถว 0.97 ขณะที่ Train เข้าใกล้ 1.00 เมื่อต้นไม้ลึกขึ้น | **Baseline vs Tuned**<br/>ทั้งสองโมเดลได้ 0.9500 เท่ากันบนชุดทดสอบ แต่ Tuned กระชับกว่า |
ข้อมูลเพิ่มเติมที่อยากให้คุณเช็ก/ส่งเพิ่ม (ถ้าอยากให้เป๊ะ 100%)


