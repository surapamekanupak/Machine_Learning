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




