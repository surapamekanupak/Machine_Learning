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

## Experimental Results
* **`Dataset & Feature`** : โหลดข้อมูลการใช้ไฟจำนวน 15000 แถว ครอบคลุมมิเตอร์ 21 เครื่อง(LCLid)   
                        และสกัดออกมาเป็นฟีเจอร์พฤติกรรมการใช้ไฟและความแปรปรวน 9 ตัว
* **`Clustering`( k=2 เทียบกับ k=3 )** :
  * **k=2** : ได้ค่า `Silhouette Score` ที่ 0.4673 (Davies-Bouldin: 1.0716, Calinski-Harabasz: 11.9709)   
            สามารถแบ่งกลุ่มผู้ใช้ออกเป็น 2 กลุ่ม คือกลุ่มที่ใช้ไฟปกติ 17 เครื่อง(ใช้ไฟเฉลี่ย ~9.82 หน่วย/วัน)และกลุ่มที่ใช้ไฟสูง 4 เครื่อง(ใช้ไฟเฉลี่ย ~25.07 หน่วย/วัน)   
  * **k=3** : ได้ค่า `Silhouette Score` ลดลงเล็กน้อยมาอยู่ที่ 0.4298 (Davies-Bouldin: 0.6781, Calinski-Harabasz: 13.0031)   
            เนื่องจากมีการแยกมิเตอร์ที่มีจำนวนวันเก็บข้อมูลน้อยกว่าเครื่องอื่น(326 วัน)ออกมาเป็นกลุ่มที่ 3 เพียงลำพัง 1 เครื่อง
* **`Tuning & Stability`** :
  * เมื่อใช้ `StandardScaler` ที่ k=2 ค่าพารามิเตอร์ที่เหมาะสมคือ init="k-means++", n_init=20, max_iter=300 และ algorithm="lloyd"   
    ซึ่งให้ค่า `Silhouette` ที่ 0.4673 และมีค่าส่วนเบี่ยงเบนมาตรฐาน(std) เท่ากับ 0.00 เมื่อทดสอบข้าม 10 random seeds แสดงถึงความเสถียรของผลลัพธ์
  * เมื่อเปรียบเทียบ `Scaler` ทั้งหมดที่ k=2 พบว่า `RobustScaler` ได้ค่า `Silhouette` สูงสุดถึง 0.7348 และมีค่า `Davies-Bouldin` ต่ำสุดที่ 0.1537   
    เนื่องจากช่วยลดผลกระทบจากมิเตอร์ที่มีค่าโดดหรือมีจำนวนวันเก็บข้อมูลไม่ครบช่วงได้ดีกว่า
