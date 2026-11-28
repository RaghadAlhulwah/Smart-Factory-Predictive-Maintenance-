# Smart Factory Predictive Maintenance — Apache Spark & Scala

An end-to-end distributed **Big Data & Predictive Maintenance** pipeline built with **Apache Spark** and **Scala**. This project processes 100,000 Industrial IoT (IIoT) sensor telemetry records to uncover operational anomalies, analyze failure patterns via Core RDDs and Spark SQL, and classify specific equipment failure modes using a class-weighted **Random Forest Classifier** in Spark MLlib.

---

## Team & Supervision

- **Team Members:** Raghad Alhulwah & Danah Alaskar 
- **Supervised By:** Dr. Majdah Alshehri
- **Institution:** Department of Information Technology, College of Computer & Information Sciences, King Saud University

---

## Tech Stack

- **Big Data Engine:** Apache Spark (Core RDDs, Spark SQL, Spark MLlib)
- **Language:** Scala (`spark-shell`)
- **Dataset:** `ai_smart_manufacturing_predictive_maintenance.csv` (100,000 records, 5,000 machines, 72 attributes)

---

## Project Architecture

1. **Data Preprocessing (Spark DataFrames & ML Transformers)**
   - Drops null records and duplicate `monitoring_id` entries; validates physical sensor bounds (`temperature_c` in `[-20°C, 150°C]`, non-negative `pressure_bar` and `rotational_speed_rpm`).
   - Integrates factory regional metadata via left-outer join and parses native timestamps.
   - Encodes categorical `failure_type` labels (`0.0–6.0`) using `StringIndexer`, assembles sensor vectors (`temperature_c`, `vibration_mm_s`, `pressure_bar`) with `VectorAssembler`, and normalizes values to `[0.0, 1.0]` using `MinMaxScaler`.
2. **Core RDD Analytics (10 Transformations + 10 Actions)**
   - Audits min/max normalization bounds and uncovers severe class imbalance: **98.53% Normal (`98,528` records)** vs. **1.47% Failures (`1,472` records)**.
3. **Spark SQL Analytics (10 Analytical Queries)**
   - Registers the preprocessed dataset as the temporary relational view `telemetry`.
   - Identifies high-risk equipment (`MCH-02971` at **20.00%** failure rate; `MCH-04747` at **0.8077** average scaled temperature), temporal peaks (**35 failures on 2026-01-16**; **1.83% failure rate at Hour 22**), and sensor-to-failure signatures.
4. **Machine Learning (Spark MLlib Random Forest)**
   - Splits data **80% Training (`80,087`) / 20% Testing (`19,913`)** (`seed = 42L`).
   - Applies inverse frequency `classWeight` to counter class imbalance and trains a 50-tree `RandomForestClassifier` (`maxDepth = 10`).

---

## Key Findings & Results

### Sensor-to-Failure Signatures (Spark SQL)

| Class | Failure Mode | Avg Temperature (`feature_0`) | Avg Vibration (`feature_1`) | Avg Pressure (`feature_2`) |
| :---: | :--- | :---: | :---: | :---: |
| `0.0` | No Failure (Normal) | 0.5445 | 0.5127 | 0.5431 |
| `1.0` | Pressure Failure | 0.5057 | 0.4816 | **0.7029** |
| `2.0` | Bearing Failure | 0.5220 | **0.7237** | 0.5349 |
| `6.0` | Overheating | **0.7207** | 0.4656 | 0.5169 |

### Machine Learning Evaluation (Test Set: 19,913 Records)

| Evaluation Metric | Score |
| :--- | :---: |
| **Weighted Precision** | **97.16%** |
| **Weighted F1-Score** | **62.64%** |
| **Overall Accuracy** | **46.49%** |
| **Weighted Recall** | **46.49%** |

- **Balanced Sensor Feature Importance:** Vibration (`34.10%`), Temperature (`33.39%`), and Pressure (`32.51%`).
- **Single-Sensor Minority Recall:** Bearing Failure (`35.4%`), Overheating (`31.6%`), and Pressure Failure (`27.8%`).

---

## Repository Structure

```text
Smart_Factory_Predictive_Maintenance/
├── code/
│   └── PredictiveMaintenance_Pipeline.scala
├── data/
│   └── ai_smart_manufacturing_predictive_maintenance.csv
├── presentation/
│   └── Smart_Factory_Predictive_Maintenance_Slides.pdf
├── report/
│   └── Final_Report.pdf
├── results/
│   └── Results_CSV/
└── README.md
```

---

## How to Run

1. Install **Apache Spark** and **Java (JDK 17/21)**.
2. Place `ai_smart_manufacturing_predictive_maintenance.csv` in the same directory where you launch `spark-shell`.
3. Run the unified pipeline script:

```bash
spark-shell
```

```scala
:load PredictiveMaintenance_Pipeline.scala
```