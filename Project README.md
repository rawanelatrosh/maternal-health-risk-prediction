# Maternal Health Risk Prediction Using Machine Learning Algorithms

**Machine Learning Course Project**  
Faculty of Computers and Information — Artificial Intelligence Engineering Department  
Mansoura University

---

## Authors
- **Rawan Ayman Abdellatif Ahmed**
- **Salma Mokhtar Saad**

## Academic Supervision
- **Dr. Sara El-Metwally**
- **Eng. Mahmoud Abbas**

---

## Project Overview
This project explores a supervised multi-class classification approach to predict maternal health risk levels (`low risk`, `mid risk`, `high risk`) from physiological and metabolic measurements. Using the supplied dataset and Python implementation, three machine learning algorithms are trained, evaluated, and compared:
1. **Multinomial Logistic Regression**
2. **K-Nearest Neighbors (KNN)**
3. **Random Forest Classifier**

> **Note:** This work is an academic coursework experiment and is **not** intended for clinical diagnosis, triage, or real-world medical decision-making without external validation and clinical review.

---

## Dataset Description (`Mathernal_Risk.csv`)
- **Original size:** 6,103 rows × 11 columns (2 identifier columns, 8 numerical predictors, 1 categorical target).
- **Cleaned size:** 6,080 rows × 9 columns (8 features + 1 target) with **0 missing values**.

### Input Features
| Renamed Column | Original Description |
| :--- | :--- |
| `Age` | Patient age |
| `BodyTemp` | Body temperature (`°F`) |
| `HeartRate` | Heart rate (`bpm`) |
| `SystolicBP` | Systolic blood pressure (`mmHg`) |
| `DiastolicBP` | Diastolic blood pressure (`mmHg`) |
| `BMI` | Body mass index (`kg/m²`) |
| `HbA1c` | Blood glucose (`HbA1c`) |
| `FastingGlucose` | Fasting blood glucose |

### Target Variable (`RiskLevel`)
Originally named `Status`, encoded using `LabelEncoder`:
- `high risk` = `0` (2,039 records — 33.54%)
- `low risk` = `1` (1,998 records — 32.86%)
- `mid risk` = `2` (2,043 records — 33.60%)

---

## Data Preprocessing Pipeline
Implemented in `abbas.py`:
1. Strip whitespace from column names.
2. Drop identifier columns (`Patient ID`, `Name`).
3. Remove exact duplicate rows (6,103 → 6,102).
4. Rename columns to concise names for readability.
5. Apply rule-based filtering (6,102 → 6,080):
   - `Age <= 100`
   - `BodyTemp >= 86`
   - `DiastolicBP >= 30`
   - `SystolicBP > DiastolicBP`
6. Encode `RiskLevel` with `LabelEncoder`.
7. Split into **80% training (4,864)** and **20% testing (1,216)** sets using stratified sampling (`random_state=42`).
8. Apply `StandardScaler` (fitted on training data only) for Logistic Regression and KNN; Random Forest uses original feature scales.

---

## Exploratory Data Analysis (EDA)
The script generates:
- Class distribution count plot (`RiskLevel`).
- Pearson correlation heatmap across all 8 numerical predictors.
- Scatter plot of `SystolicBP` vs. `DiastolicBP` colored by risk level.

---

## Results Summary (Held-Out Test Set, $N = 1,216$)

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 57.15% | 56.94% | 57.15% | 56.38% | 56.45% |
| **KNN ($k = 1$)** | 94.49% | 94.59% | 94.49% | 94.49% | 94.51% |
| **Random Forest** | **98.77%** | **98.78%** | **98.77%** | **98.77%** | **98.77%** |

### Key Findings
- **Random Forest** (`n_estimators=100`, `random_state=42`) achieved the best performance across all metrics, correctly classifying **1,201 / 1,216** test records.
- Top features by impurity-based importance in Random Forest: **SystolicBP** (`0.2302`), **HeartRate** (`0.1710`), **BodyTemp** (`0.1299`), and **DiastolicBP** (`0.1161`).
- **KNN** with $k=1$ (selected via 5-fold stratified cross-validation on the training set) achieved **94.49%** accuracy (**1,149 / 1,216**).
- **Logistic Regression** (`max_iter=1000`, `class_weight='balanced'`) achieved **57.15%** accuracy (**695 / 1,216**), indicating non-linear class boundaries in the feature space.

---

## Repository Contents
- `Maternal_Health_Risk_Paper.pdf` — Full project research paper and experimental analysis.
- `Mathernal_Risk.csv` — Dataset file.
- `abbas.py` / `abbas.py.pdf` — Python source code for preprocessing, EDA, model training, and evaluation.
- `README.md` — Project documentation.

---

## How to Run the Code
1. Install the required Python libraries:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```
2. Update the `csv_path` variable inside `abbas.py` to point to your local copy of `Mathernal_Risk.csv`.
3. Run the script:
   ```bash
   python abbas.py
   ```
