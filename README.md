# Water Quality Prediction and Analysis (VOIS AICTE Batch 2, 2026–27)

An end-to-end machine learning project that cleans and analyzes physicochemical water-quality measurements (`water_potability.csv`) and trains classification models to predict drinking-water **`Potability`** (`0` = Non-Potable, `1` = Potable).

---

## Folder Structure

```text
WaterQualityPrediction/
├── data/
│   └── water_potability.csv          # Raw Kaggle Water Potability dataset (3,276 rows x 10 columns)
├── scripts/
│   └── water_quality_prediction.py   # End-to-end standalone Python training & evaluation script
├── notebooks/
│   └── WaterQuality_Prediction.ipynb # Executed Jupyter Notebook with all outputs and charts
├── models/
│   ├── logistic_regression.pkl       # Trained Logistic Regression pipeline
│   ├── decision_tree.pkl             # Tuned Decision Tree pipeline
│   ├── random_forest.pkl             # Tuned Random Forest pipeline
│   └── best_model.pkl                # Best pipeline selected by Test F1 (Decision Tree Tuned)
├── outputs/
│   ├── missing_values.png            # Missing value count & percentage bar chart
│   ├── class_balance.png             # Potability class countplot
│   ├── distributions.png             # Feature histograms + KDE overlays by class
│   ├── boxplots.png                  # Feature boxplots by Potability
│   ├── correlation_heatmap.png       # Pearson correlation matrix heatmap
│   ├── confusion_matrices.png        # Test-set confusion matrices for all 3 models
│   ├── feature_importance.png        # Gini feature importance charts (DT & RF)
│   └── model_comparison.csv          # Test & CV metrics sorted by Test F1
├── requirements.txt
└── README.md
```

---

## Dataset Summary (Measured Directly from `water_potability.csv`)

- **Dimensions:** 3,276 rows × 10 columns (`0` exact duplicate rows)
- **Missing Values:**
  - `Sulfate`: 781 (`23.84%`)
  - `ph`: 491 (`14.99%`)
  - `Trihalomethanes`: 162 (`4.95%`)
  - Remaining 6 features + `Potability`: `0` missing (`0.00%`)
  - Rows with at least one missing value: 1,265 (`38.61%`)
- **Target Class Balance (`Potability`):**
  - `0` (Non-Potable): 1,998 (`60.99%`)
  - `1` (Potable): 1,278 (`39.01%`)
- **Split & Leakage Prevention:** 80% Train (`2,620` samples) / 20% Test (`656` samples), stratified (`random_state=42`). Median imputation (`SimpleImputer(strategy="median")`) and feature scaling (`StandardScaler`) sit strictly inside each scikit-learn `Pipeline` so no test-set statistics leak into training.

---

## How to Install and Run

1. Navigate into the project directory:
   ```bash
   cd WaterQualityPrediction
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the standalone Python script:**
   ```bash
   python scripts/water_quality_prediction.py
   ```
   This regenerates all charts in `outputs/`, `outputs/model_comparison.csv`, and all `.pkl` pipelines in `models/`.
4. **Run the Jupyter Notebook (interactive or headless):**
   ```bash
   jupyter notebook notebooks/WaterQuality_Prediction.ipynb
   ```
   Or execute in place from the command line:
   ```bash
   cd notebooks
   jupyter nbconvert --to notebook --execute --inplace WaterQuality_Prediction.ipynb
   ```

### Loading `models/best_model.pkl` for Inference

```python
import joblib
import pandas as pd

model = joblib.load("models/best_model.pkl")
sample = pd.DataFrame([{
    "ph": 7.15, "Hardness": 195.0, "Solids": 20500.0,
    "Chloramines": 7.25, "Sulfate": 332.0, "Conductivity": 420.0,
    "Organic_carbon": 14.0, "Trihalomethanes": 66.0, "Turbidity": 3.90,
}])
pred = model.predict(sample)[0]
probs = model.predict_proba(sample)[0]
print(f"Predicted Potability: {pred}, Probabilities: {probs}")
```

---

## Model Comparison Results (from `outputs/model_comparison.csv`, `n = 656` Test Samples)

All models use `SimpleImputer(strategy="median") -> StandardScaler() -> Classifier(class_weight="balanced")` with `random_state=42`.

| Model | CV_F1 | Accuracy | Precision | Recall | F1 | ROC_AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree (Tuned)** | **0.5348** | 0.6006 | 0.4901 | **0.5820** | **0.5321** | 0.6297 |
| Random Forest (Tuned) | 0.5233 | **0.6265** | **0.5228** | 0.4922 | 0.5070 | **0.6563** |
| Logistic Regression | 0.4155 | 0.5244 | 0.4146 | 0.5312 | 0.4658 | 0.5474 |

- **Best Model:** **Decision Tree (Tuned)** (`max_depth=None`, `min_samples_leaf=10`, `min_samples_split=2`), chosen by highest **Test F1 (`0.5321`)**, highest **CV F1 (`0.5348`)**, and highest **Recall (`0.5820`)** on potable samples (`149/256` detected). **Random Forest (Tuned)** achieves higher Accuracy (`0.6265`), Precision (`0.5228`), and ROC-AUC (`0.6563`), reflecting a precision-versus-recall trade-off at the default `0.50` threshold.
- **Top 3 Features:**
  - *Decision Tree (Tuned):* **`ph`** (`0.202`), **`Chloramines`** (`0.142`), **`Hardness`** (`0.141`)
  - *Random Forest (Tuned):* **`Sulfate`** (`0.173`), **`ph`** (`0.173`), **`Hardness`** (`0.122`)

---

## Important Limitations

- **Modest predictive scores & overlapping classes:** Best Test F1 is `0.5321` and best ROC-AUC is `0.6563`, as marginal physicochemical distributions overlap substantially between classes and linear correlations with `Potability` are near zero (`-0.0300` to `+0.0337`).
- **Modest dataset size & missing context:** 3,276 rows without geographic location, water source type, or sampling date/seasonality.
- **Imputed missingness:** `Sulfate` (23.84%), `ph` (14.99%), and `Trihalomethanes` (4.95%) are heavily missing and imputed with training medians.
- **Unmeasured biological & toxic hazards:** Bacteria (*E. coli*, coliforms), viruses, and heavy metals (lead, arsenic, mercury) are not measured, and dataset labels may not align with WHO or BIS (IS 10500) drinking-water standards.
- **Screening aid only:** Model predictions are strictly a preliminary screening aid and **NOT proof of safe drinking water**. Official certified laboratory testing is always required before human consumption.
