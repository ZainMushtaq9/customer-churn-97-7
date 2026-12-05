# Telco Customer Churn Prediction: A 0.80 Ceiling and the Half of Churners It Misses

Predict whether a telecom customer churns, on 7,043 customers — Logistic Regression beats every tree model, and still misses nearly half the churners.

## Results

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (5-fold) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8028 | 0.7508 | 0.7137 | 0.7277 | 0.8403 | 0.8036 |
| XGBoost tuned | 0.7936 | 0.7386 | 0.6945 | 0.7098 | 0.8391 | — |
| Random Forest | 0.7815 | 0.7196 | 0.6785 | 0.6925 | 0.8112 | — |
| XGBoost | 0.7815 | 0.7184 | 0.6889 | 0.7001 | 0.8234 | — |
| Decision Tree | 0.7196 | 0.6456 | 0.6528 | 0.6487 | 0.6538 | — |

- Test set: **1,405 held-out customers** with **372 churners**: the best model catches **195** and misses **177** (churn recall 0.5242).
- The simple linear model beats tuned XGBoost (0.7936) and both forests — the decision boundary in this file is close to linear.
- Churn concentrates in new customers: tenure 0–6 months churns at 0.5331 against 0.0951 after four years; month-to-month contracts at 0.4264 against 0.0283 for two-year contracts.
- Final live demo in the notebook: **1/3 CORRECT**, with two honest WRONG verdicts printed exactly as produced.

## Data

Telco customer records in `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows): contract, services, billing and tenure fields, with a churn flag. After cleaning, 7,021 customers remain; 26.54% churned. The file is **not** shipped in the repository — place it beside the notebook before running. Exact duplicates 0; 11 blank TotalCharges values found in cleaning.

![Test accuracy by model](figures/model-comparison.png)

![Confusion matrix, Logistic Regression](figures/confusion-matrix.png)

![XGBoost top 15 feature importances](figures/feature-importance.png)

![Churn rate by tenure band, months](figures/churn-rate-by-tenure-band.png)

## Files

- `39-customer-churn-97-7-github.ipynb` — the full analysis, 33 code cells, executed with stored outputs (0 errors).
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's plot outputs: churn-rate-by-tenure-band.png, confusion-matrix.png, feature-importance.png, model-comparison.png.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Place `WA_Fn-UseC_-Telco-Customer-Churn.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
