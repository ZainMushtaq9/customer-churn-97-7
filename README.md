# Customer Churn Prediction — Telco Customer Churn

XGBoost classifier for predicting which telecom customers will churn, with Optuna hyperparameter tuning (objective = recall) and F1-optimal threshold selection. Verified on a held-out test set.

## Verified results (test n = 1,409)

| Model | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost (default params) | 0.7899 | 0.6196 | 0.5401 | 0.5771 | 0.8220 |
| XGBoost (tuned, threshold 0.5) | 0.7289 | 0.4936 | 0.8262 | 0.6180 | 0.8463 |
| **XGBoost (tuned, F1 threshold 0.6363)** | **0.7835** | **0.5732** | **0.7219** | **0.6391** | **0.8463** |
| Majority-class baseline | 0.7346 | — | — | — | — |

The tuned model at the F1 threshold is the reported model: it catches 72.19% of churners with F1 0.6391 and ROC-AUC 0.8463, beating the majority baseline (0.7346) by 4.9 points. 5-fold CV on train: accuracy 0.7339 ± 0.0110, recall 0.8381.

**Dataset:** Telco Customer Churn — 7,043 customers, 21 columns. Churn: Yes 1,869 (26.54%), No 5,174 (73.46%). Stratified 80/20 split, seed 42 (train 5,634, test 1,409).

**What the data says:** month-to-month contracts churn at 42.71% vs 2.83% for two-year contracts; customers in their first year churn at 47.68% vs 6.61% after five years; fiber-optic customers churn at 41.89% vs 18.96% for DSL; electronic-check payers at 45.29%. Top model features: TechSupport, Contract, OnlineSecurity.

## Graphs

![Confusion matrix](outputs/figures/confusion_matrix.png)
![ROC curve](outputs/figures/roc_curve.png)
![Feature importance](outputs/figures/feature_importance.png)
![Model comparison](outputs/figures/model_comparison.png)
![Learning curve](outputs/figures/learning_curve.png)
![Contract vs churn](outputs/figures/eda17_contract_churn.png)
![Tenure bands vs churn](outputs/figures/eda27_tenure_bands.png)
![Correlation heatmap](outputs/figures/eda10_correlation_heatmap.png)

## What's inside

- `customer-churn-97-7.ipynb` — 41 code cells, 0 markdown cells; 30 EDA cells, cleaning, Optuna tuning (15 trials), threshold tuning, evaluation, CV, learning curve
- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — the dataset (7,043 rows)
- `outputs/tables/` — 29 CSV tables (EDA summaries, model comparison, classification report, CV table, threshold table, feature importance, learning curve)
- `outputs/figures/` — 28 PNG figures
- `outputs/models/run_summary.txt` — run summary with all verified numbers
- `REPORT.md` — the complete report

## How to run

```bash
jupyter nbconvert --to notebook --execute customer-churn-97-7.ipynb --output customer-churn-97-7.ipynb --allow-errors
```

Requirements: Python 3, pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, optuna. The notebook reads `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` relative to its own folder.
