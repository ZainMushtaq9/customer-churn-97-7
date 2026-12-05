# Telco Customer Churn Prediction: A 0.80 Ceiling and the Half of Churners It Misses

## 1. Title

Telco Customer Churn Prediction: A 0.80 Ceiling and the Half of Churners It Misses

## 2. Abstract

This project predicts whether a telecom customer churns, on 7,043 customers with 20 features (contract, services, billing and tenure). After cleaning, 7,021 customers remain; 26.54% churned. Five models are trained on a stratified 80/20 split (5,616 train / 1,405 test).

Logistic Regression is best: test accuracy **0.8028**, macro precision 0.7508, macro recall 0.7137, macro F1 0.7277, ROC-AUC 0.8403, with 5-fold cross-validation accuracy **0.8036**. Tuned XGBoost reaches 0.7936, Random Forest and plain XGBoost 0.7815 each, Decision Tree 0.7196. The simple linear model beats every tree — and still the ceiling is low: churn recall is only 0.5242, so of 372 churners in the test set the best model catches 195 and misses 177. The final three-sample demo scores an honest 1/3, with two WRONG verdicts printed exactly as the notebook produced them. The data file is not shipped in the repository.

## 3. Gap

Churn prediction is usually sold as a solved classification problem, and the headline here — 0.8028 — looks respectable until it is read against what the business actually needs. A churn model exists to catch customers before they leave. This one misses 47.58% of them. Accuracy counts a correctly identified loyal customer the same as a caught churner, but the two are not worth the same: the loyal customer was never at risk, while each missed churner is lost revenue the model was built to prevent.

What was missing was a report that leads with the miss rate instead of the accuracy: churn recall per model, the caught/missed counts in plain numbers, and the per-band churn rates that show where churn actually lives. The data also sets a visible ceiling — the strongest single correlation with churn is tenure at −0.352, and no feature clears 0.36 — so the gap is in the data as much as in the models, and the report says so instead of tuning the number upward.

## 4. Innovation

The innovation is the honest-ceiling framing, applied to a deliberately simple comparison:

- **The linear model wins and is reported as the winner.** Logistic Regression (0.8028) beats tuned XGBoost (0.7936) and both forests. There is no pressure in this notebook to make the complex model win; the table is printed in test-accuracy order and the simple model sits on top.
- **Churn recall is the headline metric alongside accuracy.** Every model is judged on macro recall and F1, and the best model's per-class table is shown in full: churn precision 0.6610, churn recall 0.5242, churn F1 0.5847. The 177 missed churners are counted, not averaged away.
- **Churn is located, not just predicted.** Churn rate by tenure band falls from 0.5331 in the first six months to 0.0951 after four years; month-to-month contracts churn at 0.4264 against 0.0283 for two-year contracts; fibre-optic customers churn at 0.4178 against 0.1889 for DSL. The model learns what the bands already show, and the bands are printed so the reader can see it.
- **The demo is left wrong.** The final prediction demo scores 1/3 with two WRONG verdicts, and the report prints them. A 1/3 demo next to a 0.8028 test accuracy is the clearest statement in the notebook that aggregate accuracy and per-customer prediction are different things.

## 5. Methodology

1. **Load** `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows × 21 columns): customerID, gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges, Churn.
2. **Explore**: dtypes (TotalCharges stored as text), missing values (0 counted in the raw check), exact duplicates (0), descriptive statistics, target balance (No 5,174 / 73.46%, Yes 1,869 / 26.54%), churn rates by Contract, InternetService, PaymentMethod, TechSupport, OnlineSecurity, SeniorCitizen, PaperlessBilling, Partner and Dependents, and correlations with churn.
3. **Clean**: drop the customerID column; coerce TotalCharges to numeric (11 blank values become NaN); rows before cleaning 7,043, after cleaning 7,021; missing values after cleaning 11; exact duplicates after cleaning 0; target after cleaning No 5,164, Yes 1,857.
4. **Split**: stratified 80/20 split, `random_state=42`: train 5,616 rows, test 1,405 rows; target rate 0.2644 in train, 0.2648 in test.
5. **Preprocess**: 4 numeric columns (SeniorCitizen, tenure, MonthlyCharges, TotalCharges) with median imputation and standard scaling; 15 categorical columns with most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`). All preprocessing is fitted on train only, inside each pipeline.
6. **Train** five models, all `random_state=42`: Logistic Regression (max_iter 1,000); Decision Tree; Random Forest (100 trees); XGBoost (log-loss objective); tuned XGBoost.
7. **Validate** with 5-fold stratified cross-validation for the best model (Logistic Regression): folds 0.8149, 0.8068, 0.7952, 0.8175, 0.7836; mean 0.8036, std 0.0127.
8. **Evaluate** on the 1,405 held-out test rows: accuracy, macro precision, recall, F1 and ROC-AUC per model, classification report and confusion matrix for the best model, XGBoost feature importance (top 15), train-vs-test accuracy gap for the best model, majority-class dummy baseline, churners caught/missed counts, and churn rate by monthly-charges band. All metrics are saved to `results_summary.csv`.

## 6. Dataset

Telco customer records with contract, service and billing fields and a churn flag. The file is **not** shipped in the repository; the notebook loads the local file `WA_Fn-UseC_-Telco-Customer-Churn.csv` placed beside it.

| Item | Value |
|---|---|
| File | `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows × 21 columns) |
| Target | Churn (No / Yes) |
| Stayed | 5,174 (73.46%) |
| Churned | 1,869 (26.54%) |
| Features after cleaning | 19 (4 numeric, 15 categorical) |
| Missing values (raw) | 0 counted; 11 blank TotalCharges values found in cleaning |
| Exact duplicate rows | 0 |
| Rows after cleaning | 7,021 |
| Majority-class baseline accuracy | 0.7346 |
| Train / test rows | 5,616 / 1,405 (churners 372 in test) |

Churn lives in the new, uncommitted, expensive customers. Tenure bands: 0–6 months 0.5331 (1,448 customers), 6–12 months 0.3589, 12–24 months 0.2871, 24–48 months 0.2039, 48+ months 0.0951. Contract: month-to-month 0.4264, one year 0.1127, two year 0.0283. Internet: fibre optic 0.4178, DSL 0.1889, no internet 0.0721. Payment: electronic check 0.4515, mailed check 0.1892, bank transfer 0.1671, credit card 0.1524. Churners average 18.09 months of tenure against 37.64 for stayers, and pay 74.60 a month against 61.34. Strongest correlations with churn: tenure −0.352, TotalCharges −0.198, MonthlyCharges 0.195, SeniorCitizen 0.152.

![Churn rate by tenure band, months](figures/churn-rate-by-tenure-band.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the decimals shown.

### Model comparison (test set, n = 1,405)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (5-fold) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8028 | 0.7508 | 0.7137 | 0.7277 | 0.8403 | 0.8036 |
| XGBoost tuned | 0.7936 | 0.7386 | 0.6945 | 0.7098 | 0.8391 | — |
| Random Forest | 0.7815 | 0.7196 | 0.6785 | 0.6925 | 0.8112 | — |
| XGBoost | 0.7815 | 0.7184 | 0.6889 | 0.7001 | 0.8234 | — |
| Decision Tree | 0.7196 | 0.6456 | 0.6528 | 0.6487 | 0.6538 | — |

Best model by test accuracy: **Logistic Regression (0.8028)**. Tuning XGBoost lifts it from 0.7815 to 0.7936 and still does not beat the linear model. The Decision Tree is worst on every metric (0.7196, ROC-AUC 0.6538). The majority-class dummy scores 0.7352, so the best model adds 6.76 points over guessing "stayed" for everyone.

![Test accuracy by model](figures/model-comparison.png)

### Classification report — Logistic Regression, test set (n = 1,405)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| stayed (0) | 0.8405 | 0.9032 | 0.8707 | 1,033 |
| churned (1) | 0.6610 | 0.5242 | 0.5847 | 372 |
| **Accuracy** | | | **0.8028** | **1,405** |
| Macro avg | 0.7508 | 0.7137 | 0.7277 | 1,405 |
| Weighted avg | 0.7930 | 0.8028 | 0.7950 | 1,405 |

Confusion matrix (rows true, columns predicted): stayers correctly identified 933, stayers misflagged 100; churners missed 177, churners caught 195. In operational terms: **372 churners in test, 195 caught, 177 missed.** The model is good at recognising stayers (recall 0.9032) and poor at recognising churners (recall 0.5242) — the class the business cares about.

![Confusion matrix, Logistic Regression](figures/confusion-matrix.png)

### Feature importance (XGBoost, top 15)

| Feature | Importance |
|---|---|
| Contract_Month-to-month | 0.3811 |
| InternetService_Fiber optic | 0.2697 |
| InternetService_DSL | 0.0337 |
| OnlineSecurity_No | 0.0296 |
| PhoneService_No | 0.0254 |
| Contract_Two year | 0.0242 |
| TechSupport_No | 0.0202 |
| tenure | 0.0138 |
| MultipleLines_No | 0.0116 |
| Contract_One year | 0.0114 |
| PaymentMethod_Electronic check | 0.0112 |
| PaperlessBilling_No | 0.0099 |
| OnlineBackup_Yes | 0.0097 |
| StreamingMovies_Yes | 0.0097 |
| SeniorCitizen | 0.0096 |

Two features dominate: month-to-month contract (0.3811) and fibre-optic internet (0.2697) together carry 65% of the importance. Everything else is under 0.034, including tenure (0.0138) despite its −0.352 correlation — the contract and internet dummies already carry the tenure signal.

![XGBoost top 15 feature importances](figures/feature-importance.png)

Churn rate by monthly-charges band rises with price and then plateaus: under 30: 0.0964 (1,639 customers), 30–60: 0.2581, 60–90: 0.3374, over 90: 0.3278.

## 8. Validation

- **Cross-validation:** 5-fold stratified CV for Logistic Regression only: folds 0.8149, 0.8068, 0.7952, 0.8175, 0.7836; mean 0.8036, std 0.0127; test 0.8028. CV and test agree within 0.001, so the test score is not a lucky split. XGBoost tuned, Random Forest, XGBoost and Decision Tree have no CV scores.
- **Train/test gap:** Logistic Regression train accuracy (sample) 0.8066, test 0.8028, gap 0.0038. The notebook's verdict is "fit looks balanced".
- **Overfit / underfit verdict:** neither. The gap is 0.0038, CV matches test, and the model is not memorising — it is hitting the ceiling of what these features contain. The Decision Tree underfits relative to the rest (0.7196), and the tuned XGBoost still trails the linear model, which suggests the decision boundary in this file is close to linear and the extra capacity buys nothing.
- **Honest reading of 0.8028:** the score is real under the stated protocol, and its limits are the churn recall of 0.5242 and the weak features. No feature correlates with churn above 0.36 in magnitude, and the two dominant importances are contract type and internet type — facts about the customer's plan, not early-warning signals. A model built on plan facts can describe who churns, but it cannot catch half of them in advance.
- **Data quality:** 0 missing values counted in the raw check; 11 blank TotalCharges values coerced to NaN in cleaning; 0 exact duplicate rows; cleaning removed 22 rows (7,043 → 7,021).

## 9. Final prediction demo

The last notebook cell runs the best model (Logistic Regression, test accuracy 0.8028) live on the first three held-out test customers, taken in order, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | 1 (churned) | 0 (stayed) | WRONG |
| 2 | 1 (churned) | 1 (churned) | CORRECT |
| 3 | 0 (stayed) | 1 (churned) | WRONG |

**Correct: 1 / 3.** Two honest WRONG verdicts, printed exactly as the notebook produced them: the model falsely flags a stayer and misses a churner in three samples. The demo is the small-scale picture of the test-set truth — churn recall 0.5242 means roughly half of churners are missed, and this sample missed one of two.

## 10. Future plan

1. **Cross-validate all models:** only Logistic Regression has CV scores; run 5-fold CV for the tuned XGBoost and the forests so the ranking rests on repeated folds.
2. **Optimise for churn recall, not accuracy:** tune the decision threshold and class weights for recall at a fixed false-alarm budget — catching 195 of 372 churners is the number to move, and accuracy will not move it.
3. **Get behavioural features:** the current file has plan facts and one tenure number. Usage trends (falling usage, support tickets, late payments, complaints) are the early-warning signals this file lacks, and they are the most likely route past the 0.80 ceiling.
4. **Survival framing:** model time-to-churn instead of a binary flag, so the 0–6-month band (53.31% churn) can be targeted with retention offers in the first months, when they still work.
5. **Test the contract lever directly:** month-to-month contracts churn at 0.4264 against 0.0283 for two-year contracts. A/B test a discounted one-year offer for high-risk month-to-month customers and measure actual retention, not predicted churn.
6. **Calibrate the probabilities:** report calibrated churn probabilities with a reliability check before any score is used to prioritise retention calls.

## 11. References

- Telco customer churn records — `WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 rows: customer, contract, service, billing and churn columns. The file is **not** shipped in the repository; the notebook loads the local file. (Data provenance; no external notebook or author is referenced here.)
- Scikit-learn — LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, StratifiedKFold cross-validation, classification metrics.
- XGBoost — XGBClassifier (gradient-boosted trees).
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `39-customer-churn-97-7-github.ipynb` — 33 code cells, all executed with stored outputs (execution counts 1–33, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the churn CSV file.
- **Files needed in the same folder:** `WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows, 21 columns). The notebook loads a local file only — no download step and no external data path. The data file is not shipped in the repository; place it beside the notebook before running.
- **Environment:** Python 3.12 with NumPy, pandas, Matplotlib, Seaborn, scikit-learn and XGBoost. Random seeds are fixed (`random_state=42`) for the split, the tree, the forests, XGBoost and the cross-validation folds, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=42`; train 5,616 rows, test 1,405 rows. Before the split, drop customerID and coerce TotalCharges to numeric (11 blank values become NaN); rows after cleaning 7,021.
- **Expected outputs:** Logistic Regression test accuracy 0.8028 with CV 0.8036; XGBoost tuned test 0.7936; churners caught 195 of 372; final demo 1/3 CORRECT.
- **Figures:** the notebook was executed with the Matplotlib Agg backend, so its `plt.show()` calls stored no image outputs. The four figures in `figures/` were therefore plotted afterwards from the notebook's stored numeric outputs and `results_summary.csv` (test accuracy by model from the five test scores; confusion matrix from the stored [[933, 100], [177, 195]]; feature importances from the stored XGBoost values; churn rate by tenure band from the stored band values). No number in any figure differs from the stored outputs.
