# Loan Default Prediction: Lending Club

Predict whether a loan will be **repaid** (`Fully Paid`) or **default** (`Charged Off`) from the information known when the loan was issued.
Data Mining course project, University of Hail.

## Dataset
- Kaggle Lending Club loans, file `lending_club_loan_two.csv` (not included in this repo because of its size).
- 396,030 loans, 27 columns.
- Classes: **Fully Paid 318,357 (80.39%)**, **Charged Off 77,673 (19.61%)**. The majority-class baseline accuracy is 0.8039.

## Notebook
`lending_club_loan_part1_7.ipynb` (runs top to bottom on Google Colab, CPU only). Copy the CSV to your Google Drive (My Drive) first.

| Part | Content |
|---|---|
| 1 | Setup and data loading |
| 2 | Data inspection (shape, types, missing values, class counts, baseline) |
| 3 | Exploratory data analysis |
| 4 | Preprocessing (encoding, 67/33 stratified split, median imputation, scaling) |
| 5 | 10 models: Logistic Regression, Naive Bayes, KNN, Decision Tree, Random Forest, AdaBoost, HistGradientBoosting, XGBoost, LightGBM, MLP |
| 6 | Improvement: Optuna tuning, soft voting, decision thresholds (F1, accuracy, cost), SHAP |
| 7 | Feature engineering (credit history age, income ratios, missing flags), ablation, PR-AUC, 5-fold CV |

## Method notes
- Split 67% train / 33% test, stratified, `random_state=101` (same style as the Kaggle reference notebook).
- 15% of the training data is a validation set. Tuning and threshold choice use only the validation set; the test set is used only to report results.
- Positive class = default (`Charged Off`).

## Final results (test set, LightGBM, Part 7)

| Decision rule | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| threshold 0.50 | 89.08% | 0.932 | 0.478 | 0.632 |
| threshold 0.32 (best F1 on validation) | 87.48% | 0.697 | 0.640 | 0.667 |

ROC-AUC = 0.9105. The notebook saves its results in `results_part5.csv`, `results_part6.csv` and `results_part7.csv`.

## An unusual pattern in the data
The zip code (last 5 characters of `address`) has only 10 distinct values. Three of them have a 100% default rate (33,358 loans) and three have 0% (136,697 loans); the other four are close to the average (about 19.5%). A zip-code-only rule already reaches about 88.8% accuracy, so most of the accuracy comes from this pattern. Without the zip-code features the same model reaches only about 80.8% accuracy (AUC 0.727). The zip code is kept as a feature so the results are comparable with the Kaggle reference notebook; this pattern is unlikely in real loan data, so the numbers should be read with that in mind.
