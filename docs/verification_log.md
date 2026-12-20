
# Verification Log

This document records the verification commands, observed results, and implementation checks performed during project development.

## 2026-12-18: Initial Project Setup

### Environment Verification

Commands:

```powershell
python --version
python -c "import numpy, pandas; print('NumPy:', numpy.__version__); print('Pandas:', pandas.__version__)"
git --version
```

Observed results:

| Component | Version |
|---|---|
| Python | 3.12.12 |
| NumPy | 2.4.2 |
| pandas | 3.0.1 |
| Git | 2.56.1.windows.2 |

Status: PASSED

### Dataset Availability

Command:

```powershell
Get-ChildItem .\data
```

Verified files:

- generate_data.py
- orders.csv
- customers.csv
- restaurants.csv
- interactions.csv
- tickets.csv
- anomaly_truth.csv
- help_center.json
- golden_set.json

Status: PASSED

### Preliminary Orders Dataset Inspection

| Verification | Observed Result |
|---|---:|
| Raw dataset rows | 12400 |
| Dataset columns | 16 |
| Exact duplicate rows | 400 |
| Missing distance values | 493 |
| Missing preparation time values | 376 |
| Missing rider load values | 376 |
| Literal NA weather values | 246 |
| Non-positive item counts | 25 |
| Negative distance values | 15 |

Status: PASSED

The preliminary inspection confirmed the presence of deliberate data quality issues. Data cleaning and validation will be performed in Part A.

### Git Repository Initialization

Command:

```powershell
git init -b main
```

Observed result: Local Git repository initialized successfully on the main branch.

Status: PASSED

## 2026-12-18: Repository Publication and Dependency Verification

### Initial Repository Publication

Commands:

```powershell
git commit -m "chore: initialize capstone project with synthetic datasets"
gh repo create zomato-order-intelligence-platform --public --source=. --remote=origin --push
```

Observed results:

- Initial commit: 6633f63
- Branch: main
- Public repository created successfully.
- Official generator and all eight generated datasets committed.
- Local main branch connected to origin/main.

Status: PASSED

### Dependency File Correction

The initial requirements.txt accidentally contained non-dependency text. During correction, an incorrect pandas version was also introduced.

The local and remote branches subsequently diverged. Both histories were reconciled through a merge, preserving the existing commits.

Merge commit: 8c75834

Commands:

```powershell
Get-Content .\requirements.txt
python -c "import sys; print(sys.executable)"
python -m pip install -r .\requirements.txt
```

Observed dependency configuration:

```text
numpy==2.4.2
pandas==3.0.1
```

Observed Python interpreter:

```text
C:\Users\Asus\miniconda3\envs\iitp_3.12\python.exe
```

Both dependencies were already installed in the correct Conda environment.

Status: PASSED

## 2026-12-19: Part A | Data Cleaning and Validation

### Data Cleaning and Validation

Commands:

```powershell
$env:PYTHONPATH = "."
python scripts/partA_clean_and_audit.py
```

Observed output:

```text
Part A: Data Foundation and Statistical Audit

Raw orders shape: (12,400, 16)
Cleaned orders shape: (11,960, 16)
Rows removed: 440
All data cleaning assertions passed.
```

Cleaning audit:

| Cleaning Step | Rows | Missing Cells |
|---|---:|---:|
| Raw data | 12,400 | 1,245 |
| Remove duplicates | 12,000 | 1,200 |
| Standardize strings | 12,000 | 1,440 |
| Correct data types | 12,000 | 1,440 |
| Remove impossible values | 11,960 | 1,437 |

Results:

- All cleaning-stage counts match the reference results.
- All mandatory data validation assertions passed.
- Missing values were retained for subsequent imputation.
- The Markdown audit report was generated successfully.

Commit: c11e7f6

Status: PASSED

## 2026-12-19: Part A | Stratified Split and Preprocessing

### Scikit-learn Installation

Commands:

```powershell
python -m pip install scikit-learn
python -c "import sklearn; print(sklearn.__version__)"
```

Observed output:

```text
1.10.0
```

Installed version was pinned in requirements.txt.

Status: PASSED

### Train/Test Splitting and Preprocessing

Command:

```powershell
python scripts/partA_clean_and_audit.py
```

Observed output:

```text
Part A: Data Foundation and Statistical Audit

Raw orders shape: (12,400, 16)
Cleaned orders shape: (11,960, 16)
Rows removed: 440
All data cleaning assertions passed.

Data splitting and preprocessing completed.
```

### Stratified Split Verification

| Metric | Training | Testing |
|---|---:|---:|
| Total orders | 9,568 | 2,392 |
| Cancellation rate | 6.54% | 6.56% |
| Missing cells before imputation | 1,148 | 289 |

Training and testing orders do not overlap, as verified by the order identifier assertion.

Status: PASSED

### IQR Outlier Detection Verification

| Statistic | Observed Value |
|---|---:|
| Q1 | 404.00 |
| Q3 | 1,066.00 |
| IQR | 662.00 |
| Lower fence | -589.00 |
| Upper fence | 2,059.00 |
| Training outliers | 124 |
| Testing outliers | 30 |

Outlier fences were calculated using training data only.

Status: PASSED

### Missing Value Imputation Verification

| Column | Method | Training Value |
|---|---|---:|
| distance_km | Median | 3.56 |
| prep_time_min | Median | 18.20 |
| rider_load | Median | 2.00 |
| weather | Mode | clear |

| Dataset | Missing Cells Before | Missing Cells After |
|---|---:|---:|
| Training | 1,148 | 0 |
| Testing | 289 | 0 |

All imputation parameters were derived from training data.

Both imputed datasets passed the zero-missing-values assertions.

Status: PASSED

### Dataset Output Verification

Files generated and committed:

- data/train.csv
- data/test.csv
- data/train_imputed.csv
- data/test_imputed.csv

The original split files retain missing values, whereas the imputed datasets contain no missing values.

Status: PASSED

### Repository Synchronization

Commit: 110bc80

Commit message: feat: implement stratified splitting and leakage-safe preprocessing

Command:

```powershell
git push origin main
git status
```

Observed final status:

```text
On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
```

Status: PASSED

### Coverage at the Time of This Run

Setup, cleaning, validation and preprocessing have been verified.

Merging, numerical checks and statistical analysis were pending at this point.

## 2026-12-19: Part A | Dataset Merging and NumPy Verification

### Dataset Merging and Numerical Analysis

Command:

```powershell
python scripts/partA_clean_and_audit.py
```

Observed output:

```text
Running dataset merging and NumPy analysis...
Merged training rows: 9,568
Unmatched restaurant records: 0
Unmatched customer records: 0
All merge assertions passed.
Maximum late-delivery percentage difference: 0.000000000000e+00
Maximum mean delivery time difference: 1.065814103640e-13
All Pandas and NumPy comparison assertions passed.
```

### Dataset Merge Verification

| Verification | Expected | Observed |
|---|---:|---:|
| Merged training rows | 9,568 | 9,568 |
| Unmatched restaurant records | 0 | 0 |
| Unmatched customer records | 0 | 0 |
| City-weather combinations | 15 | 15 |

All merge assertions passed, and the training row count was preserved.

Status: PASSED

### Pandas and NumPy Comparison

| Verification | Maximum Absolute Difference | Status |
|---|---:|---|
| City-wise late-delivery percentages | 0.000000000000e+00 | PASSED |
| City-weather mean delivery times | 1.065814103640e-13 | PASSED |

Both calculations agree within the required numerical tolerance of 1e-6.

The NumPy implementation uses vectorized Boolean masks, broadcasting, and axis-based aggregation without Python loops over individual data rows.

Detailed analytical results are available in reports/partA_data_audit.md.

### Coverage at the Time of This Run

Verification now covers setup through merging and numerical checks.

Exploratory analysis and hypothesis testing were pending at this point.

## 2026-12-19: Part A | Exploratory Analysis and Hypothesis Testing

### Exploratory and Statistical Analysis

Command:

```powershell
python scripts/partA_clean_and_audit.py
```

The initial execution encountered an AttributeError because the stats name referred to the top-level SciPy module rather than scipy.stats.

The import was corrected, and the pipeline was executed successfully again.

Observed successful output:

```text
Running exploratory and statistical analysis...
delivery_time_min skewness: 0.717260 -> -0.073006
order_value_inr skewness: 10.577801 -> 0.674052
distance_km correlation: 0.782005
prep_time_min correlation: 0.370282
rider_load correlation: 0.191450
Shapiro-Wilk Normality Test: Clear Weather: statistic=0.965823, p-value=2.174667e-09
Reject H0: delivery times show evidence of non-normality.
Shapiro-Wilk Normality Test: Rainy Weather: statistic=0.982344, p-value=9.231738e-06
Reject H0: delivery times show evidence of non-normality.
Mann-Whitney U Test: statistic=5,216,525.000000, p-value=3.269917e-65
Reject H0: delivery-time distributions differ significantly between clear and rainy weather.
Kruskal-Wallis Test: statistic=2.993592, p-value=5.588984e-01
Fail to reject H0: insufficient evidence of differences in city delivery-time distributions.
Chi-Square Test of Independence: statistic=182.224912, p-value=2.917233e-39
Reject H0: payment mode is significantly associated with cancellation.
95% confidence interval: [53.624911, 54.208304] minutes

Exploratory and statistical analysis completed.
```

### Data Quality Verification

| Dimension | Affected Raw Rows |
|---|---:|
| Accuracy | 40 |
| Completeness | 1,432 |
| Consistency | 4,574 |
| Timeliness | 0 |

All four required data quality dimensions were documented.

Status: PASSED

### Part A Final Verification

| Description | Status |
|---|---|
| Repository setup and dataset generation | PASSED |
| Data cleaning pipeline | PASSED |
| Data validation assertions | PASSED |
| Stratified split, outlier flagging, and imputation | PASSED |
| Dataset merging and Pandas analysis | PASSED |
| NumPy numerical verification | PASSED |
| Exploratory data analysis | PASSED |
| Statistical hypothesis testing | PASSED |

All previous data cleaning, preprocessing, merge, and numerical comparison assertions continued to pass during the final execution.

The complete data audit and statistical results are available in reports/partA_data_audit.md.

Overall Part A Status: PASSED

## 2026-12-19: Part B | ETA Baseline and Feature Engineering

### Regression Dependency Installation

Command:

```powershell
python -m pip install xgboost
```

Observed result:

```text
Successfully installed xgboost-3.4.1
```

Status: PASSED

### Regression Dependency Verification

Command:

```powershell
python -c "import numpy, pandas, sklearn, scipy, joblib, xgboost; print('NumPy:', numpy.__version__); print('Pandas:', pandas.__version__); print('Scikit-learn:', sklearn.__version__); print('SciPy:', scipy.__version__); print('Joblib:', joblib.__version__); print('XGBoost:', xgboost.__version__)"
```

Observed output:

```text
NumPy: 2.4.2
Pandas: 3.0.1
Scikit-learn: 1.10.0
SciPy: 1.18.1
Joblib: 1.6.0
XGBoost: 3.4.1
```

All six dependencies were imported successfully in the existing Python 3.12.12 environment.

Status: PASSED

### Shared Feature Engineering and Regression Foundation

Command:

```powershell
python scripts/partB_eta.py
```

Observed output (excerpt with the console banner omitted)

```text
Training orders: 9,568
Testing orders: 2,392
Development training orders: 7,654
Validation orders: 1,914

Feature Engineering
Total features: 20
Numerical features: 15
Categorical features: 5

Mean Baseline
Training target mean: 53.916607
Validation baseline RMSE: 14.309301
Validation improvement reference: 10.016510

Linear Design Matrix Verification
Transformed shape: (9,568, 31)
Matrix rank: 32
Expected full rank: 32

All feature pipeline assertions passed.
Test-set prediction has not been performed.
```

### ETA Validation Split Verification

| Dataset | Observed Orders |
|---|---:|
| Original training set | 9,568 |
| Original test set | 2,392 |
| Development training set | 7,654 |
| Validation set | 1,914 |

The original Part A train/test split was preserved.

The development training and validation datasets were created exclusively from the original training dataset using an 80/20 split and random seed 42.

The train/test order identifier overlap assertion passed.

Status: PASSED

### Feature Engineering Verification

| Verification | Expected | Observed |
|---|---:|---:|
| Training observations | 9,568 | 9,568 |
| Numerical features | 15 | 15 |
| Categorical features | 5 | 5 |
| Total engineered features | 20 | 20 |

Results:

- Restaurant attributes were incorporated through a validated many-to-one merge.
- Temporal, cyclical, frequency-encoded, interaction, and binned features were generated.
- Restaurant frequencies were derived exclusively from the full training dataset without using target values.
- Excluded-column and feature row-count assertions passed.

Status: PASSED

### Mean Baseline Verification

| Statistic | Observed Value |
|---|---:|
| Full training target mean | 53.916607 |
| Validation baseline RMSE | 14.309301 |
| Validation RMSE improvement reference | 10.016510 |

The validation baseline was fitted using the development training subset.

The validation improvement reference represents a 30 percent reduction from the validation baseline RMSE.

The mandatory test baseline and final test RMSE improvement remain pending until model selection is completed.

Status: PASSED for validation baseline implementation

### Linear Design Matrix Verification

| Verification | Observed Result |
|---|---:|
| Training observations | 9,568 |
| Transformed feature count | 31 |
| Design matrix columns including intercept | 32 |
| Observed matrix rank | 32 |
| Expected full rank | 32 |

The observed matrix rank matches the number of design matrix columns, including the intercept.

The transformed feature matrix passed the finite-value assertion.

Status: PASSED

### Data Leakage Verification

Results:

- The original training and test datasets do not contain overlapping order identifiers.
- Model preprocessing is integrated into a scikit-learn pipeline.
- Target and excluded post-outcome columns are absent from the engineered feature set.
- No predictions have been generated for the test dataset.
- Prediction-time feature availability assumptions are documented in reports/partB_eta_model.md.

Status: PASSED for the implemented feature pipeline

### Coverage at the Time of This Run

ETA problem framing and validation baseline have been implemented and verified. Final test baseline reporting remains pending.

Shared feature engineering, preprocessing, leakage documentation, and full-column-rank verification have been implemented.

Model comparison, tuning, final evaluation and serialization were pending at this point.

## 2026-12-20: Part B | Classical ETA Regression

### Classical Regression Experiments

Command:

```powershell
python scripts/partB_eta.py
```

Observed output:

```text
Running classical ETA regression experiments...

Running grid search: KNN
Best parameters: {'model__n_neighbors': 17}
Best CV RMSE: 7.003766

Running grid search: Ridge
Best parameters: {'model__alpha': 1.0}
Best CV RMSE: 4.796471

Running grid search: Lasso
Best parameters: {'model__alpha': 0.01}
Best CV RMSE: 4.793707

Running grid search: ElasticNet
Best parameters: {'model__alpha': 0.001, 'model__l1_ratio': 0.5}
Best CV RMSE: 4.796280
```

### Regression Model Comparison

| Model | CV RMSE Mean | CV RMSE Standard Deviation | Validation RMSE |
|---|---:|---:|---:|
| Linear Regression | 4.796498 | 0.144997 | 4.790235 |
| KNN | 7.003766 | 0.259572 | 6.844100 |
| Ridge | 4.796471 | 0.145195 | 4.789872 |
| Lasso | 4.793707 | 0.146804 | 4.784086 |
| ElasticNet | 4.796280 | 0.145843 | 4.788622 |

All five classical regression model families were evaluated using the shared feature engineering and preprocessing pipeline.

Lasso achieved the lowest observed mean cross-validation RMSE and validation RMSE among the evaluated classical models.

The differences between the linear-family regression models were small. Final model selection remains pending until the tree-based models have been evaluated.

Status: PASSED

### Linear Regression Coefficient Verification

| Feature | Coefficient |
|---|---:|
| categorical__weather_heavy_rain | 14.076232 |
| numeric__distance_km | 11.317240 |
| categorical__weather_rain | 6.025420 |

The weather coefficients are interpreted relative to clear weather, the omitted reference category.

The distance coefficient represents the estimated change in delivery time in minutes for a one-standard-deviation increase in the scaled distance feature, holding other engineered features constant.

Status: PASSED

### Lasso Coefficient Verification

Observed output:

```text
Lasso coefficients set exactly to zero: 9
```

Zero-valued coefficients:

- numeric__items
- numeric__price_tier
- numeric__hour_sin
- numeric__hour_cos
- categorical__city_Mumbai
- categorical__payment_mode_cod
- categorical__payment_mode_wallet
- categorical__cuisine_Pizza
- categorical__distance_band_short

Lasso set nine coefficients exactly to zero at its selected regularization strength of 0.01.

Status: PASSED

### Hyperparameter Search Verification

| Model | Expected Configurations | Evaluated Configurations |
|---|---:|---:|
| Linear Regression | 1 | 1 |
| KNN | 15 | 15 |
| Ridge | 8 | 8 |
| Lasso | 8 | 8 |
| ElasticNet | 8 | 8 |
| Total | 40 | 40 |

Five-fold cross-validation was used with shuffling and random seed 42.

The exhaustive grid searches and per-configuration validation evaluations completed successfully.

Status: PASSED

### Experiment Log Verification

Observed output:

```text
Training dataset SHA-256: 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
Total logged experiments: 40
All experiment-log assertions passed.
Test metrics remain empty.
```

Results:

- Expected experiment count assertion: PASSED
- Unique experiment identifier assertion: PASSED
- Consistent data version assertion: PASSED
- SHA-256 length assertion: PASSED
- Finite evaluation metric assertion: PASSED
- Empty test metric assertion: PASSED

The classical regression experiments were recorded in experiments/experiment_log.csv.

Detailed regression results were generated in reports/partB_eta_model.md.

Status: PASSED

### Coverage at the Time of This Run

- Problem framing and validation baseline verified; final test baseline pending.
- Shared feature engineering and preprocessing verified.
- Linear Regression and KNN verified.
- Ridge, Lasso, and ElasticNet verified.
- Tree ensemble evaluation pending.
- Exhaustive grid search and experiment tracking implemented; randomized search and final experiment row pending.
- Final residual and segment analysis pending.
- Final model serialization pending.

Classical ETA regression verification status: PASSED

## 2026-12-20: Part B | Final ETA Regression Verification

### Complete ETA Pipeline Execution

Command:

```powershell
python scripts/partB_eta.py
```

The shared feature pipeline and all 40 classical regression configurations were executed successfully again.

All previous assertions continued to pass.

Status: PASSED

### Random Forest Verification

Observed output:

```text
Random Forest OOB R-squared: 0.866192
Random Forest validation R-squared: 0.863522
Random Forest CV RMSE: 5.336867
Random Forest validation RMSE: 5.285771
```

Five impurity-based and five permutation-based feature importances were calculated successfully.

Delivery distance was the highest-ranked feature under both importance methods.

The complete feature importance tables are available in reports/partB_eta_model.md.

Status: PASSED

### XGBoost Randomized Search Verification

Observed output:

```text
Best XGBoost parameters: {'model__subsample': 1.0, 'model__reg_lambda': 5.0, 'model__n_estimators': 300, 'model__min_child_weight': 5, 'model__max_depth': 2, 'model__learning_rate': 0.1, 'model__colsample_bytree': 1.0}
Best XGBoost CV RMSE: 4.888388
```

All 20 randomized hyperparameter configurations were evaluated using the shared cross-validation protocol.

Status: PASSED

### XGBoost Early-Stopping Verification

Observed output:

```text
Best iteration (zero-based): 231
Selected boosting rounds: 232
Early-stopping validation RMSE: 4.871865
```

Early stopping was performed using the fixed ETA validation split.

The separate early-stopping diagnostic was excluded from final model selection.

Status: PASSED

### Final Model Selection and Test Evaluation

Observed output:

```text
Selected final model: Lasso
Selected parameters: {'model__alpha': 0.01}
Test baseline RMSE: 14.749624
Final test RMSE: 4.914441
Final test MAE: 3.527342
Final test R-squared: 0.888975
Test RMSE improvement: 66.68%
30% improvement criterion: PASSED
```

| Metric | Observed Result |
|---|---:|
| Baseline test RMSE | 14.749624 |
| Final test RMSE | 4.914441 |
| Final test MAE | 3.527342 |
| Final test R-squared | 0.888975 |
| Required RMSE improvement | 30% |
| Observed RMSE improvement | 66.68% |

The final regression model exceeded the mandatory test RMSE improvement criterion.

Status: PASSED

### City-Level Residual Verification

| City | Orders | RMSE | MAE | Residual Mean | Residual Std |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 4.615278 | 3.468459 | 0.048833 | 4.619481 |
| Delhi | 450 | 4.740908 | 3.365361 | 0.093214 | 4.745267 |
| Hyderabad | 426 | 4.921411 | 3.403474 | -0.037867 | 4.927052 |
| Mumbai | 525 | 4.818789 | 3.554913 | 0.018138 | 4.823351 |
| Pune | 473 | 5.462561 | 3.826889 | -0.366401 | 5.456029 |

The city-level analysis accounts for all 2,392 test observations.

Pune has the highest observed city-level RMSE.

Status: PASSED

### Distance-Band Residual Verification

| Distance Band | Orders | RMSE | MAE | Residual Mean | Residual Std |
|---|---:|---:|---:|---:|---:|
| Short | 950 | 3.590647 | 2.813157 | -0.177518 | 3.588145 |
| Medium | 866 | 4.152493 | 3.287099 | -0.045936 | 4.154638 |
| Long | 485 | 5.228785 | 4.104418 | 0.007604 | 5.234179 |
| Distance missing | 91 | 13.800077 | 10.193765 | 1.011645 | 13.839197 |

The distance-band analysis accounts for all 2,392 test observations.

Residual standard deviation increases across the known-distance bands. Orders with missing distance values exhibit substantially higher prediction errors.

Status: PASSED

### Model Serialization Verification

Observed output:

```text
Model path: models\eta_pipeline.joblib
Model size: 0.003448 MB
Model SHA-256: bcc76d216bfd3067ad37c76611d5787f6ee1d69722433900fd28c9ebfd72d3eb
Reloaded predictions match the original predictions for five test orders.
```

Results:

- Model artifact generated successfully.
- Model size below 25 MB: PASSED
- Model SHA-256 generated: PASSED
- Model reload verification: PASSED
- Prediction agreement assertion: PASSED

Status: PASSED

### Final Experiment Log Verification

Observed output (excerpt with the console banner omitted)

```text
Total experiment records: 63
FINAL records: 1
Test metrics exist only in the FINAL record.
All final experiment-log assertions passed.
```

| Experiment Type | Records |
|---|---:|
| Classical regression | 40 |
| Random Forest | 1 |
| Randomized XGBoost | 20 |
| XGBoost early-stopping diagnostic | 1 |
| Final model | 1 |
| Total | 63 |

All experiment records use the same training dataset SHA-256 identifier.

The final experiment record is unique, and all non-final experiment records have empty test metric fields.

Status: PASSED

### Part B | ETA Regression Verification Summary

| Description | Status |
|---|---|
| Regression problem framing and baseline | PASSED |
| Shared feature engineering and preprocessing | PASSED |
| Linear Regression and KNN | PASSED |
| Ridge, Lasso, and ElasticNet | PASSED |
| Random Forest and XGBoost | PASSED |
| Hyperparameter tuning and experiment tracking | PASSED |
| Final evaluation and residual analysis | PASSED |
| Model serialization and reload verification | PASSED |

ETA regression verification status: PASSED

## 2026-12-20: Part B | Cancellation-Risk Classification

### Dependency Installation and Verification

The initial execution failed because SHAP had not yet been installed.

The missing dependencies were installed using:

```powershell
python -m pip install -r requirements.txt
```

Installation successfully completed for:

- imbalanced-learn 0.14.2
- SHAP 0.54.1
- Required supporting dependencies

The subsequent cancellation-risk pipeline execution completed successfully.

Status: PASSED

### Cancellation-Risk Pipeline Execution

Command:

```powershell
python scripts/partB_cancel.py
```

Observed output:

```text
Part B: Cancellation-Risk Classification
Training counts [completed, cancelled] [8942, 626]
Cross-validating Logistic
Cross-validating Weighted logistic
Cross-validating SMOTE logistic
Cross-validating Weighted forest
Cross-validating XGBoost
            Model  Precision   Recall       F1   PR-AUC  ROC-AUC  PR-AUC SD
          XGBoost   0.168187 0.648559 0.266932 0.266568 0.775685   0.028721
         Logistic   0.515056 0.051086 0.092497 0.263601 0.779090   0.035392
Weighted logistic   0.153147 0.680559 0.249941 0.252371 0.776634   0.029381
   SMOTE logistic   0.154883 0.685384 0.252611 0.252187 0.774761   0.030222
  Weighted forest   0.203859 0.514375 0.291640 0.244085 0.770328   0.032653
Selected XGBoost | OOF threshold 0.55 | 91 thresholds
Test counts [completed, cancelled] [2235, 157]
Never-cancel accuracy 0.934365 | No-skill PR-AUC 0.065635
ROC-AUC with leakage 0.997814 | Clean logistic 0.805036
Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | INR per 1,000
Default | 0.50 | 2,227 | 8 | 144 | 13 | 0.619048 | 0.082803 | 0.146067 | 7,274.25
Balanced | 0.50 | 1,646 | 589 | 42 | 115 | 0.163352 | 0.732484 | 0.267131 | 5,800.59
Precision, recall and F1 from counts match the library for both fits. PASSED
| Order | Probability | Default prediction |
| --- | --- | --- |
| 100376 | 0.01935373 | 0 |
| 105045 | 0.19497903 | 0 |
| 105272 | 0.01152425 | 0 |
| 104708 | 0.00707834 | 0 |
| 101619 | 0.52633232 | 1 |
Unrestricted tree | Train AP 1.000000 | Test AP 0.079583
Pruned tree | Train AP 0.213571 | Test AP 0.210186
Gini by hand 0.122291609574 | Tree 0.122291609574 | PASSED
Selected test PR-AUC 0.333786 | Twice positive rate 0.131271
Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | INR per 1,000
Selected | 0.55 | 1,845 | 390 | 57 | 100 | 0.204082 | 0.636943 | 0.309119 | 5,305.18
Reference | 0.50 | 1,738 | 497 | 51 | 106 | 0.175788 | 0.675159 | 0.278947 | 5,675.17
Global SHAP [['numeric__rider_load', '0.448290'], ['numeric__distance_km', '0.426232'], ['numeric__order_value_inr', '0.408251'], ['categorical__payment_mode_cod', '0.401298'], ['numeric__promo_used', '0.235547']]
Highest score | Order 107570 | SHAP error 5.700e-07 | PASSED
Near median score | Order 106383 | SHAP error 1.082e-07 | PASSED
Lowest score | Order 104266 | SHAP error 7.098e-07 | PASSED
Pipeline 39,423 bytes | SHA-256 b196b345cc8712c2db6dec5667cee01014f6674a657dc2fec7b7e05253256d3b
Reloaded probabilities and flags match for 2,392 orders. PASSED
Cancellation-risk checks passed. Report written to reports/partB_cancel_risk.md
```

Status: PASSED

### Model Selection Verification

| Verification | Result |
|---|---:|
| Training orders | 9,568 |
| Test orders | 2,392 |
| Cross-validation folds | 5 |
| Classification approaches | 5 |
| Selected model | XGBoost |
| Mean cross-validation PR-AUC | 0.266568 |
| Cross-validation PR-AUC standard deviation | 0.028721 |
| Final test PR-AUC | 0.333786 |
| Twice the test positive rate | 0.131271 |

The selected classifier exceeds the minimum precision-recall performance criterion required by the model release gate.

The leading cross-validation approaches produced a near-tie. XGBoost was selected according to the highest mean cross-validation PR-AUC.

Status: PASSED

### Business-Cost Threshold Verification

| Metric | Default Threshold | Optimized Threshold |
|---|---:|---:|
| Threshold | 0.50 | 0.55 |
| True negatives | 1,738 | 1,845 |
| False positives | 497 | 390 |
| False negatives | 51 | 57 |
| True positives | 106 | 100 |
| Precision | 0.175788 | 0.204082 |
| Recall | 0.675159 | 0.636943 |
| F1-score | 0.278947 | 0.309119 |
| Cost per 1,000 orders (INR) | 5,675.17 | 5,305.18 |

All 91 candidate thresholds were evaluated using training out-of-fold predictions.

The selected threshold was fixed before test evaluation.

Status: PASSED

### SHAP Additivity Verification

| Selected Test Order | Order ID | Absolute Error | Status |
|---|---:|---:|---|
| Highest predicted risk | 107570 | 5.700e-07 | PASSED |
| Near median predicted risk | 106383 | 1.082e-07 | PASSED |
| Lowest predicted risk | 104266 | 7.098e-07 | PASSED |

All three SHAP additivity errors are below the required tolerance of 1e-4.

### Model Serialization Verification

| Verification | Result |
|---|---|
| Pipeline path | models/cancel_pipeline.joblib |
| Threshold path | models/cancel_threshold.json |
| Model size | 39,423 bytes |
| Model size limit | 25 MB |
| Reloaded probabilities | PASSED |
| Reloaded classification flags | PASSED |
| Test orders verified after reload | 2,392 |

SHA-256:

`b196b345cc8712c2db6dec5667cee01014f6674a657dc2fec7b7e05253256d3b`

Status: PASSED

### Cancellation-Risk Verification Summary

| Description | Status |
|---|---|
| Class imbalance and baseline diagnostics | PASSED |
| Data leakage demonstration | PASSED |
| Default and weighted logistic regression | PASSED |
| Manual precision, recall and F1 verification | PASSED |
| Stratified cross-validation and fold-specific resampling | PASSED |
| Decision tree pruning and root Gini verification | PASSED |
| Out-of-fold business-cost threshold optimization | PASSED |
| SHAP global importance and local explanations | PASSED |
| Model serialization and reload verification | PASSED |

Detailed classification analysis is available in reports/partB_cancel_risk.md.

Cancellation-risk classification verification status: PASSED

## 2026-12-20: Part B | Neural Network Challenger

### Environment Verification

- PyTorch version: 2.8.0+cpu
- Execution device: CPU
- Random seed: 42
- Dependency verification: PASSED

### Neural Network Pipeline Execution

Command:

```powershell
python scripts/partB_neural.py
```

Observed output:

```text
Part B: Neural Network Challenger
PyTorch 2.8.0+cpu | CPU | Seed 42
Training pool 9,568 | Fit 7,654 | Validation 1,914
Input features 36 | Formula 4,673 | PyTorch 4,673
Fit counts 7,153 negative and 501 positive | Weight 14.277445
Epoch | Training loss | Validation PR-AUC | Learning rate
    1 | 1.29953277 | 0.18702338 | 0.001000000
    2 | 1.14561063 | 0.24636171 | 0.001000000
    3 | 1.09222237 | 0.26797133 | 0.001000000
    4 | 1.05956724 | 0.28015270 | 0.001000000
    5 | 1.03152135 | 0.27999761 | 0.001000000
    6 | 1.00831705 | 0.28842183 | 0.001000000
    7 | 0.99007881 | 0.27969276 | 0.001000000
    8 | 0.96869850 | 0.27671917 | 0.001000000
    9 | 0.95100993 | 0.27953182 | 0.001000000
   10 | 0.93848994 | 0.27787975 | 0.000500000
   11 | 0.93919150 | 0.27892426 | 0.000500000
   12 | 0.92437865 | 0.27088987 | 0.000500000
   13 | 0.91529023 | 0.27475229 | 0.000250000
   14 | 0.91395715 | 0.27126334 | 0.000250000
Best epoch 6 | Validation PR-AUC 0.28842183 | early stopping at epoch 14
Checkpoint 25,333 bytes | Max validation logit error 0.000e+00 | PASSED
Neural threshold 0.72 from 91 validation thresholds | INR 5,164.58 per 1,000
Same 2,392 test orders
| Model | Threshold | PR-AUC | Recall | Precision | FN | FP | INR per 1,000 |
| XGBoost | 0.55 | 0.333786 | 0.636943 | 0.204082 | 57 | 390 | 5,305.18 |
| Neural network | 0.72 | 0.260384 | 0.331210 | 0.231111 | 105 | 173 | 6,352.42 |
Serve XGBoost under the stated costs. The absolute cost difference is INR 1,047.24 per 1,000 orders. XGBoost has the higher PR-AUC (0.3338). At the chosen threshold, XGBoost catches 63.7% of cancellations and 20.4% of flags are correct. XGBoost has an interpretability advantage because the existing SHAP analysis explains individual scores. The network would need equivalent explanations. Monitor missed cancellations and false alarms before changing the call policy.
Neural challenger checks passed. Report written to reports/partB_neural_challenger.md
```

### Architecture and Training Verification

| Verification | Result |
|---|---:|
| Input features | 36 |
| Trainable parameters by formula | 4,673 |
| Trainable parameters from PyTorch | 4,673 |
| Training observations | 7,654 |
| Validation observations | 1,914 |
| Positive class weight | 14.277445 |
| Best validation epoch | 6 |
| Best validation PR-AUC | 0.28842183 |
| Early stopping epoch | 14 |
| Checkpoint size | 25,333 bytes |
| Maximum reloaded validation logit error | 0.000e+00 |

Status: PASSED

### Held-Out Model Comparison

Both models were evaluated on the same 2,392 test orders.

| Metric | XGBoost | Neural Network |
|---|---:|---:|
| Operating threshold | 0.55 | 0.72 |
| Test PR-AUC | 0.333786 | 0.260384 |
| Recall | 0.636943 | 0.331210 |
| Precision | 0.204082 | 0.231111 |
| False negatives | 57 | 105 |
| False positives | 390 | 173 |
| Cost per 1,000 orders (INR) | 5,305.18 | 6,352.42 |

XGBoost is recommended for serving under the specified business costs.

### Neural Network Verification Summary

| Description | Status |
|---|---|
| Shared fitted preprocessing | PASSED |
| Neural architecture and parameter count | PASSED |
| Weighted binary cross-entropy and Adam | PASSED |
| Stratified training and validation split | PASSED |
| Mini-batch training loop | PASSED |
| Learning-rate scheduler | PASSED |
| Early stopping | PASSED |
| Checkpoint serialization and reload | PASSED |
| Validation-based threshold selection | PASSED |
| Held-out model comparison | PASSED |

Detailed results are available in reports/partB_neural_challenger.md.

Neural network challenger verification status: PASSED

Overall Part B Status: PASSED

## 2026-12-20: Part C | Customer Intelligence

### Automated Checks

```powershell
python -m unittest discover -s tests -p "test_customer_intelligence.py" -v
```

Observed output

```text
test_dunn_uses_points (test_customer_intelligence.CustomerIntelligenceTests.test_dunn_uses_points) ... ok
test_flags_are_scored_against_truth (test_customer_intelligence.CustomerIntelligenceTests.test_flags_are_scored_against_truth) ... ok
test_rank_after_rounding_and_exclude_known (test_customer_intelligence.CustomerIntelligenceTests.test_rank_after_rounding_and_exclude_known) ... ok
test_ten_neighbour_limit_breaks_ties_by_id (test_customer_intelligence.CustomerIntelligenceTests.test_ten_neighbour_limit_breaks_ties_by_id) ... ok
test_unknown_user_and_no_positive_neighbour (test_customer_intelligence.CustomerIntelligenceTests.test_unknown_user_and_no_positive_neighbour) ... ok
test_zero_centered_rating_still_has_weight (test_customer_intelligence.CustomerIntelligenceTests.test_zero_centered_rating_still_has_weight) ... ok

----------------------------------------------------------------------
Ran 6 tests in 0.110s

OK
```

### Customer Intelligence Execution

```powershell
python scripts/partC_customer_intelligence.py
```

Selected lines from the local execution, in their original order

```text
Choose K = 3. WCSS falls 74.89% from two to three groups, then only 9.87% from three to four. This is the largest slowdown in absolute WCSS improvement. The Dunn index also peaks at three and drops sharply at four, suggesting that the extra boundary separates customers with similar habits.
Retaining at least 95% of variance requires 3 components. The first two retain 93.8679%. Centroids below are projected from standardized space.
| Absolute z-score above 3 | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR fences | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest (0.010) | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
The independent panel contains 19,694 ratings from 2,996 observed users across 80 restaurants. Its matrix is 91.783211% empty. Panel user IDs are separate from customer IDs.
| Global training mean | 1.175105 |
| Item-based collaborative filtering | 1.005450 |
Customer intelligence checks passed. Report written to reports/partC_customer_intelligence.md
```

The full output tables are in `reports/partC_customer_intelligence.md`.

| Verification | Status |
|---|---|
| Customer counts and cluster selection | PASSED |
| Explained variance sum within tolerance | PASSED |
| Unique cleaned orders and injected ID coverage | PASSED |
| Isolation Forest sensitivity consistency | PASSED |
| Held-out item-based RMSE below baseline | PASSED |
| Five distinct unrated restaurants per requested user | PASSED |
| Console report matches generated Markdown | PASSED |

Customer intelligence execution status: PASSED

## 2026-12-20: Part D | Support Assistant

### Execution Evidence

```powershell
python -m unittest discover -s tests -p "test_support_assistant.py" -v
```

```text
C:\Users\Asus\miniconda3\envs\iitp_3.12\Lib\site-packages\chromadb\api\models\CollectionCommon.py:155: DeprecationWarning: legacy embedding function config
  return load_collection_configuration_from_json(self._model.configuration_json)
test_chunking_and_bm25_policy_id (test_support_assistant.SupportTests.test_chunking_and_bm25_policy_id) ... ok
test_cosine_store_and_unknown_query (test_support_assistant.SupportTests.test_cosine_store_and_unknown_query) ... ok
test_fusion_and_threshold (test_support_assistant.SupportTests.test_fusion_and_threshold) ... ok
test_injection_and_harmful_actions (test_support_assistant.SupportTests.test_injection_and_harmful_actions) ... ok
test_judge_correct_and_refused (test_support_assistant.SupportTests.test_judge_correct_and_refused) ... ok
test_output_masking_and_allowlist (test_support_assistant.SupportTests.test_output_masking_and_allowlist) ... ok
test_triage_examples_and_parser (test_support_assistant.SupportTests.test_triage_examples_and_parser) ... ok

----------------------------------------------------------------------
Ran 7 tests in 0.532s

OK
```

Index rebuild command

```powershell
python scripts/partD_build_index.py
```

Selected lines from the observed index rebuild

```text
Embedding: sentence-transformers/all-MiniLM-L6-v2 | Local CPU sentence embedding model loaded.
Re-ranker: cross-encoder/ms-marco-MiniLM-L6-v2 | Local CPU cross-encoder loaded.
Policy index rebuilt | 18 documents | 384 dimensions
Longest indexed string: 142 characters
Refund-filtered query: [('ZPOL-RF-02', 0.6276928186416626), ('ZPOL-RF-03', 0.6055583953857422), ('ZPOL-RF-01', 0.510997474193573)]
Cosine collection and unit-vector checks passed.
```

```powershell
python scripts/partD_support_assistant.py
```

Selected lines from the local run

```text
Accuracy: 1.000000. Invalid output rate: 0.000000.
Accuracy: 1.000000. Invalid output rate: 0.000000.
Selected retriever: Cross-encoder re-ranked. Selection uses hit rate at three, then MRR, then the listed method order.
Selected threshold: 0.25 (highest combined count; lower threshold on ties). A high threshold loses valid policy questions. A low threshold lets unrelated requests retrieve irrelevant policies. The sweep chooses a configuration on this small evaluation set, so an independent question set is needed for unbiased production evaluation.
Mean absolute difference: 0.000000. Within one point: 100.00%. Eight human ratings are a small comparison, not proof that the judge is reliable.
Support assistant checks passed. Report written to reports/partD_support_assistant.md
```

Full measured tables and eight human accuracy comparisons are in `reports/partD_support_assistant.md`. The assessor's actual ratings are recorded in `data/human_accuracy_scores.json`. Model backend and threshold are in `app/support_config.json`.

| Verification | Status |
|---|---|
| Guardrail and retrieval unit tests | PASSED |
| Text-disjoint triage examples | PASSED |
| Persisted cosine index and vector norms | PASSED |
| Four retrieval rankings and threshold sweep generated | PASSED |
| Output masking and content-policy checks | PASSED |
| Human accuracy scores provided | PASSED |

Support assistant execution status: PASSED

The eight accuracy ratings were reviewed with AI assistance before manual entry. Agreement with the deterministic judge is descriptive and does not constitute independent judge validation.

## 2026-12-20: Part E | Serving, MLOps and Responsible AI

Actual commands and observed local outputs. The deliberate data-quality failure is expected.

### Dependency verification

```text
python -m pip check
```

Observed output:

```text
No broken requirements found.
```

Exit status of check: 0

### Analytical report generation

```text
python scripts/partE_serving_and_responsible_ai.py
```

Observed output:

```text
## Drift detection

Reference: non-imputed training rows. Numeric missing values are ignored; weather missingness is an explicit fourth category. Quantile edges are deduplicated and outer bins include out-of-reference-range observations. Zero shares receive 0.0001. KS p-values are descriptive for discrete variables with ties.

Missing weather: 193 training and 46 test rows.
Shift: +4 km for observed distances; 414 rows relabelled heavy_rain. Final heavy rain count: 598/2,392 (25.00%).

### Unshifted test

| Input | Bins | KS statistic | KS p-value | PSI | Status | Model feature |
| --- | --- | --- | --- | --- | --- | --- |
| items | 6 | 0.008048 | 9.996197e-01 | 0.000744 | no drift | yes |
| order_value_inr | 10 | 0.013273 | 8.861136e-01 | 0.001676 | no drift | yes |
| distance_km | 10 | 0.014177 | 8.470734e-01 | 0.003085 | no drift | yes |
| prep_time_min | 10 | 0.014361 | 8.323813e-01 | 0.002971 | no drift | yes |
| rider_load | 5 | 0.004769 | 1.000000e+00 | 0.000899 | no drift | yes |
| promo_used | 1 | 0.008048 | 9.996197e-01 | 0.000000 | no drift | yes |
| weather | 4 | N/A | N/A | 0.000682 | no drift | yes |

### Shifted test (synthetic stress test)

| Input | Bins | KS statistic | KS p-value | PSI | Status | Model feature |
| --- | --- | --- | --- | --- | --- | --- |
| items | 6 | 0.008048 | 9.996197e-01 | 0.000744 | no drift | yes |
| order_value_inr | 10 | 0.013273 | 8.861136e-01 | 0.001676 | no drift | yes |
| distance_km | 10 | 0.617845 | 3.409053e-321 | 4.894525 | significant drift | yes |
| prep_time_min | 10 | 0.014361 | 8.323813e-01 | 0.002971 | no drift | yes |
| rider_load | 5 | 0.004769 | 1.000000e+00 | 0.000899 | no drift | yes |
| promo_used | 1 | 0.008048 | 9.996197e-01 | 0.000000 | no drift | yes |
| weather | 4 | N/A | N/A | 0.232559 | significant drift | yes |

Investigate any PSI above 0.2 and monitor values between 0.1 and 0.2 on subsequent batches, checking data quality and sample size first. Retrain only after persistent change or measured performance degradation on newly labelled data, and release only after passing the gates and reviewing fairness.

## Fairness

Operating threshold: 0.55. Selection rate is the share flagged; TPR and FPR condition on actual cancelled and completed orders respectively. Precision conditions on flagged orders.

| City | Orders | Actual positives | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.2046 | 0.6364 | 0.1753 | 0.1981 |
| Delhi | 450 | 25 | 0.1822 | 0.6400 | 0.1553 | 0.1951 |
| Hyderabad | 426 | 29 | 0.1925 | 0.6552 | 0.1587 | 0.2317 |
| Mumbai | 525 | 29 | 0.2362 | 0.6897 | 0.2097 | 0.1613 |
| Pune | 473 | 41 | 0.2030 | 0.5854 | 0.1667 | 0.2500 |

| Measure | Value |
| --- | --- |
| Demographic parity difference (maximum minus minimum selection) | 0.053968 |
| Equal-opportunity difference (maximum minus minimum TPR) | 0.104289 |
| Selection ratio (minimum / maximum selection) | 0.771505 (FLAGGED at 0.80) |

These are descriptive, not a legal or statistical guarantee of fairness. There are only 25 to 41 actual positives per city. Review uncertainty and larger independent samples before drawing conclusions. One mitigation is to evaluate city-specific thresholds on new validation data to reduce TPR gaps; this can increase false calls, cost and complexity, so adopt only with human review and a documented audit.


Model cards and serving metadata generated.
Part E analytical checks passed. Report written to reports/partE_serving_and_responsible_ai.md
```

Exit status of check: 0

### Release gates passing run

```text
python mlops/pipeline_gates.py
```

Observed output:

```text
DATA QUALITY: PASS
  PASS | Target values [np.int64(0), np.int64(1)]; required both zero and one
  PASS | Minority share 0.065426; minimum 0.050000
  PASS | ETA engineered features: 20, expected 20; order checked
  PASS | ETA non-finite cells after imputation: 0
  PASS | ETA constant features: []; constant encoded indices: []
  PASS | Cancel engineered features: 20, expected 20; order checked
  PASS | Cancel non-finite cells after imputation: 0
  PASS | Cancel constant features: []; constant encoded indices: []
MODEL: PASS
  PASS | ETA RMSE 4.914441, baseline 14.749624, reduction 66.68%; minimum 30%
  PASS | Cancellation AP 0.333786, 2x positive rate 0.131271
  PASS | Predictions finite; cancellation scores in [0, 1]
OUTPUT: PASS
  PASS | Cancellation labels [np.int64(0), np.int64(1)]
  PASS | Minimum ETA 19.219842 minutes
Release gates: PASSED
The minority-share minimum is configurable because naturally rare outcomes can need a lower documented threshold.
```

Exit status of check: 0

### Release gates deliberate failing run

```text
python mlops/pipeline_gates.py --fail-demo
```

Observed output:

```text
Deliberate failure: copy of training frame with items set to 1; original CSV unchanged.
DATA QUALITY: FAIL
  PASS | Target values [np.int64(0), np.int64(1)]; required both zero and one
  PASS | Minority share 0.065426; minimum 0.050000
  PASS | ETA engineered features: 20, expected 20; order checked
  PASS | ETA non-finite cells after imputation: 0
  FAIL | ETA constant features: ['items']; constant encoded indices: [0]
  PASS | Cancel engineered features: 20, expected 20; order checked
  PASS | Cancel non-finite cells after imputation: 0
  FAIL | Cancel constant features: ['items']; constant encoded indices: [0]
MODEL: PASS
  PASS | ETA RMSE 4.914441, baseline 14.749624, reduction 66.68%; minimum 30%
  PASS | Cancellation AP 0.333786, 2x positive rate 0.131271
  PASS | Predictions finite; cancellation scores in [0, 1]
OUTPUT: PASS
  PASS | Cancellation labels [np.int64(0), np.int64(1)]
  PASS | Minimum ETA 19.219842 minutes
Release gates: FAILED
The minority-share minimum is configurable because naturally rare outcomes can need a lower documented threshold.
```

Exit status of check: 1

### API endpoint and offline parity checks

```text
python tests/api_checks.py
```

Observed output:

```text
GET /: 200
GET /health: 200
GET /info: 200
GET /metrics: 200
Both saved pipelines start with build_features and fitted training frequencies.
Complete held-out row 1: ETA absolute error 0.000e+00; cancel absolute error 0.000e+00; PASSED
Complete held-out row 2: ETA absolute error 0.000e+00; cancel absolute error 0.000e+00; PASSED
Complete held-out row 3: ETA absolute error 0.000e+00; cancel absolute error 0.000e+00; PASSED
Complete held-out row 4: ETA absolute error 0.000e+00; cancel absolute error 0.000e+00; PASSED
Complete held-out row 5: ETA absolute error 0.000e+00; cancel absolute error 0.000e+00; PASSED
Nullable numerical inputs: 200 for both pipelines with fitted imputation.
Invalid items and weather returned 422.
POST /support/ask: 200, grounded answer with source.
Prompt injection: 200, refused=true, injection=true.
All API checks passed.
```

Exit status of check: 0

### Monitoring with 200 requests

```text
python scripts/partE_monitoring.py
```

Observed output:

```text
200 simulated prediction requests: 100 ETA and 100 cancellation.
Successful predictions: 200 | Errors: 0 | Last 100 cancellation flag share: 26.00%
| Latency percentile | Milliseconds |
|---|---:|
| P50 | 27.545150 |
| P95 | 51.606225 |
| P99 | 72.629576 |
P99 exposes slow tail requests that the average can conceal.
20 sample JSONL records (of 200; no raw payload or identifiers):
{"timestamp":"2026-12-20T15:48:08.514409+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":49.43602929842935},"confidence":0.6668090465497498,"latency_ms":142.4794,"error":false}
{"timestamp":"2026-12-20T15:48:08.541238+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.6422825455665588,"flag":1},"confidence":0.6422825455665588,"latency_ms":22.3541,"error":false}
{"timestamp":"2026-12-20T15:48:08.566850+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":58.732620016413435},"confidence":0.6668090465497498,"latency_ms":20.7498,"error":false}
{"timestamp":"2026-12-20T15:48:08.592173+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.020076412707567215,"flag":0},"confidence":0.9799235872924328,"latency_ms":20.2662,"error":false}
{"timestamp":"2026-12-20T15:48:08.618210+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":58.64815371174885},"confidence":0.6668090465497498,"latency_ms":21.3894,"error":false}
{"timestamp":"2026-12-20T15:48:08.638729+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.36234015226364136,"flag":0},"confidence":0.6376598477363586,"latency_ms":21.8641,"error":false}
{"timestamp":"2026-12-20T15:48:08.667182+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":57.00780472843074},"confidence":0.6668090465497498,"latency_ms":21.5259,"error":false}
{"timestamp":"2026-12-20T15:48:08.695033+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.23211108148097992,"flag":0},"confidence":0.7678889185190201,"latency_ms":21.5886,"error":false}
{"timestamp":"2026-12-20T15:48:08.720441+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":58.95986766016462},"confidence":0.6668090465497498,"latency_ms":19.5874,"error":false}
{"timestamp":"2026-12-20T15:48:08.737561+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.1463143229484558,"flag":0},"confidence":0.8536856770515442,"latency_ms":18.8104,"error":false}
{"timestamp":"2026-12-20T15:48:08.753408+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":58.96214746260353},"confidence":0.6668090465497498,"latency_ms":20.0926,"error":false}
{"timestamp":"2026-12-20T15:48:08.785093+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.2570239007472992,"flag":0},"confidence":0.7429760992527008,"latency_ms":20.6708,"error":false}
{"timestamp":"2026-12-20T15:48:08.816849+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":43.3408088879456},"confidence":0.6668090465497498,"latency_ms":20.0533,"error":false}
{"timestamp":"2026-12-20T15:48:08.832753+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.4796949028968811,"flag":0},"confidence":0.5203050971031189,"latency_ms":19.0251,"error":false}
{"timestamp":"2026-12-20T15:48:08.848702+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":43.52049113880882},"confidence":0.6668090465497498,"latency_ms":18.7574,"error":false}
{"timestamp":"2026-12-20T15:48:08.880428+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.3156193494796753,"flag":0},"confidence":0.6843806505203247,"latency_ms":20.0004,"error":false}
{"timestamp":"2026-12-20T15:48:08.896244+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":61.46983834353716},"confidence":0.6668090465497498,"latency_ms":20.2007,"error":false}
{"timestamp":"2026-12-20T15:48:08.928405+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5815500617027283,"flag":1},"confidence":0.5815500617027283,"latency_ms":19.5328,"error":false}
{"timestamp":"2026-12-20T15:48:08.944531+00:00","model_version":"bcc76d216bfd","endpoint":"/predict/eta","prediction":{"eta_minutes":88.180679159009},"confidence":0.6668090465497498,"latency_ms":18.5224,"error":false}
{"timestamp":"2026-12-20T15:48:08.976406+00:00","model_version":"b196b345cc87","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.16146869957447052,"flag":0},"confidence":0.8385313004255295,"latency_ms":19.0639,"error":false}
All monitoring checks passed.
```

Exit status of check: 0

### Docker CLI availability

```text
docker --version
```

Observed output:

```text
Executable not found.
```

Exit status of check: 127

### Local Uvicorn health verification

```text
python -m uvicorn app.main:app --host 127.0.0.1 --port 62033
```

Observed output:

```text
Docker could not be executed on this machine at verification time; image build could not be executed.
INFO:     Started server process [10820]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:62033 (Press CTRL+C to quit)
INFO:     127.0.0.1:62047 - "GET /health HTTP/1.1" 200 OK
GET http://127.0.0.1:62033/health
HTTP 200
{"status":"ok"}
```

Exit status of check: 0

### Packaging result

Local Uvicorn /health returned HTTP 200. Docker could not be executed on this machine at verification time; image build could not be executed.

### Verification summary

| Verification | Status |
|---|---|
| Offline / API equality and all valid endpoints | PASSED |
| Invalid request and injection refusal | PASSED |
| Three release gates and intentional exit 1 | PASSED |
| 200-request monitoring and privacy-minimal JSONL | PASSED |
| Unshifted and shifted input drift analysis | PASSED |
| Fairness and oversight tables, privacy inventory and model cards | GENERATED; city selection ratio flagged for review |
| Packaging execution | See actual result above |

The eight-calendar-day commit requirement was not achieved. No dates were fabricated.
All Part E analytical and local API checks passed; packaging evidence is stated above.
