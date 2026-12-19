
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

## 2026-12-19: Part A Tasks 2 and 3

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

## 2026-12-19: Part A Task 4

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

### Current Implementation Coverage

Part A Tasks 1 through 4 have been implemented and verified.

Tasks 5 through 8 remain pending.

## 2026-12-19: Part A Tasks 5 and 6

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

### Current Implementation Coverage

Part A Tasks 1 through 6 have been implemented and verified.

Tasks 7 and 8 remain pending.

## 2026-12-19: Part A Tasks 7 and 8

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

| Task | Description | Status |
|---|---|---|
| 1 | Repository setup and dataset generation | PASSED |
| 2 | Data cleaning pipeline | PASSED |
| 3 | Data validation assertions | PASSED |
| 4 | Stratified split, outlier flagging, and imputation | PASSED |
| 5 | Dataset merging and Pandas analysis | PASSED |
| 6 | NumPy numerical verification | PASSED |
| 7 | Exploratory data analysis | PASSED |
| 8 | Statistical hypothesis testing | PASSED |

All previous data cleaning, preprocessing, merge, and numerical comparison assertions continued to pass during the final execution.

The complete data audit and statistical results are available in reports/partA_data_audit.md.

Overall Part A Status: PASSED
