# Part A: Data Foundation and Statistical Audit

## Data Cleaning

| Cleaning Step | Row Count | Missing Cells |
|---|---:|---:|
| Raw data | 12,400 | 1,245 |
| Remove duplicates | 12,000 | 1,200 |
| Standardize strings | 12,000 | 1,440 |
| Correct data types | 12,000 | 1,440 |
| Remove impossible values | 11,960 | 1,437 |
| Training set after split | 9,568 | 1,148 |
| Test set after split | 2,392 | 289 |
| Training set after outlier flagging | 9,568 | 1,148 |
| Test set after outlier flagging | 2,392 | 289 |
| Training set after imputation | 9,568 | 0 |
| Test set after imputation | 2,392 | 0 |

## Stratified Train/Test Split

The split uses an 80/20 ratio, random seed 42, and stratification based on the cancelled column.

| Dataset | Rows | Cancellation Rate |
|---|---:|---:|
| Training | 9,568 | 6.54% |
| Testing | 2,392 | 6.56% |

## Outlier Detection

IQR fences are calculated on training data only and applied to both datasets.

| Statistic | Value |
|---|---:|
| q1 | 404.00 |
| q3 | 1,066.00 |
| iqr | 662.00 |
| lower_fence | -589.00 |
| upper_fence | 2,059.00 |

| Dataset | Flagged Outliers |
|---|---:|
| Training | 124 |
| Testing | 30 |

Flagged orders are retained for downstream analysis.

## Missing Value Imputation

All imputation values are calculated exclusively from the training set.

| Column | Method | Training Value |
|---|---|---:|
| distance_km | Median | 3.56 |
| prep_time_min | Median | 18.20 |
| rider_load | Median | 2.00 |
| weather | Mode | clear |

| Dataset | Missing Values After Imputation |
|---|---:|
| Training | 0 |
| Testing | 0 |


## Dataset Merging (Task 5)

Only the imputed training dataset is used.

| Verification | Result |
|---|---:|
| Merged training rows | 9,568 |
| Unmatched restaurants | 0 |
| Unmatched customers | 0 |

All merge assertions passed.

### Delivery Statistics by City and Weather

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |
|---|---|---:|---:|---:|
| Bengaluru | clear | 51.6830 | 1,332 | 5.93% |
| Bengaluru | heavy_rain | 65.6164 | 140 | 16.43% |
| Bengaluru | rain | 57.9879 | 420 | 5.24% |
| Delhi | clear | 51.3877 | 1,304 | 5.21% |
| Delhi | heavy_rain | 64.7141 | 149 | 13.42% |
| Delhi | rain | 57.2132 | 409 | 4.65% |
| Hyderabad | clear | 51.4180 | 1,249 | 5.68% |
| Hyderabad | heavy_rain | 65.8387 | 119 | 11.76% |
| Hyderabad | rain | 56.6504 | 365 | 6.30% |
| Mumbai | clear | 51.4955 | 1,502 | 7.32% |
| Mumbai | heavy_rain | 64.6113 | 186 | 13.44% |
| Mumbai | rain | 58.1499 | 431 | 7.42% |
| Pune | clear | 51.6214 | 1,372 | 5.10% |
| Pune | heavy_rain | 67.6938 | 162 | 16.05% |
| Pune | rain | 57.2152 | 428 | 5.61% |

### Deliveries Exceeding 60 Minutes

| City | Pandas Percentage | NumPy Percentage |
|---|---:|---:|
| Bengaluru | 30.2854% | 30.2854% |
| Delhi | 30.7197% | 30.7197% |
| Hyderabad | 29.1979% | 29.1979% |
| Mumbai | 30.1085% | 30.1085% |
| Pune | 30.0204% | 30.0204% |

## NumPy Analysis (Task 6)

### Mean Delivery Time Matrix (minutes)

| City | Clear | Rain | Heavy Rain |
|---|---:|---:|---:|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

### Pandas and NumPy Agreement

| Verification | Maximum Absolute Difference | Status |
|---|---:|---|
| Late delivery percentages | 0.000000000000e+00 | PASSED |
| City-weather delivery times | 1.065814103640e-13 | PASSED |

Both calculations agree within the required tolerance of 1e-6.

