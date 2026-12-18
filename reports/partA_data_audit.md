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

