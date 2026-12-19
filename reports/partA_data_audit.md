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


## Exploratory Data Analysis (Task 7)

All exploratory statistics are calculated using training data.

### Skewness Before and After Log Transformation

| Variable | Original Skewness | Log-Transformed Skewness |
|---|---:|---:|
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

### Top Three Features Correlated with Delivery Time

Features are ranked by absolute Pearson correlation.
Identifiers and post-outcome variables are excluded.

| Feature | Pearson Correlation |
|---|---:|
| distance_km | 0.782005 |
| prep_time_min | 0.370282 |
| rider_load | 0.191450 |

Correlation measures linear association and does not establish causation.

### Data Quality Assessment

Counts represent affected raw rows, including duplicate rows.
A row with multiple defects within one dimension is counted once.

| Dimension | Observed Defect | Affected Rows | Cleaning Action |
|---|---|---:|---|
| Accuracy | Non-positive items: 25; negative distances: 15 | 40 | Step 4: remove impossible values |
| Completeness | Empty fields and literal NA weather (246 literal NA rows) | 1,432 | Step 2: standardize missing markers; Task 4: impute |
| Consistency | Alternate timestamps: 2,484; city inconsistencies: 1,481; currency formatting: 1,254 | 4,574 | Steps 2 and 3: standardize strings and types |
| Timeliness | Out-of-window timestamps: 0; future timestamps: 0 | 0 | Step 3 parsing and Task 3 date validation |


## Statistical Hypothesis Testing (Task 8)

All tests use the imputed training dataset.
Significance level: 0.05.

### Shapiro-Wilk Normality Test: Clear Weather

- H0: Delivery times follow a normal distribution.
- H1: Delivery times do not follow a normal distribution.
- Test statistic: 0.965823
- p-value: 2.174667e-09
- Significance level: 0.05
- Decision: Reject H0: delivery times show evidence of non-normality.

### Shapiro-Wilk Normality Test: Rainy Weather

- H0: Delivery times follow a normal distribution.
- H1: Delivery times do not follow a normal distribution.
- Test statistic: 0.982344
- p-value: 9.231738e-06
- Significance level: 0.05
- Decision: Reject H0: delivery times show evidence of non-normality.

At least one normality test rejected H0; the Mann-Whitney U test is selected.
### Mann-Whitney U Test

- H0: Delivery-time distributions are equal in clear and rainy weather.
- H1: Delivery-time distributions differ between the weather groups.
- Test statistic: 5,216,525.000000
- p-value: 3.269917e-65
- Significance level: 0.05
- Decision: Reject H0: delivery-time distributions differ significantly between clear and rainy weather.


The city test follows the normality-based selection rule specified in the capstone instructions. Weather-group normality does not independently establish normality for every city.

### Kruskal-Wallis Test

- H0: Delivery-time distributions are equal across the five cities.
- H1: At least one city has a different delivery-time distribution.
- Test statistic: 2.993592
- p-value: 5.588984e-01
- Significance level: 0.05
- Decision: Fail to reject H0: insufficient evidence of differences in city delivery-time distributions.

### Chi-Square Test of Independence

- H0: Payment mode and cancellation status are independent.
- H1: Payment mode and cancellation status are associated.
- Test statistic: 182.224912
- p-value: 2.917233e-39
- Significance level: 0.05
- Decision: Reject H0: payment mode is significantly associated with cancellation.

Degrees of freedom: 3

#### Observed Frequencies

| Payment Mode | Not Cancelled | Cancelled |
|---|---:|---:|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

#### Expected Frequencies

| Payment Mode | Not Cancelled | Cancelled |
|---|---:|---:|
| card | 1,810.2690 | 126.7310 |
| cod | 1,701.8585 | 119.1415 |
| upi | 4,577.5414 | 320.4586 |
| wallet | 852.3311 | 59.6689 |

A significant association does not prove that payment mode causes cancellation. Other variables may explain the association.

### 95% Confidence Interval for Mean Delivery Time

| Statistic | Value |
|---|---:|
| Sample size | 9,568 |
| Sample mean (minutes) | 53.916607 |
| Sample standard deviation | 14.557477 |
| Standard error | 0.148825 |
| Lower confidence bound | 53.624911 |
| Upper confidence bound | 54.208304 |

If this sampling procedure were repeated many times, approximately 95% of the constructed intervals would contain the true population mean delivery time.

### Type I and Type II Errors

- Type I error: conclude that delivery times differ between clear and rainy weather when the null hypothesis is true.
- Type II error: fail to detect a genuine difference in delivery times between the two weather groups.

