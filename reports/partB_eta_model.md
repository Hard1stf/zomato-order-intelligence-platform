# Part B: Stage 1 — Delivery-Time Regression

## 1. Problem Framing

### Business Objective

Provide customers with reliable delivery-time estimates to improve expectation management and customer experience.

### Machine Learning Formulation

| Component | Definition |
|---|---|
| Problem type | Supervised regression |
| Target variable | `delivery_time_min` |
| Target unit | Minutes |
| Primary evaluation metric | Root Mean Squared Error (RMSE) |
| Supplementary metrics | MAE and R-squared |
| Baseline | Mean delivery time of the training data |
| Success criterion | At least 30% reduction in test RMSE relative to the baseline |

RMSE is selected as the primary metric because it expresses prediction error in minutes and penalizes large estimation errors more heavily.

## 2. Validation Protocol

The original Part A train/test split is retained.

An additional 80/20 development split is created exclusively from the training dataset using random seed 42.

| Dataset | Orders | Purpose |
|---|---:|---|
| Full training set | 9,568 | Cross-validation and final model refitting |
| Development training set | 7,654 | Model fitting for holdout validation |
| Validation set | 1,914 | Validation evaluation |
| Test set | 2,392 | Final evaluation after model selection |

The test set is not used for hyperparameter tuning, feature selection or model selection.

## 3. Baseline Model

| Statistic | Value |
|---|---:|
| Full training target mean | 53.916607 minutes |
| Validation baseline RMSE | 14.309301 minutes |
| Validation RMSE improvement reference | 10.016510 minutes |

The mean baseline predicts a constant delivery time using the mean target value of the data on which it is fitted.

The validation improvement reference represents a 30% reduction from the validation baseline RMSE.

The mandatory test baseline and final test improvement will be reported after model selection.

## 4. Feature Engineering

A shared `build_features()` function constructs the features used by both model training and future API serving.

| Engineered feature | Description |
|---|---|
| `hour` | Hour extracted from the order timestamp |
| `peak_hour` | Indicates orders placed between 19:00 and 21:59 |
| `hour_sin` | Sine-based cyclical hour encoding |
| `hour_cos` | Cosine-based cyclical hour encoding |
| `restaurant_frequency` | Restaurant order count calculated from training data |
| `distance_rain` | Interaction between distance and rainy weather |
| `distance_band` | Categorical representation of delivery distance |

Restaurant attributes are incorporated using a validated many-to-one merge.

Restaurant frequencies use no target values and are calculated exclusively from the full training dataset, as permitted by the project instructions. Previously unseen restaurant IDs receive a frequency of zero.

### Distance Bands

| Band | Distance |
|---|---|
| Short | Up to 3 km |
| Medium | Above 3 km and up to 6 km |
| Long | Above 6 km |

## 5. Preprocessing Pipeline

| Feature type | Preprocessing |
|---|---|
| Numerical | Median imputation and standard scaling |
| Categorical | Most-frequent imputation and one-hot encoding |
| Linear-family categorical encoding | First category dropped |
| Other model families | Full one-hot encoding |
| Previously unseen categories | Ignored by the encoder |

Preprocessing is integrated into a scikit-learn pipeline to prevent statistics from being learned from validation or test observations during model fitting.

## 6. Data Leakage Register

| Original column | Decision | Reason |
|---|---|---|
| `order_id` | Excluded | Unique transaction identifier without a meaningful predictive interpretation |
| `customer_id` | Excluded | Avoid learning arbitrary customer identifiers |
| `restaurant_id` | Transformed | Used for restaurant lookup and training frequency encoding; raw identifier excluded |
| `order_ts` | Transformed | Replaced by engineered temporal features |
| `delivery_time_min` | Excluded from features | Regression target |
| `cancelled` | Excluded | Outcome unavailable at the time of ETA prediction |
| `refund_issued` | Excluded | Post-order information unavailable at prediction time |
| `prep_time_min` | Retained | Assumed to represent the estimated preparation time available when requesting an ETA |
| `rider_load` | Retained | Assumed to represent the current operational rider workload |

The preparation-time and rider-load availability assumptions must be respected by the serving implementation. A realized preparation duration measured after the prediction would constitute leakage.

## 7. Feature Pipeline Verification

| Verification | Result |
|---|---:|
| Engineered features | 20 |
| Numerical features | 15 |
| Categorical features | 5 |
| Training observations | 9,568 |
| Transformed feature count | 31 |
| Expected rank including intercept | 32 |
| Observed matrix rank | 32 |
| Full-rank assertion | PASSED |
| Finite-value assertion | PASSED |
| Excluded-feature assertion | PASSED |
| Train/test overlap assertion | PASSED |

The linear design matrix has full column rank. Dropping the first category during one-hot encoding avoids redundancy between the complete dummy-variable set and the intercept.

## 8. Implementation Status

The shared feature engineering pipeline and validation baseline have been implemented and verified.

Model comparisons, hyperparameter tuning, experiment tracking, final test evaluation, error analysis and model serialization remain pending.