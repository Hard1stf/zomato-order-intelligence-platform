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

## 9. Linear and Distance-Based Regression

All configurations use the same shuffled five-fold cross-validation protocol with random seed 42.

The held-out test set is not used.

### KNN Hyperparameter Search

| params_json | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|
| {"model__n_neighbors": 3} | 7.751624 | 0.191426 | 7.603700 |
| {"model__n_neighbors": 5} | 7.312588 | 0.222353 | 7.159599 |
| {"model__n_neighbors": 7} | 7.160100 | 0.257820 | 7.036951 |
| {"model__n_neighbors": 9} | 7.066513 | 0.240547 | 6.963532 |
| {"model__n_neighbors": 11} | 7.026234 | 0.246652 | 6.875025 |
| {"model__n_neighbors": 13} | 7.024551 | 0.259053 | 6.875171 |
| {"model__n_neighbors": 15} | 7.013878 | 0.265813 | 6.850031 |
| {"model__n_neighbors": 17} | 7.003766 | 0.259572 | 6.844100 |
| {"model__n_neighbors": 19} | 7.020392 | 0.247806 | 6.864627 |
| {"model__n_neighbors": 21} | 7.033396 | 0.251388 | 6.892249 |
| {"model__n_neighbors": 23} | 7.044048 | 0.246133 | 6.903190 |
| {"model__n_neighbors": 25} | 7.073650 | 0.250716 | 6.916841 |
| {"model__n_neighbors": 27} | 7.083082 | 0.253625 | 6.923767 |
| {"model__n_neighbors": 29} | 7.106007 | 0.252940 | 6.953431 |
| {"model__n_neighbors": 31} | 7.114239 | 0.250459 | 6.950219 |

### Three Largest Linear Regression Coefficients

| feature | coefficient | interpretation |
|---|---|---|
| categorical__weather_heavy_rain | 14.076232 | weather = heavy_rain, relative to clear |
| numeric__distance_km | 11.317240 | Minutes per one training standard deviation increase |
| categorical__weather_rain | 6.025420 | weather = rain, relative to clear |

Numerical coefficients represent the estimated change in delivery time in minutes for a one-standard-deviation increase in the corresponding engineered feature, holding other model features constant.

One-hot coefficients represent differences from the omitted reference category.

## 10. Regularized Regression

Eight logarithmically spaced alpha values from 0.0001 to 1000 were evaluated for each model.

ElasticNet uses a fixed l1_ratio of 0.5.

| model | params_json | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|
| Ridge | {"model__alpha": 0.0001} | 4.796498 | 0.144997 | 4.790235 |
| Ridge | {"model__alpha": 0.001} | 4.796498 | 0.144997 | 4.790235 |
| Ridge | {"model__alpha": 0.01} | 4.796498 | 0.144999 | 4.790232 |
| Ridge | {"model__alpha": 0.1} | 4.796494 | 0.145017 | 4.790197 |
| Ridge | {"model__alpha": 1.0} | 4.796471 | 0.145195 | 4.789872 |
| Ridge | {"model__alpha": 10.0} | 4.797512 | 0.146926 | 4.787971 |
| Ridge | {"model__alpha": 100.0} | 4.868945 | 0.159167 | 4.837110 |
| Ridge | {"model__alpha": 1000.0} | 5.480541 | 0.172924 | 5.384004 |
| Lasso | {"model__alpha": 0.0001} | 4.796429 | 0.145016 | 4.790136 |
| Lasso | {"model__alpha": 0.001} | 4.795841 | 0.145188 | 4.789204 |
| Lasso | {"model__alpha": 0.01} | 4.793707 | 0.146804 | 4.784086 |
| Lasso | {"model__alpha": 0.1} | 4.844361 | 0.159088 | 4.811286 |
| Lasso | {"model__alpha": 1.0} | 5.989950 | 0.165083 | 5.977989 |
| Lasso | {"model__alpha": 10.0} | 13.503126 | 0.313048 | 13.268822 |
| Lasso | {"model__alpha": 100.0} | 14.555099 | 0.291251 | 14.309301 |
| Lasso | {"model__alpha": 1000.0} | 14.555099 | 0.291251 | 14.309301 |
| ElasticNet | {"model__alpha": 0.0001, "model__l1_ratio": 0.5} | 4.796450 | 0.145082 | 4.790043 |
| ElasticNet | {"model__alpha": 0.001, "model__l1_ratio": 0.5} | 4.796280 | 0.145843 | 4.788622 |
| ElasticNet | {"model__alpha": 0.01, "model__l1_ratio": 0.5} | 4.812620 | 0.152022 | 4.793048 |
| ElasticNet | {"model__alpha": 0.1, "model__l1_ratio": 0.5} | 5.172785 | 0.171760 | 5.104852 |
| ElasticNet | {"model__alpha": 1.0, "model__l1_ratio": 0.5} | 7.138564 | 0.189518 | 7.005344 |
| ElasticNet | {"model__alpha": 10.0, "model__l1_ratio": 0.5} | 13.622358 | 0.279799 | 13.418957 |
| ElasticNet | {"model__alpha": 100.0, "model__l1_ratio": 0.5} | 14.555099 | 0.291251 | 14.309301 |
| ElasticNet | {"model__alpha": 1000.0, "model__l1_ratio": 0.5} | 14.555099 | 0.291251 | 14.309301 |

### Lasso Coefficient Sparsity

Total coefficients: 31

Exactly zero coefficients: 9

| feature | coefficient | interpretation |
|---|---|---|
| numeric__items | -0.000000 | Minutes per one training standard deviation increase |
| numeric__price_tier | 0.000000 | Minutes per one training standard deviation increase |
| numeric__hour_sin | -0.000000 | Minutes per one training standard deviation increase |
| numeric__hour_cos | -0.000000 | Minutes per one training standard deviation increase |
| categorical__city_Mumbai | 0.000000 | city = Mumbai, relative to Bengaluru |
| categorical__payment_mode_cod | -0.000000 | payment_mode = cod, relative to card |
| categorical__payment_mode_wallet | -0.000000 | payment_mode = wallet, relative to card |
| categorical__cuisine_Pizza | -0.000000 | cuisine = Pizza, relative to Biryani |
| categorical__distance_band_short | 0.000000 | distance_band = short, relative to long |


Lasso applies an L1 penalty that can shrink fitted coefficients exactly to zero. Ridge applies an L2 penalty that generally shrinks coefficients toward zero without performing exact feature elimination.

## 11. Classical Regression Model Comparison

| model | params_json | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|
| Linear Regression | {} | 4.796498 | 0.144997 | 4.790235 |
| KNN | {"model__n_neighbors": 17} | 7.003766 | 0.259572 | 6.844100 |
| Ridge | {"model__alpha": 1.0} | 4.796471 | 0.145195 | 4.789872 |
| Lasso | {"model__alpha": 0.01} | 4.793707 | 0.146804 | 4.784086 |
| ElasticNet | {"model__alpha": 0.001, "model__l1_ratio": 0.5} | 4.796280 | 0.145843 | 4.788622 |

Total logged configurations: 40

Tree-based models, randomized tuning and final test evaluation remain pending.
