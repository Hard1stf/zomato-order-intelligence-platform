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

The final test baseline and improvement are reported in Section 14.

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

All Stage 1 tasks have been implemented. Measured results are provided in the following sections.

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

Tree-based model results and final evaluation are provided in the following sections.

## 12. Tree-Based Regression

### Random Forest

| Metric | Value |
|---|---:|
| OOB R-squared | 0.866192 |
| Validation R-squared | 0.863522 |
| CV RMSE | 5.336867 |
| Validation RMSE | 5.285771 |

OOB scoring evaluates tree predictions on observations excluded from the respective bootstrap samples. Validation scoring uses the separate ETA validation set.

### Impurity-Based Feature Importance

| Feature | Importance |
|---|---|
| numeric__distance_km | 0.669163 |
| numeric__prep_time_min | 0.150150 |
| numeric__distance_rain | 0.059453 |
| numeric__rider_load | 0.025332 |
| numeric__peak_hour | 0.023249 |

### Permutation-Based Feature Importance

| Feature | Mean RMSE Increase | Standard Deviation |
|---|---|---|
| numeric__distance_km | 10.141445 | 0.096289 |
| numeric__prep_time_min | 3.364226 | 0.097149 |
| numeric__distance_rain | 1.530903 | 0.070357 |
| numeric__peak_hour | 0.719996 | 0.049973 |
| numeric__rider_load | 0.702027 | 0.052400 |

Impurity-based importance measures reductions in training split impurity, whereas permutation importance measures validation performance degradation after shuffling a feature. Correlated features and differences in available split points may produce different rankings.

### XGBoost Randomized Search

Twenty configurations were evaluated using the same five-fold cross-validation and ETA validation protocol.

| params_json | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.1, "model__max_depth": 5, "model__min_child_weight": 1, "model__n_estimators": 120, "model__reg_lambda": 10.0, "model__subsample": 0.8} | 4.999503 | 0.145558 | 4.949928 |
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.05, "model__max_depth": 4, "model__min_child_weight": 3, "model__n_estimators": 120, "model__reg_lambda": 10.0, "model__subsample": 0.8} | 5.028204 | 0.162182 | 4.967497 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.03, "model__max_depth": 3, "model__min_child_weight": 5, "model__n_estimators": 200, "model__reg_lambda": 1.0, "model__subsample": 1.0} | 5.116744 | 0.165601 | 5.070601 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.05, "model__max_depth": 5, "model__min_child_weight": 1, "model__n_estimators": 120, "model__reg_lambda": 5.0, "model__subsample": 1.0} | 5.018943 | 0.131352 | 4.972215 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.1, "model__max_depth": 3, "model__min_child_weight": 3, "model__n_estimators": 200, "model__reg_lambda": 1.0, "model__subsample": 0.8} | 4.932700 | 0.146136 | 4.966241 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.05, "model__max_depth": 4, "model__min_child_weight": 1, "model__n_estimators": 300, "model__reg_lambda": 5.0, "model__subsample": 0.8} | 4.937888 | 0.139215 | 4.951291 |
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.1, "model__max_depth": 2, "model__min_child_weight": 5, "model__n_estimators": 200, "model__reg_lambda": 10.0, "model__subsample": 0.8} | 4.909334 | 0.158386 | 4.914749 |
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.1, "model__max_depth": 5, "model__min_child_weight": 3, "model__n_estimators": 300, "model__reg_lambda": 10.0, "model__subsample": 0.8} | 5.043766 | 0.144086 | 5.031645 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.05, "model__max_depth": 2, "model__min_child_weight": 3, "model__n_estimators": 200, "model__reg_lambda": 5.0, "model__subsample": 0.8} | 5.025833 | 0.174953 | 4.959828 |
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.03, "model__max_depth": 3, "model__min_child_weight": 3, "model__n_estimators": 120, "model__reg_lambda": 10.0, "model__subsample": 0.8} | 5.794135 | 0.211178 | 5.652359 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.03, "model__max_depth": 3, "model__min_child_weight": 3, "model__n_estimators": 300, "model__reg_lambda": 10.0, "model__subsample": 0.8} | 4.947745 | 0.145012 | 4.901073 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.1, "model__max_depth": 2, "model__min_child_weight": 5, "model__n_estimators": 300, "model__reg_lambda": 5.0, "model__subsample": 1.0} | 4.888388 | 0.144589 | 4.876052 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.03, "model__max_depth": 3, "model__min_child_weight": 3, "model__n_estimators": 120, "model__reg_lambda": 10.0, "model__subsample": 0.8} | 5.778853 | 0.201605 | 5.638402 |
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.1, "model__max_depth": 2, "model__min_child_weight": 3, "model__n_estimators": 300, "model__reg_lambda": 1.0, "model__subsample": 0.8} | 4.894522 | 0.157738 | 4.905701 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.05, "model__max_depth": 3, "model__min_child_weight": 5, "model__n_estimators": 200, "model__reg_lambda": 10.0, "model__subsample": 0.8} | 4.936551 | 0.150122 | 4.888562 |
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.03, "model__max_depth": 2, "model__min_child_weight": 5, "model__n_estimators": 200, "model__reg_lambda": 5.0, "model__subsample": 0.8} | 5.569168 | 0.203477 | 5.444328 |
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.03, "model__max_depth": 3, "model__min_child_weight": 1, "model__n_estimators": 200, "model__reg_lambda": 10.0, "model__subsample": 1.0} | 5.151224 | 0.172894 | 5.080717 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.03, "model__max_depth": 3, "model__min_child_weight": 3, "model__n_estimators": 200, "model__reg_lambda": 10.0, "model__subsample": 1.0} | 5.154552 | 0.172982 | 5.085730 |
| {"model__colsample_bytree": 1.0, "model__learning_rate": 0.03, "model__max_depth": 2, "model__min_child_weight": 3, "model__n_estimators": 200, "model__reg_lambda": 1.0, "model__subsample": 1.0} | 5.589614 | 0.204263 | 5.484478 |
| {"model__colsample_bytree": 0.8, "model__learning_rate": 0.05, "model__max_depth": 4, "model__min_child_weight": 5, "model__n_estimators": 120, "model__reg_lambda": 5.0, "model__subsample": 1.0} | 5.012135 | 0.139667 | 4.968914 |

### XGBoost Early Stopping

- Best iteration (zero-based): 231
- Selected boosting rounds: 232
- Actual rounds trained: 257
- Validation RMSE: 4.871865

Early stopping used preprocessing fitted on the development training subset and the fixed ETA validation set. It was not enabled during cross-validation.

The separate diagnostic log entry reports cross-validation at the validation-informed fixed tree count. It is excluded from final model selection.

## 13. Final Model Selection

| model | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|
| Lasso | 4.793707 | 0.146804 | 4.784086 |
| ElasticNet | 4.796280 | 0.145843 | 4.788622 |
| Ridge | 4.796471 | 0.145195 | 4.789872 |
| Linear Regression | 4.796498 | 0.144997 | 4.790235 |
| XGBoost | 4.888388 | 0.144589 | 4.876052 |
| Random Forest | 5.336867 | 0.123763 | 5.285771 |
| KNN | 7.003766 | 0.259572 | 6.844100 |

Selected model: Lasso

Selected parameters: {"model__alpha": 0.01}

The final model was selected by the lowest mean cross-validated RMSE among the candidate configurations, then refitted on the complete original training dataset.

## 14. Final Test Evaluation

| Metric | Value |
|---|---:|
| Training-mean baseline RMSE | 14.749624 |
| Final model RMSE | 4.914441 |
| Final model MAE | 3.527342 |
| Final model R-squared | 0.888975 |
| RMSE reduction | 66.68% |
| Required improvement | 30% |
| Success criterion | PASSED |

On average, the selected model's absolute ETA error is 3.53 minutes on the held-out test set.

RMSE penalizes larger errors more heavily than MAE.

## 15. Residual and Segment Analysis

Residual = actual delivery time minus predicted delivery time.

### Overall Residual Statistics

| Orders | RMSE | MAE | Residual Mean | Residual Std |
|---|---|---|---|---|
| 2392 | 4.914441 | 3.527342 | -0.047105 | 4.915243 |

### Error Analysis by City

| City | Orders | RMSE | MAE | Residual Mean | Residual Std |
|---|---|---|---|---|---|
| Bengaluru | 518 | 4.615278 | 3.468459 | 0.048833 | 4.619481 |
| Delhi | 450 | 4.740908 | 3.365361 | 0.093214 | 4.745267 |
| Hyderabad | 426 | 4.921411 | 3.403474 | -0.037867 | 4.927052 |
| Mumbai | 525 | 4.818789 | 3.554913 | 0.018138 | 4.823351 |
| Pune | 473 | 5.462561 | 3.826889 | -0.366401 | 5.456029 |

### Error Analysis by Distance Band

Short: up to 3 km; medium: above 3 and up to 6 km; long: above 6 km. Missing distances are reported separately.

| Distance Band | Orders | RMSE | MAE | Residual Mean | Residual Std |
|---|---|---|---|---|---|
| short | 950 | 3.590647 | 2.813157 | -0.177518 | 3.588145 |
| medium | 866 | 4.152493 | 3.287099 | -0.045936 | 4.154638 |
| long | 485 | 5.228785 | 4.104418 | 0.007604 | 5.234179 |
| distance missing | 91 | 13.800077 | 10.193765 | 1.011645 | 13.839197 |

Residual standard deviation increases across the short, medium and long known-distance bands. Longer journeys therefore require greater ETA uncertainty allowances.

### Model Limitations

The highest city-level RMSE occurs in Pune (5.4626 minutes), while the highest distance-segment RMSE occurs in distance missing (13.8001 minutes).

The model was evaluated using synthetic data; performance cannot be assumed to generalize to real delivery operations or unexpected distribution changes.

Prediction quality also depends on the availability and accuracy of preparation-time estimates, current rider workload and restaurant reference data.

## 16. Model Serialization and Verification

- Model artifact: models/eta_pipeline.joblib
- Model size: 0.003448 MB
- Model size in bytes: 3,448
- SHA-256: bcc76d216bfd3067ad37c76611d5787f6ee1d69722433900fd28c9ebfd72d3eb
- Size below 25 MB: PASSED
- Reload prediction agreement for five test orders: PASSED

The serialized model contains the shared feature engineering function, fitted preprocessing and estimator.

Never load a joblib model from an untrusted source, because deserialization can execute arbitrary code.

## 17. Experiment Tracking Verification

- Total records: 63
- Training data SHA-256: 00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d
- Unique FINAL record: PASSED
- Test metrics restricted to FINAL: PASSED
- Shared dataset version: PASSED
