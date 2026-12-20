# Part B: Cancellation-Risk Classification

## Positive class and baselines

The model flags orders at placement so operations can confirm likely cancellations. A cancelled order is the positive class (1).

| Partition | Completed | Cancelled | Positive rate | Always predict 0 accuracy |
| --- | --- | --- | --- | --- |
| Training | 8,942 | 626 | 6.5426% | 93.4574% |
| Test | 2,235 | 157 | 6.5635% | 93.4365% |

On the test set, always predicting completion scores 93.4365% accuracy while missing every cancellation. ROC-AUC counts false positives relative to all completed orders, so PR-AUC (average precision) better describes the trade-off between cancellations found and calls wasted, with a no-skill baseline of 0.065635.

## Leakage audit

Adding the two outcome fields to a separate logistic fit produced test ROC-AUC 0.997814, versus 0.805036 without them. The comparison is for reporting only. Neither field enters a candidate pipeline or the saved model.

| Column | Decision | Reason |
| --- | --- | --- |
| order_id | Exclude | Unique transaction key |
| customer_id | Exclude | Avoid memorizing customer identities |
| restaurant_id | Transform | Lookup and frequency only, no raw ID |
| cancelled | Exclude | Outcome to predict |
| refund_issued | Exclude | Refund decisions occur after the order outcome |
| delivery_time_min | Exclude | Actual duration is unknown at placement |
| is_value_outlier | Exclude | Derived audit flag outside the shared feature set |
| prep_time_min | Keep | Assumed to be the kitchen estimate available at placement |
| rider_load | Keep | Assumed to be the dispatch workload observed at placement |

## Logistic regression

Balanced weights are inversely proportional to each class frequency. Confusion counts use actual classes as rows and predicted classes as columns in the order [[TN, FP], [FN, TP]].

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Default | 0.50 | 2,227 | 8 | 144 | 13 | 0.619048 | 0.082803 | 0.146067 | 7,274.25 |
| Balanced | 0.50 | 1,646 | 589 | 42 | 115 | 0.163352 | 0.732484 | 0.267131 | 5,800.59 |

Precision = TP / (TP + FP), recall = TP / (TP + FN), and F1 = 2TP / (2TP + FP + FN). A zero denominator gives zero. All three agreed with scikit-learn for both fits.

The default classifier assigns a class from its scores. A score gives more detail than the resulting binary label.

| Test order | Cancellation probability | Predicted class |
| --- | --- | --- |
| 100376 | 0.01935373 | 0 |
| 105045 | 0.19497903 | 0 |
| 105272 | 0.01152425 | 0 |
| 104708 | 0.00707834 | 0 |
| 101619 | 0.52633232 | 1 |

## Cross-validation

Five shuffled stratified folds (seed 42) were shared across candidates. Each training fold supplies its own restaurant counts, medians, modes, scales and categories. All linear models drop the first category and trees retain every indicator. SMOTE runs after preprocessing inside the imbalanced-learn pipeline during fit only. Interpolating indicators can create fractional values, a limitation of this comparison. XGBoost uses the current fit partition's negative-to-positive count ratio.

Thresholded metrics use 0.50. PR-AUC is average precision. SD uses the five fold scores with ddof=0.

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | PR-AUC SD |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.168187 | 0.648559 | 0.266932 | 0.266568 | 0.775685 | 0.028721 |
| Logistic | 0.515056 | 0.051086 | 0.092497 | 0.263601 | 0.779090 | 0.035392 |
| Weighted logistic | 0.153147 | 0.680559 | 0.249941 | 0.252371 | 0.776634 | 0.029381 |
| SMOTE logistic | 0.154883 | 0.685384 | 0.252611 | 0.252187 | 0.774761 | 0.030222 |
| Weighted forest | 0.203859 | 0.514375 | 0.291640 | 0.244085 | 0.770328 | 0.032653 |

XGBoost ranks first by mean PR-AUC. The lead over Logistic is 0.002966 against a leading-model fold SD of 0.028721. This is a near-tie under the one-SD rule.

## Decision tree diagnostics

The pruned model has maximum depth 4 and a minimum of 30 observations per leaf. Both specifications were fixed before evaluation.

| Tree | Training PR-AUC | Test PR-AUC | Train minus test |
| --- | --- | --- | --- |
| Unrestricted | 1.000000 | 0.079583 | 0.920417 |
| Pruned | 0.213571 | 0.210186 | 0.003386 |

The gap changed by -0.917031 after pruning. Root Gini = 1 - (8942/9568)² - (626/9568)² = 0.122291609574. Both roots matched within 1e-9.

The rules below use standardized numeric features and one-hot indicators.

```text
|--- numeric__distance_km <= 1.5172
|   |--- categorical__payment_mode_cod <= 0.5000
|   |   |--- numeric__order_value_inr <= 0.0208
|   |   |   |--- numeric__rider_load <= 0.3612
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  0.3612
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.0208
|   |   |   |--- numeric__rider_load <= 1.0726
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  1.0726
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.5000
|   |   |--- numeric__rider_load <= 1.7839
|   |   |   |--- numeric__order_value_inr <= 0.0491
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.0491
|   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load >  1.7839
|   |   |   |--- numeric__order_value_inr <= -0.0693
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.0693
|   |   |   |   |--- class: 1
|--- numeric__distance_km >  1.5172
|   |--- numeric__rider_load <= 0.3612
|   |   |--- categorical__payment_mode_cod <= 0.5000
|   |   |   |--- numeric__order_value_inr <= -0.0013
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.0013
|   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod >  0.5000
|   |   |   |--- numeric__order_value_inr <= -0.1592
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.1592
|   |   |   |   |--- class: 0
|   |--- numeric__rider_load >  0.3612
|   |   |--- numeric__order_value_inr <= -0.2683
|   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.2683
|   |   |   |--- categorical__cuisine_Pizza <= 0.5000
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__cuisine_Pizza >  0.5000
|   |   |   |   |--- class: 0
```

## Operating threshold and test results

A missed cancellation costs INR 120 and an unnecessary call costs INR 15. Cost per 1,000 orders = (120 × FN + 15 × FP) × 1,000 / order count. Scores at or above the threshold trigger a flag.

XGBoost used the minimum-cost out-of-fold threshold 0.55, choosing the lower threshold in a tie. The fixed model achieved test PR-AUC 0.333786 against twice the test positive rate of 0.131271.

| Model | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | INR per 1,000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Selected | 0.55 | 1,845 | 390 | 57 | 100 | 0.204082 | 0.636943 | 0.309119 | 5,305.18 |
| Reference | 0.50 | 1,738 | 497 | 51 | 106 | 0.175788 | 0.675159 | 0.278947 | 5,675.17 |

Compared with 0.50, the chosen threshold changed unnecessary calls by -107 and missed cancellations by +6 on the test set. Cost changed by INR -369.98 per 1,000 orders. The threshold remains fixed even if the observed test cost is higher.

### Out-of-fold cost sweep

| Threshold | FN | FP | INR per 1,000 |
| --- | --- | --- | --- |
| 0.05 | 2 | 8776 | 13,783.44 |
| 0.06 | 3 | 8681 | 13,647.05 |
| 0.07 | 6 | 8550 | 13,479.31 |
| 0.08 | 10 | 8406 | 13,303.72 |
| 0.09 | 12 | 8256 | 13,093.65 |
| 0.10 | 13 | 8083 | 12,834.97 |
| 0.11 | 18 | 7900 | 12,610.79 |
| 0.12 | 21 | 7715 | 12,358.38 |
| 0.13 | 24 | 7530 | 12,105.98 |
| 0.14 | 25 | 7326 | 11,798.70 |
| 0.15 | 30 | 7107 | 11,518.08 |
| 0.16 | 33 | 6898 | 11,228.05 |
| 0.17 | 36 | 6681 | 10,925.48 |
| 0.18 | 44 | 6475 | 10,702.86 |
| 0.19 | 48 | 6273 | 10,436.35 |
| 0.20 | 51 | 6056 | 10,133.78 |
| 0.21 | 55 | 5884 | 9,914.30 |
| 0.22 | 59 | 5689 | 9,658.76 |
| 0.23 | 64 | 5506 | 9,434.57 |
| 0.24 | 67 | 5329 | 9,194.71 |
| 0.25 | 75 | 5129 | 8,981.50 |
| 0.26 | 77 | 4944 | 8,716.56 |
| 0.27 | 84 | 4766 | 8,525.29 |
| 0.28 | 91 | 4596 | 8,346.57 |
| 0.29 | 98 | 4451 | 8,207.04 |
| 0.30 | 106 | 4292 | 8,058.11 |
| 0.31 | 111 | 4123 | 7,855.87 |
| 0.32 | 113 | 3972 | 7,644.23 |
| 0.33 | 116 | 3847 | 7,485.89 |
| 0.34 | 123 | 3720 | 7,374.58 |
| 0.35 | 129 | 3580 | 7,230.35 |
| 0.36 | 137 | 3444 | 7,117.47 |
| 0.37 | 142 | 3358 | 7,045.36 |
| 0.38 | 144 | 3235 | 6,877.61 |
| 0.39 | 152 | 3121 | 6,799.23 |
| 0.40 | 156 | 3014 | 6,681.65 |
| 0.41 | 165 | 2907 | 6,626.78 |
| 0.42 | 169 | 2808 | 6,521.74 |
| 0.43 | 176 | 2716 | 6,465.30 |
| 0.44 | 180 | 2620 | 6,364.97 |
| 0.45 | 185 | 2512 | 6,258.36 |
| 0.46 | 192 | 2395 | 6,162.73 |
| 0.47 | 200 | 2295 | 6,106.29 |
| 0.48 | 208 | 2198 | 6,054.56 |
| 0.49 | 214 | 2100 | 5,976.17 |
| 0.50 | 220 | 2009 | 5,908.76 |
| 0.51 | 226 | 1919 | 5,842.91 |
| 0.52 | 237 | 1826 | 5,835.08 |
| 0.53 | 245 | 1715 | 5,761.39 |
| 0.54 | 255 | 1617 | 5,733.17 |
| 0.55 | 263 | 1532 | 5,700.25 |
| 0.56 | 273 | 1468 | 5,725.33 |
| 0.57 | 283 | 1389 | 5,726.90 |
| 0.58 | 291 | 1324 | 5,725.33 |
| 0.59 | 300 | 1248 | 5,719.06 |
| 0.60 | 308 | 1177 | 5,708.09 |
| 0.61 | 321 | 1118 | 5,778.64 |
| 0.62 | 326 | 1058 | 5,747.28 |
| 0.63 | 336 | 994 | 5,772.37 |
| 0.64 | 346 | 936 | 5,806.86 |
| 0.65 | 353 | 877 | 5,802.15 |
| 0.66 | 362 | 819 | 5,824.10 |
| 0.67 | 375 | 770 | 5,910.33 |
| 0.68 | 380 | 710 | 5,878.97 |
| 0.69 | 388 | 658 | 5,897.78 |
| 0.70 | 393 | 608 | 5,882.11 |
| 0.71 | 403 | 544 | 5,907.19 |
| 0.72 | 413 | 498 | 5,960.49 |
| 0.73 | 427 | 442 | 6,048.29 |
| 0.74 | 438 | 397 | 6,115.70 |
| 0.75 | 442 | 362 | 6,110.99 |
| 0.76 | 463 | 324 | 6,314.80 |
| 0.77 | 475 | 291 | 6,413.57 |
| 0.78 | 484 | 252 | 6,465.30 |
| 0.79 | 503 | 217 | 6,648.72 |
| 0.80 | 515 | 196 | 6,766.30 |
| 0.81 | 525 | 166 | 6,844.69 |
| 0.82 | 533 | 138 | 6,901.13 |
| 0.83 | 542 | 117 | 6,981.08 |
| 0.84 | 549 | 94 | 7,032.82 |
| 0.85 | 558 | 71 | 7,109.64 |
| 0.86 | 566 | 56 | 7,186.45 |
| 0.87 | 577 | 46 | 7,308.74 |
| 0.88 | 588 | 40 | 7,437.29 |
| 0.89 | 594 | 27 | 7,492.16 |
| 0.90 | 604 | 18 | 7,603.47 |
| 0.91 | 608 | 12 | 7,644.23 |
| 0.92 | 613 | 8 | 7,700.67 |
| 0.93 | 617 | 4 | 7,744.57 |
| 0.94 | 621 | 3 | 7,793.16 |
| 0.95 | 623 | 2 | 7,816.68 |

## XGBoost explanations

Global importance averages the absolute contribution of each transformed feature over all test orders. Contributions are in raw log-odds units. With class weighting, the score need not be a calibrated probability of cancellation.

| Transformed feature | Mean absolute SHAP |
| --- | --- |
| numeric__rider_load | 0.448290 |
| numeric__distance_km | 0.426232 |
| numeric__order_value_inr | 0.408251 |
| categorical__payment_mode_cod | 0.401298 |
| numeric__promo_used | 0.235547 |

### Highest XGBoost score, order 107570

Score 0.952398. Base 0.00030077 plus all contributions (+2.99579760) gives 2.99609837 versus raw margin 2.99609780. Absolute error 5.700e-07 passed the 1e-4 check.

| Feature | Signed contribution |
| --- | --- |
| numeric__distance_km | +0.816399 |
| categorical__weather_heavy_rain | +0.760985 |
| categorical__payment_mode_cod | +0.535148 |

For this order, the 10.66 km trip raised the estimated cancellation risk and had the largest individual effect.

### Near median XGBoost score, order 106383

Score 0.303803. Base 0.00030077 plus all contributions (-0.82955628) gives -0.82925551 versus raw margin -0.82925540. Absolute error 1.082e-07 passed the 1e-4 check.

| Feature | Signed contribution |
| --- | --- |
| numeric__distance_km | -0.583298 |
| numeric__order_value_inr | -0.455422 |
| numeric__rider_load | +0.405078 |

For this order, the 1.22 km trip lowered the estimated cancellation risk and had the largest individual effect.

### Lowest XGBoost score, order 104266

Score 0.018255. Base 0.00030077 plus all contributions (-3.98518480) gives -3.98488403 versus raw margin -3.98488474. Absolute error 7.098e-07 passed the 1e-4 check.

| Feature | Signed contribution |
| --- | --- |
| numeric__rider_load | -1.148704 |
| numeric__promo_used | -0.917143 |
| numeric__avg_prep_min | -0.579993 |

For this order, a rider with no other assigned orders lowered the estimated cancellation risk and had the largest individual effect.

## Saved classifier

The pipeline starts with build_features and stores the restaurant frequencies of the full training partition. Its size is 39,423 bytes, below 25 MB. Reloaded probabilities and flags agreed across 2,392 test orders.

- Pipeline `models/cancel_pipeline.joblib`
- Threshold `models/cancel_threshold.json`
- SHA-256 `b196b345cc8712c2db6dec5667cee01014f6674a657dc2fec7b7e05253256d3b`

Only load trusted model files. Deserialization can execute arbitrary code.
