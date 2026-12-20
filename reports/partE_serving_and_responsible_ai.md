# Part E: Serving, MLOps and Responsible AI

## Service design

FastAPI loads the trusted, saved Lasso and XGBoost pipelines once per process. The first fitted step runs the same feature builder as training with persisted restaurant counts. Pydantic validates requests; the cancellation threshold comes from the hashed artifact configuration. The support route uses the Part D assistant, or refuses safely when its local index or cached model is unavailable.

The release gates, API parity checks and 200-request monitoring measurements are executed separately and recorded in docs/verification_log.md. P99 exposes the slowest tail of requests that an average can hide. The metrics are in-process diagnostic measurements, not a production performance benchmark.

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

## Privacy inventory

All records are synthetic. This conservative classification considers the analogous fields in a real system; unique synthetic record keys are treated as linkable identifiers, not actual names. Outcomes and behavioural attributes can aid reidentification when combined.

| Data file | Column or key | Classification | Reason |
| --- | --- | --- | --- |
| anomaly_truth.csv | order_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| customers.csv | customer_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| customers.csv | city | Quasi-identifier | Can contribute to linkage with other attributes |
| customers.csv | monthly_orders | Quasi-identifier | Can contribute to linkage with other attributes |
| customers.csv | avg_order_value_inr | Quasi-identifier | Can contribute to linkage with other attributes |
| customers.csv | promo_share | Quasi-identifier | Can contribute to linkage with other attributes |
| customers.csv | late_night_share | Quasi-identifier | Can contribute to linkage with other attributes |
| golden_set.json | expected_doc_id | Non-identifying | Policy, environmental or evaluation category in this dataset |
| golden_set.json | question | Quasi-identifier | Free text may expose identifiers |
| help_center.json | doc_id | Non-identifying | Policy, environmental or evaluation category in this dataset |
| help_center.json | text | Non-identifying | Fixed synthetic policy text, not a customer message |
| human_accuracy_scores.json | answer | Quasi-identifier | Free text may expose identifiers |
| human_accuracy_scores.json | question | Quasi-identifier | Free text may expose identifiers |
| human_accuracy_scores.json | score | Non-identifying | Policy, environmental or evaluation category in this dataset |
| interactions.csv | user_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| interactions.csv | restaurant_id | Quasi-identifier | Can contribute to linkage with other attributes |
| interactions.csv | rating | Quasi-identifier | Can contribute to linkage with other attributes |
| oos_questions.json | domain | Non-identifying | Policy, environmental or evaluation category in this dataset |
| oos_questions.json | question | Quasi-identifier | Free text may expose identifiers |
| orders.csv | order_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| orders.csv | customer_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| orders.csv | restaurant_id | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | order_ts | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | city | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | items | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | order_value_inr | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | distance_km | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | prep_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | rider_load | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | weather | Non-identifying | Policy, environmental or evaluation category in this dataset |
| orders.csv | payment_mode | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | promo_used | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | delivery_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | cancelled | Quasi-identifier | Can contribute to linkage with other attributes |
| orders.csv | refund_issued | Quasi-identifier | Can contribute to linkage with other attributes |
| restaurants.csv | restaurant_id | Quasi-identifier | Can contribute to linkage with other attributes |
| restaurants.csv | cuisine | Non-identifying | Policy, environmental or evaluation category in this dataset |
| restaurants.csv | rating | Quasi-identifier | Can contribute to linkage with other attributes |
| restaurants.csv | avg_prep_min | Quasi-identifier | Can contribute to linkage with other attributes |
| restaurants.csv | price_tier | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | order_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| test.csv | customer_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| test.csv | restaurant_id | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | order_ts | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | city | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | items | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | order_value_inr | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | distance_km | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | prep_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | rider_load | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | weather | Non-identifying | Policy, environmental or evaluation category in this dataset |
| test.csv | payment_mode | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | promo_used | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | delivery_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | cancelled | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | refund_issued | Quasi-identifier | Can contribute to linkage with other attributes |
| test.csv | is_value_outlier | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | order_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| test_imputed.csv | customer_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| test_imputed.csv | restaurant_id | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | order_ts | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | city | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | items | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | order_value_inr | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | distance_km | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | prep_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | rider_load | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | weather | Non-identifying | Policy, environmental or evaluation category in this dataset |
| test_imputed.csv | payment_mode | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | promo_used | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | delivery_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | cancelled | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | refund_issued | Quasi-identifier | Can contribute to linkage with other attributes |
| test_imputed.csv | is_value_outlier | Quasi-identifier | Can contribute to linkage with other attributes |
| tickets.csv | ticket_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| tickets.csv | text | Quasi-identifier | Free text may expose identifiers |
| tickets.csv | category | Non-identifying | Policy, environmental or evaluation category in this dataset |
| train.csv | order_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| train.csv | customer_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| train.csv | restaurant_id | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | order_ts | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | city | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | items | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | order_value_inr | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | distance_km | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | prep_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | rider_load | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | weather | Non-identifying | Policy, environmental or evaluation category in this dataset |
| train.csv | payment_mode | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | promo_used | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | delivery_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | cancelled | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | refund_issued | Quasi-identifier | Can contribute to linkage with other attributes |
| train.csv | is_value_outlier | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | order_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| train_imputed.csv | customer_id | Direct identifier | Unique linkable entity or event key; synthetic pseudonym here |
| train_imputed.csv | restaurant_id | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | order_ts | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | city | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | items | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | order_value_inr | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | distance_km | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | prep_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | rider_load | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | weather | Non-identifying | Policy, environmental or evaluation category in this dataset |
| train_imputed.csv | payment_mode | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | promo_used | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | delivery_time_min | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | cancelled | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | refund_issued | Quasi-identifier | Can contribute to linkage with other attributes |
| train_imputed.csv | is_value_outlier | Quasi-identifier | Can contribute to linkage with other attributes |

Pseudonymisation replaces identifying values with tokens while allowing linkage or reidentification using additional information. Anonymisation removes or transforms information so individuals cannot reasonably be identified, including through linkage.

Decision: do not store identifiers at all in prediction logs, not even hashes or pseudonyms. A stable pseudonym would still permit tracking people over time and is unnecessary for aggregate operations. Log only timestamps, artifact version, endpoint, prediction, confidence proxy, latency and error flag. Restrict access and retention because timestamps and predictions can still be sensitive in a real deployment. Do not log support questions or request bodies.

## Human oversight

The lower boundary is the Part B 0.50 reference and the upper boundary is the selected 0.55 training out-of-fold cost-minimising threshold. Both were included in the Part B sweep. Scores are uncalibrated prioritisation signals, not certain outcomes.

| Risk score | Action | Test orders | Per 1,000 | Actual cancelled | Actual completed | Proxy cost INR/1,000 |
| --- | --- | --- | --- | --- | --- | --- |
| below 0.50 | No action | 1789 | 747.91 | 51 | 1738 | 2,558.53 |
| 0.50 to below 0.55 | Proactive confirmation message | 113 | 47.24 | 6 | 107 | 301.00 |
| 0.55 or above | Human support call | 490 | 204.85 | 100 | 390 | 2,445.65 |

The Part B proxy charges INR 120 for each missed cancellation and INR 15 for each unnecessary call. With a call at 0.55, the historical proxy cost is INR 5,305.18/1,000; calling from 0.50 raises it to INR 5,675.17/1,000. For messages, conservatively count the missed-cancellation cost until a trial estimates their price and effect. Extra message cost is not known and is not included. These retrospective proxies do not show that messages or calls prevent cancellations.

A human reviews high-risk flags and can override them; no order is rejected, price changed or customer penalised solely from a model score.

## Documentation

Both model cards contain held-out aggregate and segment results. The risk register and release decisions are in docs/decisions.md.
The ETA quality proxy is relative test RMSE improvement (66.68%, RMSE 4.914441 minutes); it is not a calibrated per-request confidence. Cancellation confidence is the uncalibrated score for the binary decision.
