# Model card: Cancellation-Risk Classification

## Intended use

Weighted XGBoost to prioritise voluntary confirmation and human support. Never cancel orders automatically or penalise customers based on a flag.

## Data and evaluation

Training: 9,568 cleaned synthetic orders, seed 42, with 2,392 held-out test orders. The fitted pipelines contain shared order-time features, training restaurant frequencies and training-only preprocessing.

Artifact SHA-256: b196b345cc8712c2db6dec5667cee01014f6674a657dc2fec7b7e05253256d3b. Threshold 0.55 chosen on training out-of-fold scores.

| Metric | Held-out value |
| --- | --- |
| Average precision | 0.333786 |
| ROC-AUC | 0.799360 |
| Recall | 0.636943 |
| Precision | 0.204082 |
| Positive rate | 0.065635 |
| False negatives | 57 |
| False positives | 390 |

## Segments

| City | Orders | Actual positives | Selection rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.2046 | 0.6364 | 0.1753 | 0.1981 |
| Delhi | 450 | 25 | 0.1822 | 0.6400 | 0.1553 | 0.1951 |
| Hyderabad | 426 | 29 | 0.1925 | 0.6552 | 0.1587 | 0.2317 |
| Mumbai | 525 | 29 | 0.2362 | 0.6897 | 0.2097 | 0.1613 |
| Pune | 473 | 41 | 0.2030 | 0.5854 | 0.1667 | 0.2500 |

Demographic parity difference 0.053968; equal-opportunity difference 0.104289; selection ratio 0.771505.

## Limitations and ethics

Weighted scores need separate calibration before interpretation as probabilities. Most flagged orders do not cancel. Small city samples give uncertain rates, and the synthetic population does not establish real-world fairness. The neural challenger had lower average precision and higher proxy cost. Confirm or override flags with a human, monitor disparities and false alarms, and validate on independent real data before deployment.
