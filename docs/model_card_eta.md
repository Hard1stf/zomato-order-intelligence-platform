# Model card: Delivery-Time Estimation

## Intended use

Lasso regression for approximate delivery-time planning on synthetic data. It is not a contractual ETA or a reason to penalise a rider.

## Data and evaluation

Training: 9,568 cleaned synthetic orders, seed 42, with 2,392 held-out test orders. The fitted pipelines contain shared order-time features, training restaurant frequencies and training-only preprocessing.

Artifact SHA-256: bcc76d216bfd3067ad37c76611d5787f6ee1d69722433900fd28c9ebfd72d3eb.

| Metric | Held-out value |
| --- | --- |
| RMSE (minutes) | 4.914441 |
| MAE (minutes) | 3.527342 |
| R-squared | 0.888975 |
| Mean baseline RMSE | 14.749624 |
| Relative improvement | 66.68% |

## Segments

| Segment type | Segment | Orders | RMSE | MAE |
| --- | --- | --- | --- | --- |
| city | Bengaluru | 518 | 4.615278 | 3.468459 |
| city | Delhi | 450 | 4.740908 | 3.365361 |
| city | Hyderabad | 426 | 4.921411 | 3.403474 |
| city | Mumbai | 525 | 4.818789 | 3.554913 |
| city | Pune | 473 | 5.462561 | 3.826889 |
| band | distance missing | 91 | 13.800077 | 10.193765 |
| band | long | 485 | 5.228785 | 4.104418 |
| band | medium | 866 | 4.152493 | 3.287099 |
| band | short | 950 | 3.590647 | 2.813157 |

## Limitations and ethics

Missing distance has much higher error. Real traffic, weather, restaurant coverage and rider estimates can differ from synthetic data. Monitor error by city and distance, provide ranges or uncertainty after calibration, and allow human corrections. The logged ETA confidence is only the overall held-out relative RMSE improvement, not a per-order probability. Do not use predictions to rate workers or deny service.
