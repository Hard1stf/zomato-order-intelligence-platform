# Part B: Neural Network Challenger

## Data and preprocessing

The stratified split (seed 42) used 7,654 orders to train the network and 1,914 for validation. Both models scored the same 2,392 held-out orders in the same order.

The network reuses the saved classifier's feature builder and fitted preprocessor. The dense inputs use float32. These transformations include feature statistics from the full training pool, including the validation rows. Validation therefore measures the network conditional on fixed transformations. Test rows contributed no fit statistics.

## Architecture and parameter count

36 inputs feed hidden layers of 64 and 32 units. Each hidden linear layer uses batch normalization before ReLU. The final linear layer returns one logit. All linear weights use Kaiming normal initialization with zero biases.

- Linear weights and biases = (36 + 1) × 64 + (64 + 1) × 32 + (32 + 1).
- Batch normalization adds 2 × (64 + 32) trainable scales and shifts. Running statistics are buffers.
- Formula total = 4,673. PyTorch total = 4,673. Equality passed.

## Optimization and checkpoint

Weighted BCEWithLogitsLoss uses 7,153 / 501 = 14.277445 for cancellations. Adam trains on shuffled batches of 256. ReduceLROnPlateau halves the rate after three consecutive epochs without improvement. Early stopping uses patience 8 and a limit of 60 epochs. Validation uses evaluation mode with gradients disabled. PR-AUC means average precision.

| Epoch | Training loss | Validation PR-AUC | Learning rate used | Checkpoint |
|---:|---:|---:|---:|---|
| 1 | 1.29953277 | 0.18702338 | 0.001000000 |  |
| 2 | 1.14561063 | 0.24636171 | 0.001000000 |  |
| 3 | 1.09222237 | 0.26797133 | 0.001000000 |  |
| 4 | 1.05956724 | 0.28015270 | 0.001000000 |  |
| 5 | 1.03152135 | 0.27999761 | 0.001000000 |  |
| 6 | 1.00831705 | 0.28842183 | 0.001000000 | Best |
| 7 | 0.99007881 | 0.27969276 | 0.001000000 |  |
| 8 | 0.96869850 | 0.27671917 | 0.001000000 |  |
| 9 | 0.95100993 | 0.27953182 | 0.001000000 |  |
| 10 | 0.93848994 | 0.27787975 | 0.000500000 |  |
| 11 | 0.93919150 | 0.27892426 | 0.000500000 |  |
| 12 | 0.92437865 | 0.27088987 | 0.000500000 |  |
| 13 | 0.91529023 | 0.27475229 | 0.000250000 |  |
| 14 | 0.91395715 | 0.27126334 | 0.000250000 |  |

Training ended at epoch 14 (early stopping). The best weights from epoch 6 were saved in `models/cancel_mlp.pt` (25,333 bytes). A fresh network reproduced the validation logits with maximum absolute error 0.000e+00, within 1e-6.

## Operating thresholds

Each model minimizes (120 × FN + 15 × FP) × 1,000 / N across 91 thresholds from 0.05 to 0.95 in steps of 0.01. Ties favour lower thresholds. The classifier keeps its saved out-of-fold threshold. The network uses the best checkpoint's validation scores, with minimum validation cost INR 5,164.58 per 1,000. Sharing validation data for stopping and threshold selection may make that cost optimistic. Both thresholds were fixed before test evaluation.

## Held-out comparison

| Model | Threshold | PR-AUC | Recall | Precision | FN | FP | INR per 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 0.55 | 0.333786 | 0.636943 | 0.204082 | 57 | 390 | 5,305.18 |
| Neural network | 0.72 | 0.260384 | 0.331210 | 0.231111 | 105 | 173 | 6,352.42 |

## Serving recommendation

Serve XGBoost under the stated costs. The absolute cost difference is INR 1,047.24 per 1,000 orders. XGBoost has the higher PR-AUC (0.3338). At the chosen threshold, XGBoost catches 63.7% of cancellations and 20.4% of flags are correct. XGBoost has an interpretability advantage because the existing SHAP analysis explains individual scores. The network would need equivalent explanations. Monitor missed cancellations and false alarms before changing the call policy.
