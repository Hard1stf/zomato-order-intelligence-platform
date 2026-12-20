
# Zomato Order Intelligence Platform

An AI/ML capstone project for the IIT Patna × Masai AI/ML program, focused on building a reproducible food-delivery order intelligence system using synthetic data.

## Project Objectives

- Clean, preprocess, and statistically analyse order data.
- Estimate order delivery time using regression models.
- Predict order cancellation risk using classification models.
- Compare traditional machine learning models with a neural network challenger.
- Perform customer segmentation and anomaly detection.
- Build a restaurant recommendation system.
- Develop a retrieval-based customer support assistant with guardrails.
- Serve trained models through an API with monitoring and responsible AI practices.

## Project Status

| Part | Description | Status |
|---|---|---|
| Setup | Development environment and dataset generation | Completed |
| Part A | Data Foundation and Statistical Audit | Completed |
| Part B | Predictive Modelling | Completed |
| Part C | Customer Intelligence | Completed |
| Part D | Support Assistant | Completed |
| Part E | Serving, MLOps and Responsible AI | Pending |

## Environment Setup

### Prerequisites

- Python 3.12
- Conda
- Git

### Create and Activate the Conda Environment

```powershell
conda create -n iitp_3.12 python=3.12 -y
conda activate iitp_3.12
```

If the environment already exists, activate it without recreating it.

### Install Dependencies

Run from the repository root:

```powershell
python -m pip install -r requirements.txt
```

### Verify the Environment

```powershell
python --version
python -c "import numpy, pandas; print('NumPy:', numpy.__version__); print('Pandas:', pandas.__version__)"
```

Initial development environment:

| Component | Version |
|---|---|
| Python | 3.12.12 |
| NumPy | 2.4.2 |
| pandas | 3.0.1 |
| scikit-learn | 1.10.0 |
| SciPy | 1.18.1 |
| Joblib | 1.6.0 |
| XGBoost | 3.4.1 |

Additional dependencies will be added as the corresponding project components are implemented.

## Dataset Generation

The synthetic data generator is provided in the official capstone instructions and is preserved without modification in `data/generate_data.py`.

To reproduce the dataset, run the following command from the repository root:

```powershell
python data/generate_data.py
```

The generator uses a fixed random seed of `2026` and produces six CSV files and two JSON files in the `data/` directory.

The generated datasets are included in this repository. Regeneration is not necessary unless the original datasets need to be reproduced.

## Data Dictionary

### Orders Dataset

File: `data/orders.csv`

The raw orders dataset contains 12,400 rows and 16 columns, including 400 exact duplicate rows and deliberately introduced data quality issues.

| Column | Description |
|---|---|
| `order_id` | Order identifier. |
| `customer_id` | Customer identifier used to join with the customers dataset. |
| `restaurant_id` | Restaurant identifier used to join with the restaurants dataset. |
| `order_ts` | Order timestamp stored in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`. |
| `city` | Customer city, containing inconsistent case, whitespace, and spelling variations. |
| `items` | Number of items in the order. |
| `order_value_inr` | Total basket value in Indian Rupees. Some values are stored as text with currency prefixes and commas. |
| `distance_km` | Distance between the restaurant and customer in kilometres. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Number of orders already assigned to the delivery rider. |
| `weather` | Weather condition: `clear`, `rain`, `heavy_rain`, or the literal text `NA`. |
| `payment_mode` | Payment method used for the order. |
| `promo_used` | Binary indicator (0/1) representing whether a promotion was used. |
| `delivery_time_min` | Delivery time in minutes. Target variable for ETA regression. |
| `cancelled` | Binary indicator (0/1) representing order cancellation. Target variable for cancellation risk classification. |
| `refund_issued` | Binary indicator (0/1) representing whether a refund was issued after the order outcome. A potential source of target leakage. |

### Supporting Datasets

| File | Columns and Description |
|---|---|
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` (1 to 3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`. Used for customer segmentation. |
| `interactions.csv` | `user_id`, `restaurant_id`, and `rating` (1 to 5). A separate rating panel used for restaurant recommendations. The `user_id` is independent of `customer_id`. |
| `tickets.csv` | `ticket_id`, `text`, and `category`. Categories include `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, and `account`. |
| `help_center.json` | Contains 18 synthetic policy documents with `doc_id` and `text`. |
| `golden_set.json` | Contains 16 evaluation questions and their expected document identifiers (`expected_doc_id`). |
| `anomaly_truth.csv` | Contains the `order_id` values of 120 deliberately injected anomalous orders. Used only for evaluating anomaly detection in Part C. |

## Preliminary Data Quality Assessment

The initial inspection of the raw orders dataset produced the following observations:

| Data Quality Check | Result |
|---|---:|
| Total rows | 12,400 |
| Total columns | 16 |
| Exact duplicate rows | 400 |
| Missing distance values | 493 |
| Missing preparation time values | 376 |
| Missing rider load values | 376 |
| Weather values represented by literal NA | 246 |
| Non-positive item counts | 25 |
| Negative distance values | 15 |

Additional data quality issues include inconsistent timestamp formats, inconsistent city names, and currency values stored as text.

The complete data cleaning, exploratory analysis, and statistical audit have been implemented in Part A and documented in `reports/partA_data_audit.md`.

## Reproducibility

All project scripts are executed from the repository root using relative paths.

Configure the Python import path in PowerShell:

```powershell
$env:PYTHONPATH = "."
```

Random seed policy:

- Synthetic data generator: `2026`
- Randomised project implementation and modelling operations: `42`

The complete execution sequence, corresponding outputs, and verification results will be documented as each project component is implemented.

## Part A: Data Foundation and Statistical Audit

Run the complete Part A pipeline from the repository root:

```powershell
$env:PYTHONPATH = "."
python scripts/partA_clean_and_audit.py
```

For Linux and macOS:

```bash
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

### Verified Results

| Metric | Result |
|---|---:|
| Raw orders | 12,400 |
| Cleaned orders | 11,960 |
| Training orders | 9,568 |
| Testing orders | 2,392 |
| Rows removed during cleaning | 440 |
| Training outliers flagged | 124 |
| Testing outliers flagged | 30 |
| Missing values after imputation | 0 |
| Unmatched records after joins | 0 |
| Mean training delivery time | 53.92 minutes |
| 95% confidence interval | 53.62 to 54.21 minutes |

The Pandas and NumPy calculations agree within the required tolerance of 1e-6.

### Generated Outputs

- `data/train.csv`
- `data/test.csv`
- `data/train_imputed.csv`
- `data/test_imputed.csv`
- `reports/partA_data_audit.md`

The non-imputed training and testing datasets are retained for model development with preprocessing inside cross-validation folds.

## Part B: Predictive Modelling

### Delivery-Time Regression

Run the complete ETA regression pipeline after executing Part A.

For Windows PowerShell:

```powershell
$env:PYTHONPATH = "."
python scripts/partB_eta.py
```

For Linux and macOS:

```bash
PYTHONPATH=. python scripts/partB_eta.py
```

The regression pipeline evaluates seven model families using shared feature engineering, leakage-safe preprocessing, five-fold cross-validation, exhaustive grid search, and randomized hyperparameter search.

The original Part A test dataset is reserved for final evaluation after model selection.

### Verified Regression Results

| Metric | Result |
|---|---:|
| Selected model | Lasso Regression |
| Selected alpha | 0.01 |
| Best mean cross-validation RMSE | 4.793707 minutes |
| Validation RMSE | 4.784086 minutes |
| Baseline test RMSE | 14.749624 minutes |
| Final test RMSE | 4.914441 minutes |
| Final test MAE | 3.527342 minutes |
| Final test R-squared | 0.888975 |
| Required RMSE improvement | 30% |
| Achieved RMSE improvement | 66.68% |
| Experiment records | 63 |
| Serialized model size | 3,448 bytes |

The selected pipeline satisfies the required test RMSE improvement and model size criteria.

Prediction agreement was verified after reloading the serialized pipeline.

### Generated Outputs

- `models/eta_pipeline.joblib`
- `experiments/experiment_log.csv`
- `reports/partB_eta_model.md`

Detailed model comparisons, hyperparameter searches, coefficient analysis, feature importance, residual analysis, and serialization verification are documented in the ETA regression report.

### Regression Model Limitations

Prediction errors increase across the known delivery-distance bands. Orders with missing distance information have substantially higher prediction errors.

The model is trained on synthetic data, and the reported performance does not establish its generalizability to real delivery operations.

Preparation-time estimates and current rider workload are assumed to be available at prediction time.

### Cancellation-Risk Classification

After the Part A split, run from the repository root with the project import path configured.

```powershell
python scripts/partB_cancel.py
```

A successful run ends with `Cancellation-risk checks passed. Report written to reports/partB_cancel_risk.md`.

Five classifiers share the same stratified folds. The highest mean average precision
determines which model supplies out-of-fold scores for the cost sweep. The threshold
is fixed before test evaluation. Training and inference use the same order-time inputs.

- `reports/partB_cancel_risk.md` contains the comparison, leakage audit, cost sweep and explanations.
- `models/cancel_pipeline.joblib` contains the fitted feature transformation, preprocessing and classifier.
- `models/cancel_threshold.json` contains the operating threshold and model file hash.

A flag requests a confirmation call. A weighted classifier score may differ from
the true cancellation probability. Only load trusted model files.

### Neural Network Challenger

Run after cancellation-risk classification from the repository root, with the
project import path configured. The network runs on the CPU. Use the fitted
classifier and matching threshold file created by your own local run.

```powershell
python scripts/partB_neural.py
```

The script saves the best validation checkpoint to `models/cancel_mlp.pt`.
It verifies reloaded logits and compares the neural network and the incumbent
on the same test orders. Each operating threshold is chosen before test scoring.

A successful run ends with `Neural challenger checks passed. Report written to reports/partB_neural_challenger.md`.

Keep the fitted cancellation pipeline alongside the weights. It supplies the
feature order, restaurant frequencies, scaling, imputation and category encoding
needed to reproduce the network inputs.

## Part C: Customer Intelligence

From the repository root with the project import path configured, run the checks and analysis.

```powershell
python -m unittest discover -s tests -p "test_customer_intelligence.py" -v
python scripts/partC_customer_intelligence.py
```

The checks cover the Dunn index, anomaly scoring, cold starts, neighbour weights and tie handling.
A successful analysis ends with `Customer intelligence checks passed. Report written to reports/partC_customer_intelligence.md`.

The report covers customer profiles, PCA, basket anomaly detection and restaurant recommendations.
It uses the original customer and ratings files and the cleaned, non-imputed order split.
The ratings panel has independent user IDs. Both rating errors use training data alone for fitting.
The final recommendations exclude every rated restaurant after a full refit.

## Part D: Support Assistant

Run from the repository root in the activated environment with the project import path set.

```powershell
python -m unittest discover -s tests -p "test_support_assistant.py" -v
python scripts/partD_build_index.py
python scripts/partD_support_assistant.py
```

The index command prints the collection count, dimension, metadata-filtered query and cosine checks.
The evaluation command prints the complete report and ends with `Support assistant checks passed. Report written to reports/partD_support_assistant.md`.
On the first evaluation, enter eight independent human accuracy ratings when prompted; they are saved with the evaluated questions and answers in `data/human_accuracy_scores.json`. Subsequent runs reuse these ratings if the answers are unchanged.

The free, CPU-only generation choice is the deterministic stub for triage JSON, extractive policy answers, security classification and the overlap judge. This keeps the repeated evaluations practical on the constrained laptop without a large language-model download. No LLM performance claim is made. The index first attempts the pinned revision of sentence-transformers/all-MiniLM-L6-v2 and the cross-encoder/ms-marco-MiniLM-L6-v2 on CPU. If either load fails, that particular component uses the permitted TF-IDF or hybrid fallback, with the actual backend and failure recorded in the report and `app/support_config.json`. For explicit offline lexical reproduction, use `python scripts/partD_build_index.py --fallback` before evaluation. Use the same backend as the committed report to reproduce the human scores.

The local Chroma store and model caches are not committed. The corpus includes policy IDs, and the same embedding model is used for documents and questions. The selection and threshold are based on the golden and out-of-scope sets; the resulting measured rates are not an independent production estimate. `app/support.py` exposes the inference functions shared with the API. Guardrails reduce specific risks but do not guarantee safe or correct responses.

## Project Scope

This project uses exclusively synthetic data generated for educational purposes.

It is an independent educational implementation of a food-delivery order intelligence system and does not use real Zomato customer, restaurant, or order data.
