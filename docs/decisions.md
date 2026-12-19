
# Technical Decisions

This document records important technical decisions made during the development of the project, including their rationale.

## DEC-001: Programming Language and Environment

**Date:** 2026-12-18

**Decision:** Use Python 3.12 with a dedicated Conda environment.

**Rationale:** Provides an isolated development environment and follows the Python version requirements specified in the capstone instructions.

## DEC-002: Synthetic Data Generation

**Date:** 2026-12-18

**Decision:** Preserve the official synthetic data generator without modification and commit all generated datasets.

**Rationale:** Ensures compliance with the capstone requirements and reproducibility of the original dataset.

## DEC-003: Dependency Management

**Date:** 2026-12-18

**Decision:** Maintain explicitly pinned dependency versions in requirements.txt.

**Rationale:** Reduces dependency-related inconsistencies when reproducing the project.

## DEC-004: Repository Structure

**Date:** 2026-12-18

**Decision:** Follow the repository structure prescribed in the official capstone instructions.

**Rationale:** Maintains compliance and makes individual project components easier to locate and evaluate.

## DEC-005: Random Seed Policy

**Date:** 2026-12-18

**Decision:** Retain seed 2026 for the original data generator and use seed 42 for randomised project implementation and modelling operations.

**Rationale:** Follows the prescribed reproducibility requirements.

## DEC-006: Data Leakage Prevention

**Date:** 2026-12-18

**Decision:** Split the cleaned orders dataset before calculating data-dependent preprocessing statistics. Use training data for preprocessing parameter estimation and model selection.

**Rationale:** Prevents information leakage from the held-out test dataset and supports valid model evaluation.


## DEC-007: Explicit Handling of Missing Values

**Date:** 2026-12-19

**Decision:** Load the raw orders dataset using keep_default_na=False and na_values=[""].

**Rationale:** Preserves literal "NA" weather values until the string standardization step while correctly identifying empty fields as missing values.

## DEC-008: Sequential Data Cleaning

**Date:** 2026-12-19

**Decision:** Apply duplicate removal, string standardization, data type correction, and impossible-value removal in the prescribed order.

**Rationale:** Ensures systematic cleaning and allows the effect of each operation to be measured independently.

## DEC-009: Explicit Timestamp Parsing

**Date:** 2026-12-19

**Decision:** Parse year-first and day-first timestamps separately using their respective explicit date formats.

**Rationale:** Prevents ambiguous dates from being incorrectly interpreted and preserves the accuracy of order timestamps.

## DEC-010: Preserve Missing Values During Cleaning

**Date:** 2026-12-19

**Decision:** Retain missing numerical values and missing weather information during the initial cleaning process.

**Rationale:** Missing-value imputation must occur after the train/test split so that preprocessing statistics are derived exclusively from training data.

## DEC-011: Stratified Train/Test Split

**Date:** 2026-12-19

**Decision:** Use an 80/20 train/test split with random seed 42 and stratification based on the cancelled column.

**Rationale:** Preserves approximately the same cancellation class proportions in the training and testing datasets while maintaining reproducibility.

## DEC-012: IQR-Based Outlier Detection

**Date:** 2026-12-19

**Decision:** Calculate outlier fences using 1.5 times the interquartile range of training order values and apply the same boundaries to both datasets.

**Rationale:** Identifies unusual order values without using test data to determine the outlier boundaries.

Flagged orders are retained because they are relevant to the anomaly detection tasks in Part C.

## DEC-013: Median and Mode Imputation

**Date:** 2026-12-19

**Decision:** Use training medians for missing distance, preparation time, and rider load values. Use the training mode for missing weather values.

**Rationale:** The median is less sensitive to extreme numerical values than the mean. The mode provides a representative observed category for missing categorical values.

All imputation parameters are calculated exclusively from training data to prevent data leakage.

## DEC-014: Separate Imputed and Non-Imputed Datasets

**Date:** 2026-12-19

**Decision:** Maintain four separate datasets:

- data/train.csv
- data/test.csv
- data/train_imputed.csv
- data/test_imputed.csv

**Rationale:** Non-imputed datasets allow missing-value handling within model training pipelines and cross-validation. Imputed datasets support the statistical analysis and subsequent analytical tasks.

Both dataset variants preserve the same train/test order membership.

## DEC-015: Consistent CSV Line Endings

**Date:** 2026-12-19

**Decision:** Generate split datasets using LF line endings and configure Git attributes to preserve consistent CSV line endings.

**Rationale:** Supports consistent dataset serialization and reproducible SHA-256 hashes for experiment tracking across operating systems.

## DEC-016: Dataset Merging Strategy

**Date:** 2026-12-19

**Decision:** Use left joins to merge the imputed training orders with restaurant and customer datasets using restaurant_id and customer_id respectively.

**Rationale:** Preserves all training orders while enriching them with relevant restaurant and customer attributes.

Use named merge indicators and many-to-one relationship validation to identify unmatched records and prevent unintended row multiplication.

## DEC-017: Preserve Order City During Merging

**Date:** 2026-12-19

**Decision:** Remove the city column from the customer dataset before merging.

**Rationale:** Preserves the original order city and avoids duplicate or ambiguous city columns in the merged dataset.

## DEC-018: Training-Only Exploratory Analysis

**Date:** 2026-12-19

**Decision:** Perform grouped delivery statistics and numerical analysis exclusively on the imputed training dataset.

**Rationale:** Prevents the held-out test dataset from influencing exploratory analysis and subsequent modelling decisions.

## DEC-019: Independent Numerical Verification

**Date:** 2026-12-19

**Decision:** Recalculate Pandas delivery statistics using vectorized NumPy Boolean masks and broadcasting.

**Rationale:** Provides an independent verification of grouped analytical calculations while avoiding Python loops over individual data rows.

Use a maximum absolute difference tolerance of 1e-6 to account for floating-point arithmetic differences.
