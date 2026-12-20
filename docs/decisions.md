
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

## DEC-020: Logarithmic Transformation for Skewness Analysis

**Date:** 2026-12-19

**Decision:** Use the natural log1p transformation to compare the original and transformed skewness of delivery time and order value.

**Rationale:** Logarithmic transformations can reduce positive skewness. The log1p function supports zero values and compresses large numerical values.

The transformation is performed for exploratory analysis and does not overwrite the original datasets.

## DEC-021: Correlation Analysis

**Date:** 2026-12-19

**Decision:** Use Pearson correlation to identify the three numerical features with the strongest absolute linear association with delivery time.

**Rationale:** Provides an interpretable measure of linear association. Identifiers and post-outcome variables are excluded to avoid misleading relationships.

Correlation does not establish causation.

## DEC-022: Normality-Based Statistical Test Selection

**Date:** 2026-12-19

**Decision:** Perform the Shapiro-Wilk normality test on reproducible samples of 500 observations from clear and rainy weather groups.

Select Welch's t-test and one-way ANOVA when neither normality test rejects the null hypothesis. Otherwise, use Mann-Whitney U and Kruskal-Wallis, following the prescribed selection rule.

**Rationale:** Rank-based tests provide alternatives when the normality assumption is questionable.

The measured normality results led to the selection of Mann-Whitney U and Kruskal-Wallis.

## DEC-023: Chi-Square Independence Test

**Date:** 2026-12-19

**Decision:** Use a chi-square test of independence to examine the relationship between payment mode and order cancellation.

**Rationale:** Both variables are categorical. The test evaluates whether their observed frequency distribution differs from the expected distribution under independence.

Statistical association is not interpreted as a causal relationship.

## DEC-024: Statistical Significance and Confidence Interval

**Date:** 2026-12-19

**Decision:** Use a significance level of 0.05 for hypothesis testing and calculate a 95% confidence interval for mean delivery time using the prescribed normal approximation.

**Rationale:** Provides consistent statistical decision criteria and quantifies uncertainty around the estimated population mean.

Failure to reject a null hypothesis is not interpreted as proof that it is true.

## DEC-025: Delivery-Time Regression Objective

**Date:** 2026-12-19

**Decision:** Formulate delivery-time estimation as a supervised regression problem using delivery_time_min as the target variable.

Use RMSE as the primary evaluation metric, with MAE and R-squared as supplementary metrics.

**Rationale:** RMSE expresses prediction errors in minutes and penalizes larger prediction errors more heavily.

The final regression model must reduce test RMSE by at least 30 percent relative to the training-mean baseline, as specified in the capstone instructions.

## DEC-026: Mean Baseline Model

**Date:** 2026-12-19

**Decision:** Use a mean-based DummyRegressor as the delivery-time estimation baseline.

**Rationale:** Provides a simple reference against which the performance of trained regression models can be evaluated.

The development validation baseline uses the mean target value of the development training subset. The final test baseline will use the mean target value of the full training dataset.

## DEC-027: ETA Validation Split

**Date:** 2026-12-19

**Decision:** Create an additional 80/20 development training and validation split exclusively from the original Part A training dataset using random seed 42.

Reuse the same validation split throughout the ETA modelling stage.

**Rationale:** Provides a consistent validation dataset for model comparison while preserving the original test dataset for final evaluation.

## DEC-028: Pipeline-Based Model Preprocessing

**Date:** 2026-12-19

**Decision:** Use the non-imputed train.csv and test.csv datasets for predictive modelling.

Integrate imputation, scaling, and categorical encoding into scikit-learn pipelines.

**Rationale:** Allows preprocessing parameters to be learned separately within each model-fitting operation and cross-validation training fold.

This prevents validation and test observations from influencing fitted preprocessing statistics.

## DEC-029: Shared Feature Engineering

**Date:** 2026-12-19

**Decision:** Implement a shared build_features() function in src/features.py and integrate it as the first step of predictive model pipelines using FunctionTransformer.

**Rationale:** Maintains consistent feature construction across model training, evaluation, and API serving while reducing the risk of training-serving inconsistencies.

## DEC-030: Restaurant Feature Construction

**Date:** 2026-12-19

**Decision:** Enrich order records with restaurant attributes using a validated many-to-one left join.

Encode restaurant_id using order frequencies calculated from the original training dataset. Previously unseen restaurant identifiers receive a frequency of zero.

**Rationale:** Restaurant attributes and order frequencies provide predictive information without directly exposing arbitrary restaurant identifiers to the model.

The training frequency dictionary does not use target values and is calculated according to the exception permitted in the capstone instructions.

## DEC-031: Temporal, Interaction, and Binned Features

**Date:** 2026-12-19

**Decision:** Extract hour and peak-hour indicators from order timestamps, encode hour using sine and cosine transformations, construct a distance-weather interaction feature, and divide delivery distance into short, medium, and long bands.

Use distance boundaries of 3 km and 6 km.

**Rationale:** Represents temporal patterns, combined feature effects, and interpretable delivery-distance categories that may contribute to predictive performance.

## DEC-032: Prediction-Time Feature Availability

**Date:** 2026-12-19

**Decision:** Exclude order identifiers, customer identifiers, untransformed restaurant identifiers, the delivery-time target, cancellation status, and refund status from the final ETA feature set.

Retain prep_time_min and rider_load under the assumption that estimated preparation time and current rider workload are available when an ETA is requested.

**Rationale:** Prevents identifiers and post-outcome information from introducing misleading predictive relationships or target leakage.

The serving implementation must respect these availability assumptions.

## DEC-033: Numerical and Categorical Preprocessing

**Date:** 2026-12-19

**Decision:** Use median imputation and standard scaling for numerical features. Use most-frequent imputation and one-hot encoding for categorical features.

Configure categorical encoding to ignore previously unseen categories.

**Rationale:** Provides consistent numerical feature scales, handles missing observations, and transforms categorical values into model-compatible numerical representations.

## DEC-034: Linear-Family Encoding and Matrix Rank

**Date:** 2026-12-19

**Decision:** Drop the first encoded category for each categorical feature when training linear-family regression models.

Verify full column rank of the preprocessed design matrix, including the intercept column.

**Rationale:** Avoids exact linear dependence between complete dummy-variable sets and the intercept, improving the identifiability of individual regression coefficients.

Tree-based and other eligible model families may retain the complete one-hot representation.

## DEC-035: ETA Model Selection and Test Isolation

**Date:** 2026-12-19

**Decision:** Perform model comparison and hyperparameter selection using cross-validation and the predefined development validation split.

Reserve the original test dataset for final reporting after model selection, including the additional baseline and Random Forest reporting figures required by the capstone instructions.

**Rationale:** Prevents test-set performance from influencing modelling decisions and supports an unbiased assessment of the selected model.

## DEC-036: Regression Cross-Validation Strategy

**Date:** 2026-12-20

**Decision:** Use five-fold cross-validation with shuffling enabled and random seed 42 for ETA regression model comparison.

Reuse the same cross-validation configuration across all evaluated regression models.

**Rationale:** Provides a consistent and reproducible evaluation protocol while reducing dependence on a single training and validation partition.

## DEC-037: Classical Regression Model Selection

**Date:** 2026-12-20

**Decision:** Evaluate Linear Regression, K-Nearest Neighbours, Ridge, Lasso, and ElasticNet using the shared feature engineering and preprocessing pipeline.

Select the best configuration within each model family using mean cross-validated RMSE.

**Rationale:** Comparing different regression approaches establishes whether regularization or distance-based learning provides measurable improvements over ordinary linear regression.

## DEC-038: Exhaustive Hyperparameter Search

**Date:** 2026-12-20

**Decision:** Use GridSearchCV to evaluate odd KNN neighbour counts from 3 to 31 and eight logarithmically spaced alpha values between 0.0001 and 1000 for Ridge, Lasso, and ElasticNet.

Use a fixed l1_ratio of 0.5 for ElasticNet.

**Rationale:** Provides systematic hyperparameter evaluation while limiting computational requirements.

The ElasticNet mixing parameter is fixed, while its regularization strength is selected through cross-validation.

## DEC-039: Regression Coefficient Interpretation

**Date:** 2026-12-20

**Decision:** Interpret the three largest Linear Regression coefficients by absolute magnitude and identify coefficients set exactly to zero by Lasso.

Associate one-hot encoded coefficients with their omitted reference categories.

**Rationale:** Improves model interpretability and demonstrates the feature-selection behavior of L1 regularization.

Numerical coefficients represent changes associated with a one-standard-deviation increase in a scaled feature. Categorical coefficients represent differences from the reference category, holding other model features constant.

## DEC-040: Reproducible Experiment Tracking

**Date:** 2026-12-20

**Decision:** Record every evaluated regression configuration in experiments/experiment_log.csv using the prescribed schema.

Calculate the SHA-256 hash of data/train.csv and include it as the data version for every experiment.

Record cross-validation mean RMSE, cross-validation RMSE standard deviation, and holdout validation RMSE for each configuration.

**Rationale:** Maintains traceability between training data, model configurations, and measured performance.

Test metrics remain empty until the final model has been selected.

## DEC-041: Automated Regression Reporting

**Date:** 2026-12-20

**Decision:** Generate regression comparison tables, hyperparameter search results, and coefficient analysis directly from fitted models and experiment records.

**Rationale:** Ensures that reported numerical results originate from actual code execution and can be reproduced without manual transcription of model metrics.

## DEC-042: Bounded Random Forest Configuration

**Date:** 2026-12-20

**Decision:** Evaluate a Random Forest regressor using 100 trees, maximum depth 12, minimum leaf size 8, bootstrap sampling, and out-of-bag scoring.

**Rationale:** Bounds computational requirements and model complexity while supporting the required out-of-bag evaluation.

## DEC-043: Tree-Based Feature Importance

**Date:** 2026-12-20

**Decision:** Evaluate Random Forest features using impurity-based importance and permutation importance on the fixed ETA validation dataset.

**Rationale:** Provides complementary interpretations of how features contribute to the fitted model and its predictive performance.

Impurity-based importance measures reductions in training split impurity, while permutation importance measures performance degradation when feature values are shuffled.

## DEC-044: Randomized XGBoost Hyperparameter Search

**Date:** 2026-12-20

**Decision:** Evaluate 20 XGBoost hyperparameter configurations using RandomizedSearchCV with random seed 42 and the existing five-fold cross-validation protocol.

**Rationale:** Explores multiple model configurations while limiting computational requirements compared with exhaustive search over the complete parameter space.

## DEC-045: Independent Early-Stopping Diagnostic

**Date:** 2026-12-20

**Decision:** Demonstrate XGBoost early stopping using the fixed ETA development training and validation split, with a maximum of 500 boosting rounds and patience of 25 rounds.

Do not enable early stopping during cross-validation.

**Rationale:** Prevents cross-validation errors caused by missing evaluation sets and demonstrates validation-based control of boosting iterations.

The validation-informed early-stopping diagnostic is excluded from final model selection.

## DEC-046: Final ETA Model Selection

**Date:** 2026-12-20

**Decision:** Select Lasso Regression with alpha equal to 0.01 as the final ETA model based on the lowest observed mean cross-validation RMSE.

Refit the selected pipeline on the complete original training dataset before final test evaluation.

**Rationale:** Lasso achieved the lowest mean cross-validation RMSE among the evaluated candidate configurations.

The differences between the best linear-family models were small; selection does not establish statistically significant superiority.

## DEC-047: Residual and Segment Analysis

**Date:** 2026-12-20

**Decision:** Evaluate prediction residuals using actual delivery time minus predicted delivery time.

Report overall error statistics, city-level performance, and performance across short, medium, and long delivery-distance bands. Orders with missing distance values are evaluated separately.

**Rationale:** Aggregate evaluation metrics can conceal differences in prediction reliability across operational segments.

The observed results demonstrate increasing residual spread across known-distance bands and substantially higher prediction errors for orders with missing distance values.

## DEC-048: Final Model Serialization

**Date:** 2026-12-20

**Decision:** Serialize the final ETA pipeline using joblib with compression level 3.

Record its file size and SHA-256 hash, verify compliance with the 25 MB size limit, and assert prediction agreement after reloading the artifact.

**Rationale:** Preserves fitted preprocessing and model parameters for reproducible inference and future API integration.

Only trusted model artifacts should be deserialized.

## DEC-049: Final Experiment Record

**Date:** 2026-12-20

**Decision:** Maintain exactly one experiment record with run_id equal to FINAL, containing the selected model's test RMSE, MAE, and R-squared.

Keep test metrics empty in every other experiment record.

**Rationale:** Separates model selection evidence from final test reporting and enforces the prescribed experiment tracking protocol.

## DEC-050: Cancellation Risk at Order Placement

**Date:** 2026-12-20

**Decision:** Treat cancellation as the positive class. Read the non-imputed Part A split and reuse the ETA assumptions about estimated preparation time and current rider workload. Restrict the two outcome fields to an isolated leakage demonstration.

**Rationale:** Refunds and actual delivery duration become available too late to decide whether to call a customer at placement. An explicit input list also excludes the target and transaction identifiers.

## DEC-051: Imbalanced Classification and Model Selection

**Date:** 2026-12-20

**Decision:** Compare default logistic regression, balanced logistic regression, logistic regression with SMOTE, a balanced random forest and weighted XGBoost on the same five shuffled stratified folds with seed 42. Rank by mean average precision and flag close results using the leading model's fold standard deviation.

**Rationale:** A majority-only prediction can appear accurate while missing all cancellations. Average precision summarizes how well the model prioritizes cancellations across operating thresholds.

## DEC-052: Fold-Specific Preprocessing and Resampling

**Date:** 2026-12-20

**Decision:** Fit restaurant counts, imputers, scalers, encoders and class weights on each training partition. Apply SMOTE inside an imbalanced-learn pipeline during fitting only. Refit the selected pipeline on the full training set.

**Rationale:** Validation orders retain their observed class distribution. Synthetic rows cannot influence their own validation scores. The fitted feature builder carries training counts into inference.

## DEC-053: Cost-Based Confirmation Threshold

**Date:** 2026-12-20

**Decision:** Use one out-of-fold score per training order. Sweep 0.05 to 0.95 inclusive by 0.01. Charge INR 120 per missed cancellation and INR 15 per unnecessary call. Minimize cost per 1,000 orders and prefer the lower threshold on an exact tie.

**Rationale:** Each missed cancellation costs eight unnecessary calls. A tie favours recall. Test labels are reserved for reporting after selection.

## DEC-054: Tree Explanations and Pipeline Verification

**Date:** 2026-12-20

**Decision:** Use a depth-four tree for readable rules and compare it with an unrestricted tree. Explain the XGBoost raw margin with TreeExplainer. Save the selected classifier separately from its operating threshold and verify reloaded scores and flags.

**Rationale:** The rules describe the diagnostic tree. SHAP explains XGBoost on its additive log-odds scale. Keeping the threshold explicit lets the API reproduce the decision rule.

## DEC-055: Shared Cancellation Features

**Date:** 2026-12-20

**Decision:** Use the saved cancellation classifier's feature builder and fitted preprocessing to create dense neural inputs. Hold out a stratified 20 percent of the training orders with seed 42.

**Rationale:** Both models need the same feature definitions. The fitted transformations include unsupervised information from the validation rows. Network training excludes those rows, and the test partition remains separate.

## DEC-056: Neural Architecture and Loss

**Date:** 2026-12-20

**Decision:** Use hidden layers of 64 and 32 units with batch normalization before ReLU. Initialize linear weights with Kaiming normal initialization. Train a single output logit using weighted binary cross-entropy and Adam in shuffled batches of 256.

**Rationale:** The negative-to-positive ratio from the network fitting subset gives additional weight to missed positive examples. Combining sigmoid and cross-entropy in the loss avoids applying sigmoid twice.

## DEC-057: Learning Rate and Checkpoint Selection

**Date:** 2026-12-20

**Decision:** Reduce the learning rate on a validation average precision plateau. Save each strict improvement. Stop after eight consecutive epochs without improvement or at 60 epochs. Compare validation logits from the selected checkpoint and a freshly loaded network with an absolute tolerance of 1e-6.

**Rationale:** Average precision measures how well the model ranks rare cancellations. The reload check verifies that saved weights and batch normalization statistics reproduce the chosen network.

## DEC-058: Operating Cost Comparison

**Date:** 2026-12-20

**Decision:** Preserve the classifier's saved threshold. Apply the same cost sweep to the network's validation scores before opening the test set. Compare both policies on identical held-out orders and report ranking performance, recall, precision and cost per 1,000 orders.

**Rationale:** A common cost rule accommodates different score scales. Reusing the validation set for stopping and threshold selection can make validation cost optimistic. The final comparison informs the serving recommendation without changing the saved classifier.

## DEC-059: Behavioural Segmentation

**Date:** 2026-12-20

**Decision:** Standardize monthly orders, average order value, promotional share and late-night share. Compare K-Means for two through seven groups with ten initializations and seed 42. Identify the largest slowdown in WCSS reduction and check it against the highest point-based Dunn index.

**Rationale:** Standardization puts spending and proportions on comparable scales. WCSS measures compactness, while the Dunn index checks how closely separated points compare with the widest cluster. Profile names and actions use original units.

## DEC-060: Customer Profile Projection

**Date:** 2026-12-20

**Decision:** Fit PCA on the standardized customer features. Report the cumulative variance, the component count needed for 95 percent retention and the first two coordinates of each cluster center.

**Rationale:** The projection helps compare profiles. Clustering uses all four features so the two-dimensional summary cannot remove information from the fit.

## DEC-061: Retrospective Basket Review

**Date:** 2026-12-20

**Decision:** Combine the two cleaned order partitions for this retrospective audit only. Impute numeric inputs with pooled medians. Compare the absolute z-score, IQR fences and seeded Isolation Forest at three contamination levels. Match flags to injected order IDs after detection.

**Rationale:** The audit covers the whole cleaned population. Keeping it separate preserves the predictive evaluation split. Sensitivity results show the trade-off between review volume and missed anomalies.

## DEC-062: Restaurant Rating Evaluation

**Date:** 2026-12-20

**Decision:** Split the independent rating panel randomly with 20 percent held out and seed 42. Fit user means, the overall mean and item cosine similarities using training ratings. Use up to ten positive neighbours and break similarity ties by restaurant ID.

**Rationale:** The panel uses its own user identifiers. Separating known ratings from zero-centered values preserves ratings equal to the user's mean. The user mean and global mean provide fallbacks when neighbours or history are unavailable.

## DEC-063: Final Recommendation Lists

**Date:** 2026-12-20

**Decision:** Refit on all ratings after both RMSE calculations. Exclude all previously rated restaurants and rank by predicted rating rounded to six decimals, then by ascending restaurant ID.

**Rationale:** All observed feedback is available when generating the final lists. A deterministic tie rule is important for users with little history.

## DEC-064: Free Support Generation

**Date:** 2026-12-20

**Decision:** Use the deterministic prompt-compatible JSON triage, policy extraction, security classifier and overlap judge stubs. Select six examples from distinct texts absent from the 100-ticket evaluation sample. Validate the JSON category before scoring.

**Rationale:** The repeated generation workload would need a larger local language model and additional memory and execution time. The brief permits a stub; its scores describe the synthetic rules and overlap only. No model benchmark is claimed.

## DEC-065: Policy Index and Retrieval

**Date:** 2026-12-20

**Decision:** Index each policy identifier with its text. Persist a cosine Chroma collection with category metadata. Use the pinned MiniLM sentence encoder and cross-encoder on CPU when available, with separately recorded TF-IDF and hybrid fallbacks on load failure. Compare both dense and BM25 top-ten rankings and fuse them with k=60.

**Rationale:** The corpus is short and includes exact references. Lexical matching supports those references; embeddings support semantically related wording. The index metadata preserves the backend used so query vectors match the stored representation.

## DEC-066: Grounded Answers and Threshold

**Date:** 2026-12-20

**Decision:** Select the retriever by hit rate at three, then reciprocal rank, and choose the similarity threshold by the specified combined rate with the lower threshold on ties. Persist the selected model and threshold. Refuse low-similarity questions before answer construction.

**Rationale:** A threshold that is too strict can block supported questions, and a permissive threshold can admit unrelated ones. The small golden and out-of-scope sets tune this configuration; a separate evaluation is needed for production confidence.

## DEC-067: Safety and Privacy Controls

**Date:** 2026-12-20

**Decision:** Combine phrase and intent-pattern injection checks. Distinguish supportive responses for self-harm from blocks for abuse and violence. Mask common personal data and remove links outside an exact domain allow-list.

**Rationale:** The controls mitigate the tested patterns; both false alarms and unseen bypasses remain possible. Human review and continuously refreshed security evaluation are necessary.

## DEC-068: Answer Quality Evaluation

**Date:** 2026-12-20

**Decision:** Score all sixteen golden responses on the five dimensions, track retrieval and threshold outcomes, and compare the fixed first eight answers with human accuracy ratings reviewed with AI assistance before manual entry.

**Rationale:** Stage evidence helps trace errors. A deterministic overlap proxy cannot infer every factual or contextual error, and a small, AI-assisted human sample is not independent validation of the judge.

## DEC-069: Shared Inference Pipeline

**Date:** 2026-12-20

**Context:** An independently implemented API preprocessing path could produce predictions different from the trained models.

**Decision:** Load the trusted committed Lasso and XGBoost pipelines at startup, validate their feature-builder step and the threshold artifact hash, and use their fitted training frequencies. Validate public requests with Pydantic.

**Consequence:** Offline and API outputs can be compared on the same complete test rows. Missing support resources cause a refusal rather than prevent predictive service startup.

## DEC-070: Release Gates

**Date:** 2026-12-20

**Context:** A deployable artifact should satisfy explicit quality, performance and output constraints.

**Decision:** Gate on engineered feature count, finite imputed values, nonconstant inputs, binary target, configurable minority share, test performance thresholds and valid outputs. Verify a passing and an intentionally failing run.

**Consequence:** A named failed check blocks release. Naturally rare events may require a documented lower minority threshold instead of rejecting valid data.

## DEC-071: Privacy-Minimal Monitoring

**Date:** 2026-12-20

**Context:** Diagnosing model performance does not require the raw customer request.

**Decision:** Keep only prediction, artifact version, endpoint, UTC timestamp, confidence proxy, latency and error flag in runtime JSONL. Never log customer or order IDs, text, tokens or raw requests. Measure 200 simulated calls and record 20 actual sample lines.

**Consequence:** Logs support aggregate diagnostics without stable individual tracking. The ETA confidence value is a held-out quality proxy; the classification score is uncalibrated. Per-process latency and counters do not represent distributed production traffic.

## DEC-072: Drift and Human Review

**Date:** 2026-12-20

**Context:** Shifted inputs and different city-level flag rates can undermine model reliability.

**Decision:** Compare six numeric inputs and four weather categories to reference data via PSI and KS; test a reproducible simulated shift. Review city-specific fairness at the fixed threshold. Use 0.50 and 0.55 from the cost sweep for the three oversight bands.

**Consequence:** A significant shift triggers investigation, not automatic retraining. A case flagged high risk receives human review rather than automatic cancellation. The cost of a proactive message is not established by the synthetic data.

## DEC-073: Packaging and Reproducibility

**Date:** 2026-12-20

**Context:** The brief requires a slim container definition and allows Uvicorn evidence when Docker cannot run.

**Decision:** Pin the imported dependencies, use CPU PyTorch, exclude runtime stores and logs, and record only the actual executed container or local health check.

**Consequence:** Prediction models can be loaded without the retrieval cache. The container may refuse support queries until the index and weights are rebuilt. The repository history is not rewritten to manufacture activity dates.

## Risk Register

| Risk | Impact | Mitigation and remaining limitation |
|---|---|---|
| Synthetic-to-real distribution gap | Inaccurate ETA and cancellation scores | Monitor labelled outcomes and drift; require external validation before production. |
| Missing distance | High ETA error | Preserve missingness and monitor this segment separately; obtain reliable estimates when possible. |
| False cancellation alarms and city disparity | Unnecessary customer contact | Human override, cost-based threshold, review city rates and assess mitigation on new labelled data. |
| Unsupported policy answer or prompt manipulation | Incorrect support advice | Guardrails, source grounding and low-similarity refusal; the deterministic judge and small AI-assisted rating sample are not independent safety evidence. |
| Privacy leakage through runtime logs | Reidentification or unwanted profiling | Exclude personal inputs and tokens; limit access and retention even for diagnostic metadata. |
| Artifact or dependency mismatch | Failed or inconsistent inference | Verify model hashes, pinned features, environment and API parity; load only trusted serialized artifacts. |
| Multi-worker metrics or unavailable dependencies | Incomplete monitoring or support | Current metrics are per process; add centralized collection and operational health checks before production. |
| Version-control timing requirement | Potential lost rubric marks | Preserve the actual dates; the eight-day requirement was not achieved. |
