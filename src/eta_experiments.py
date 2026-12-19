"""Classical ETA regression experiments and model evaluation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    cross_val_score,
)

from src.features import (
    RANDOM_STATE,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    make_model_pipeline,
)


TARGET = "delivery_time_min"

TRAIN_PATH = Path("data/train.csv")

EXPERIMENT_LOG_PATH = Path(
    "experiments/experiment_log.csv"
)

REPORT_PATH = Path(
    "reports/partB_eta_model.md"
)

SCORING = "neg_root_mean_squared_error"

ALPHAS = [
    float(value)
    for value in np.logspace(-4, 3, 8)
]

LOG_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]


def get_data_version():
    """Calculate the SHA-256 hash of the training dataset."""

    return hashlib.sha256(
        TRAIN_PATH.read_bytes()
    ).hexdigest()


def create_cv():
    """Create reproducible regression cross-validation folds."""

    return KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def record_experiment(
    rows,
    model_name,
    params,
    cv_mean,
    cv_std,
    val_rmse,
    data_version,
    notes,
):
    """Record one evaluated model configuration."""

    rows.append({
        "run_id": f"ETA-{len(rows) + 1:03d}",
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(
            params,
            sort_keys=True,
        ),
        "cv_rmse_mean": float(cv_mean),
        "cv_rmse_std": float(cv_std),
        "val_rmse": float(val_rmse),
        "test_rmse": None,
        "test_mae": None,
        "test_r2": None,
        "notes": notes,
    })


def evaluate_validation(
    pipeline,
    fit_train,
    validation,
):
    """Fit a configuration and measure holdout validation RMSE."""

    fitted_pipeline = clone(pipeline)

    fitted_pipeline.fit(
        fit_train,
        fit_train[TARGET],
    )

    predictions = fitted_pipeline.predict(
        validation
    )

    return root_mean_squared_error(
        validation[TARGET],
        predictions,
    )


def evaluate_linear_regression(
    train,
    fit_train,
    validation,
    freq_counts,
    cv,
    rows,
    data_version,
):
    """Evaluate ordinary least-squares linear regression."""

    pipeline = make_model_pipeline(
        LinearRegression(),
        freq_counts,
        linear_family=True,
    )

    scores = -cross_val_score(
        pipeline,
        train,
        train[TARGET],
        scoring=SCORING,
        cv=cv,
        n_jobs=1,
        error_score="raise",
    )

    val_rmse = evaluate_validation(
        pipeline,
        fit_train,
        validation,
    )

    record_experiment(
        rows,
        "Linear Regression",
        {},
        scores.mean(),
        scores.std(),
        val_rmse,
        data_version,
        "Five-fold cross-validation",
    )

    pipeline.fit(
        train,
        train[TARGET],
    )

    return pipeline


def evaluate_grid(
    model_name,
    estimator,
    param_grid,
    train,
    fit_train,
    validation,
    freq_counts,
    cv,
    rows,
    data_version,
    linear_family=False,
):
    """Search and record every hyperparameter configuration."""

    pipeline = make_model_pipeline(
        estimator,
        freq_counts,
        linear_family=linear_family,
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=SCORING,
        cv=cv,
        refit=False,
        n_jobs=1,
        error_score="raise",
    )

    print(
        f"\nRunning grid search: {model_name}",
        flush=True,
    )

    search.fit(
        train,
        train[TARGET],
    )

    results = search.cv_results_

    for index, params in enumerate(
        results["params"]
    ):

        candidate = clone(
            pipeline
        ).set_params(**params)

        val_rmse = evaluate_validation(
            candidate,
            fit_train,
            validation,
        )

        record_experiment(
            rows,
            model_name,
            params,
            -results["mean_test_score"][index],
            results["std_test_score"][index],
            val_rmse,
            data_version,
            "Exhaustive grid search",
        )

    best_pipeline = clone(
        pipeline
    ).set_params(
        **search.best_params_
    )

    best_pipeline.fit(
        train,
        train[TARGET],
    )

    print(f"Best parameters: {search.best_params_}")

    print(
        f"Best CV RMSE: "
        f"{-search.best_score_:.6f}"
    )

    return best_pipeline


def coefficient_details(pipeline):
    """Associate fitted coefficients with transformed features."""

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    estimator = pipeline.named_steps["model"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    encoder = preprocessor.named_transformers_[
        "categorical"
    ].named_steps["encoder"]

    interpretations = [
        "Minutes per one training standard deviation increase"
        for _ in NUMERIC_FEATURES
    ]

    # Identify the omitted reference category for each dummy.
    for column, categories, drop_index in zip(
        CATEGORICAL_FEATURES,
        encoder.categories_,
        encoder.drop_idx_,
    ):

        baseline = categories[drop_index]

        for index, category in enumerate(categories):

            if index != drop_index:

                interpretations.append(
                    f"{column} = {category}, "
                    f"relative to {baseline}"
                )

    coefficients = np.asarray(
        estimator.coef_
    ).reshape(-1)

    assert (
        len(feature_names)
        == len(coefficients)
        == len(interpretations)
    ), "Coefficient metadata mismatch."

    return pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "interpretation": interpretations,
    })


def markdown_table(frame):
    """Create a Markdown table without additional dependencies."""

    columns = frame.columns.tolist()

    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(
            ["---"] * len(columns)
        ) + "|",
    ]

    for values in frame.itertuples(
        index=False,
        name=None,
    ):

        formatted = []

        for value in values:

            if isinstance(value, (float, np.floating)):
                formatted.append(f"{value:.6f}")
            else:
                formatted.append(str(value))

        lines.append(
            "| " + " | ".join(formatted) + " |"
        )

    return "\n".join(lines)


def write_classical_report(
    experiments,
    pipelines,
):
    """Write reproducible model tables to the ETA report."""

    marker = "## 9. Linear and Distance-Based Regression"

    previous_content = REPORT_PATH.read_text(
        encoding="utf-8"
    )

    # Prevent duplicate generated sections on repeated execution.
    previous_content = previous_content.split(
        marker,
        1,
    )[0].rstrip()

    # Select the best configuration within each model family by CV.
    best_indices = experiments.groupby(
        "model",
        sort=False,
    )["cv_rmse_mean"].idxmin()

    summary = experiments.loc[
        best_indices,
        [
            "model",
            "params_json",
            "cv_rmse_mean",
            "cv_rmse_std",
            "val_rmse",
        ],
    ].copy()

    linear_coefficients = coefficient_details(
        pipelines["Linear Regression"]
    )

    top_coefficients = linear_coefficients.loc[
        linear_coefficients[
            "coefficient"
        ].abs().nlargest(3).index
    ]

    lasso_coefficients = coefficient_details(
        pipelines["Lasso"]
    )

    zero_coefficients = lasso_coefficients[
        lasso_coefficients["coefficient"] == 0
    ]

    knn_results = experiments[
        experiments["model"] == "KNN"
    ][[
        "params_json",
        "cv_rmse_mean",
        "cv_rmse_std",
        "val_rmse",
    ]]

    regularization_results = experiments[
        experiments["model"].isin([
            "Ridge",
            "Lasso",
            "ElasticNet",
        ])
    ][[
        "model",
        "params_json",
        "cv_rmse_mean",
        "cv_rmse_std",
        "val_rmse",
    ]]

    sections = [
        marker,
        "",
        "All configurations use the same shuffled five-fold "
        "cross-validation protocol with random seed 42.",
        "",
        "The held-out test set is not used.",
        "",
        "### KNN Hyperparameter Search",
        "",
        markdown_table(knn_results),
        "",
        "### Three Largest Linear Regression Coefficients",
        "",
        markdown_table(top_coefficients),
        "",
        "Numerical coefficients represent the estimated change "
        "in delivery time in minutes for a one-standard-deviation "
        "increase in the corresponding engineered feature, "
        "holding other model features constant.",
        "",
        "One-hot coefficients represent differences from "
        "the omitted reference category.",
        "",
        "## 10. Regularized Regression",
        "",
        "Eight logarithmically spaced alpha values from "
        "0.0001 to 1000 were evaluated for each model.",
        "",
        "ElasticNet uses a fixed l1_ratio of 0.5.",
        "",
        markdown_table(regularization_results),
        "",
        "### Lasso Coefficient Sparsity",
        "",
        f"Total coefficients: {len(lasso_coefficients)}",
        "",
        f"Exactly zero coefficients: {len(zero_coefficients)}",
        "",
    ]

    if len(zero_coefficients) == 0:

        sections.append(
            "No coefficients were set exactly to zero "
            "at the selected regularization strength."
        )

    else:

        sections.extend([
            markdown_table(zero_coefficients),
            "",
        ])

    sections.extend([
        "",
        "Lasso applies an L1 penalty that can shrink fitted "
        "coefficients exactly to zero. Ridge applies an L2 "
        "penalty that generally shrinks coefficients toward "
        "zero without performing exact feature elimination.",
        "",
        "## 11. Classical Regression Model Comparison",
        "",
        markdown_table(summary),
        "",
        f"Total logged configurations: {len(experiments)}",
        "",
        "Tree-based models, randomized tuning and final "
        "test evaluation remain pending.",
    ])

    REPORT_PATH.write_text(
        previous_content
        + "\n\n"
        + "\n".join(sections)
        + "\n",
        encoding="utf-8",
    )

    print("\nClassical Model Comparison")
    print(summary.to_string(index=False))

    print("\nTop Three Linear Regression Coefficients")
    print(top_coefficients.to_string(index=False))

    print(
        f"\nLasso coefficients set exactly to zero: "
        f"{len(zero_coefficients)}"
    )

    if not zero_coefficients.empty:
        print(zero_coefficients.to_string(index=False))


def run_classical_models(
    train,
    fit_train,
    validation,
    freq_counts,
):
    """Compare classical ETA regressors and record measured results."""

    print("\nRunning classical ETA regression experiments...")

    data_version = get_data_version()

    cv = create_cv()

    rows = []
    pipelines = {}

    pipelines["Linear Regression"] = (
        evaluate_linear_regression(
            train,
            fit_train,
            validation,
            freq_counts,
            cv,
            rows,
            data_version,
        )
    )

    model_configurations = [
        (
            "KNN",
            KNeighborsRegressor(n_jobs=1),
            {
                "model__n_neighbors": list(
                    range(3, 32, 2)
                ),
            },
            False,
        ),
        (
            "Ridge",
            Ridge(),
            {
                "model__alpha": ALPHAS,
            },
            True,
        ),
        (
            "Lasso",
            Lasso(max_iter=20000),
            {
                "model__alpha": ALPHAS,
            },
            True,
        ),
        (
            "ElasticNet",
            ElasticNet(max_iter=20000),
            {
                "model__alpha": ALPHAS,
                "model__l1_ratio": [0.5],
            },
            True,
        ),
    ]

    for (
        model_name,
        estimator,
        param_grid,
        linear_family,
    ) in model_configurations:

        pipelines[model_name] = evaluate_grid(
            model_name,
            estimator,
            param_grid,
            train,
            fit_train,
            validation,
            freq_counts,
            cv,
            rows,
            data_version,
            linear_family,
        )

    experiments = pd.DataFrame(
        rows,
        columns=LOG_COLUMNS,
    )

    assert len(experiments) == 40, (
        "Unexpected number of experiment configurations."
    )

    assert experiments["run_id"].is_unique

    assert experiments["data_version"].nunique() == 1

    assert len(data_version) == 64

    assert experiments[[
        "test_rmse",
        "test_mae",
        "test_r2",
    ]].isna().all().all()

    assert np.isfinite(
        experiments[[
            "cv_rmse_mean",
            "cv_rmse_std",
            "val_rmse",
        ]].to_numpy()
    ).all()

    EXPERIMENT_LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    experiments.to_csv(
        EXPERIMENT_LOG_PATH,
        index=False,
        lineterminator="\n",
    )

    write_classical_report(
        experiments,
        pipelines,
    )

    print(f"\nTraining dataset SHA-256: {data_version}")

    print(
        f"Total logged experiments: "
        f"{len(experiments)}"
    )

    print("All experiment-log assertions passed.")
    print("Test metrics remain empty.")

    return experiments, pipelines