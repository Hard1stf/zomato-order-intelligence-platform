"""Part B1: Delivery-time regression."""

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from src.features import (
    RANDOM_STATE,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_features,
    make_model_pipeline,
)

from src.eta_experiments import run_classical_models
from src.eta_final import complete_eta_stage


TARGET = "delivery_time_min"


def main():
    """Initialize and verify the ETA modelling pipeline."""

    print("Part B1: Delivery-Time Regression")

    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    print(f"\nTraining orders: {len(train):,}")
    print(f"Testing orders: {len(test):,}")

    assert not set(train["order_id"]).intersection(
        test["order_id"]
    ), "Overlapping train and test orders."

    # Establish the validation split required by the capstone.
    fit_train, validation = train_test_split(
        train,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    print(f"Development training orders: {len(fit_train):,}")
    print(f"Validation orders: {len(validation):,}")

    # The brief permits training-only frequency counts because
    # this feature does not depend on the target variable.
    freq_counts = (
        train["restaurant_id"]
        .value_counts()
        .to_dict()
    )

    features = build_features(
        train,
        freq_counts,
    )

    print("\nFeature Engineering")
    print(f"Total features: {features.shape[1]}")
    print(f"Numerical features: {len(NUMERIC_FEATURES)}")
    print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")

    assert len(features) == len(train)

    excluded_columns = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "cancelled",
        "refund_issued",
        TARGET,
    }

    assert not excluded_columns.intersection(
        features.columns
    ), "Unapproved columns found in feature data."

    # Baseline evaluation uses the development validation set.
    # Final test metrics will be reported after model selection.
    baseline = DummyRegressor(strategy="mean")

    baseline.fit(
        np.zeros((len(fit_train), 1)),
        fit_train[TARGET],
    )

    baseline_predictions = baseline.predict(
        np.zeros((len(validation), 1))
    )

    baseline_rmse = root_mean_squared_error(
        validation[TARGET],
        baseline_predictions,
    )

    print("\nMean Baseline")
    print(f"Training target mean: {train[TARGET].mean():.6f}")
    print(f"Validation baseline RMSE: {baseline_rmse:.6f}")

    print(
        f"Validation improvement reference: "
        f"{baseline_rmse * 0.70:.6f}"
    )

    # Verify that the linear-family design matrix has full rank.
    linear_pipeline = make_model_pipeline(
        LinearRegression(),
        freq_counts,
        linear_family=True,
    )

    linear_pipeline.fit(
        train,
        train[TARGET],
    )

    engineered = linear_pipeline.named_steps[
        "features"
    ].transform(train)

    transformed = linear_pipeline.named_steps[
        "preprocessor"
    ].transform(engineered)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    design_matrix = np.column_stack([
        np.ones(len(transformed)),
        transformed,
    ])

    rank = np.linalg.matrix_rank(
        design_matrix
    )

    expected_rank = design_matrix.shape[1]

    print("\nLinear Design Matrix Verification")
    print(
        f"Transformed shape: "
        f"({transformed.shape[0]:,}, "
        f"{transformed.shape[1]:,})"
    )
    print(f"Matrix rank: {rank}")
    print(f"Expected full rank: {expected_rank}")

    assert np.isfinite(transformed).all(), (
        "Invalid values remain after preprocessing."
    )

    assert rank == expected_rank, (
        "Linear design matrix is rank-deficient."
    )

    print("\nAll feature pipeline assertions passed.")
    print("Test-set prediction has not been performed.")

    classical_experiments, classical_pipelines = (
        run_classical_models(
            train,
            fit_train,
            validation,
            freq_counts,
        )
    )

    complete_eta_stage(
        train,
        test,
        fit_train,
        validation,
        freq_counts,
        classical_experiments,
        classical_pipelines,
    )

if __name__ == "__main__":
    main()