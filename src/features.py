"""Shared feature engineering and preprocessing for predictive models."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)


RANDOM_STATE = 42

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(df, freq_counts):
    """Construct features available at prediction time."""

    df = df.copy()

    # Join the static restaurant attributes.
    restaurants = pd.read_csv(
        DATA_DIR / "restaurants.csv"
    )

    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )

    # Extract time-related features from the order timestamp.
    timestamps = pd.to_datetime(
        df["order_ts"],
        errors="raise",
    )

    df["hour"] = timestamps.dt.hour

    df["peak_hour"] = (
        df["hour"].between(19, 21)
    ).astype(int)

    # Cyclical encoding preserves the relationship between midnight hours.
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Use training-set frequencies rather than recalculating them at inference.
    df["restaurant_frequency"] = (
        df["restaurant_id"]
        .map(freq_counts)
        .fillna(0)
    )

    df["weather"] = df["weather"].replace(
        "NA",
        np.nan,
    )

    # Interaction feature representing the effect of rainy journeys.
    rain_indicator = (
        df["weather"]
        .isin(["rain", "heavy_rain"])
        .astype(float)
    )

    rain_indicator = rain_indicator.where(
        df["weather"].notna()
    )

    df["distance_rain"] = (
        df["distance_km"] * rain_indicator
    )

    # Convert continuous distance into operational distance bands.
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[0, 3, 6, np.inf],
        labels=["short", "medium", "long"],
        include_lowest=True,
    )

    # Convert missing categorical entries to a consistent representation.
    for column in CATEGORICAL_FEATURES:

        df[column] = df[column].astype(object)

        df[column] = df[column].where(
            df[column].notna(),
            np.nan,
        )

    # Explicit feature selection prevents outcomes and identifiers
    # from accidentally entering the predictive model.
    return df[FEATURE_COLUMNS].copy()


def make_preprocessor(linear_family=False):
    """Create preprocessing fitted only on supplied training data."""

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "scaler",
            StandardScaler(),
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "encoder",
            OneHotEncoder(
                drop="first" if linear_family else None,
                handle_unknown="ignore",
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES,
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES,
        ),
    ])


def make_model_pipeline(
    estimator,
    freq_counts,
    linear_family=False,
):
    """Combine feature engineering, preprocessing and prediction."""

    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={
                    "freq_counts": freq_counts,
                },
                validate=False,
            ),
        ),
        (
            "preprocessor",
            make_preprocessor(
                linear_family=linear_family,
            ),
        ),
        (
            "model",
            estimator,
        ),
    ])