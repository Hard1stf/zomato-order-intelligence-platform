
from pathlib import Path

import pandas as pd


MISSING_COLUMNS = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
]

EXPECTED_CITIES = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
}

REPORT_PATH = Path("reports/partA_data_audit.md")


def record_step(audit_log, step_name, df):
    """Record row and missing-cell counts for audit comparisons."""

    missing_count = int(df[MISSING_COLUMNS].isna().sum().sum())

    audit_log.append({
        "step": step_name,
        "rows": len(df),
        "missing_cells": missing_count,
    })


def write_cleaning_audit(audit_log):
    """Write the cleaning audit as a reproducible Markdown table."""

    lines = [
        "# Part A: Data Foundation and Statistical Audit",
        "",
        "## Data Cleaning",
        "",
        "| Cleaning Step | Row Count | Missing Cells |",
        "|---|---:|---:|",
    ]

    for entry in audit_log:
        lines.append(
            f"| {entry['step']} | "
            f"{entry['rows']:,} | "
            f"{entry['missing_cells']:,} |"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def clean_orders(df):
    """Clean orders through the prescribed four-step pipeline and write the audit."""

    df = df.copy()
    audit_log = []

    record_step(audit_log, "Raw data", df)

    # Step 1: Remove exact duplicate orders to avoid double-counting.
    df = df.drop_duplicates(
        keep="first"
    ).reset_index(drop=True)

    record_step(audit_log, "Remove duplicates", df)

    # Step 2: Standardize text values and normalize city names.
    text_columns = [
        "city",
        "weather",
        "payment_mode",
        "order_ts",
        "order_value_inr",
    ]

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    df["city"] = (
        df["city"]
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    # Convert literal "NA" weather values into actual missing values.
    df["weather"] = df["weather"].replace("NA", pd.NA)

    record_step(audit_log, "Standardize strings", df)

    # Step 3: Convert order values to floats and parse timestamps.
    df["order_value_inr"] = pd.to_numeric(
        df["order_value_inr"]
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="raise",
    ).astype(float)

    # Parse each timestamp format separately to avoid ambiguous dates.
    day_first = df["order_ts"].str.contains(
        "/",
        regex=False,
    )

    year_first_dates = pd.to_datetime(
        df.loc[~day_first, "order_ts"],
        format="%Y-%m-%d %H:%M",
        errors="raise",
    )

    day_first_dates = pd.to_datetime(
        df.loc[day_first, "order_ts"],
        format="%d/%m/%Y %H:%M",
        errors="raise",
    )

    df["order_ts"] = pd.concat([
        year_first_dates,
        day_first_dates,
    ]).reindex(df.index)

    record_step(audit_log, "Correct data types", df)

    # Step 4: Remove impossible item counts and negative distances.
    valid_items = df["items"] > 0

    # Preserve missing distances for imputation after the train/test split.
    valid_distance = (
        df["distance_km"].isna()
        | df["distance_km"].ge(0)
    )

    df = df.loc[
        valid_items & valid_distance
    ].reset_index(drop=True)

    record_step(audit_log, "Remove impossible values", df)

    write_cleaning_audit(audit_log)

    return df


def validate_cleaned_orders(df):
    """Validate cleaned orders against the required data quality checks."""

    assert not df.duplicated().any(), (
        "Duplicate rows remain."
    )

    # Verify that all five expected cities are present.
    assert set(df["city"]) == EXPECTED_CITIES, (
        "Unexpected city values found."
    )

    assert df["items"].ge(1).all(), (
        "Invalid item counts found."
    )

    # Validate known distances without rejecting missing values.
    assert df["distance_km"].dropna().gt(0).all(), (
        "Non-positive distance values found."
    )

    assert df["order_ts"].notna().all(), (
        "Missing or invalid timestamps found."
    )

    assert df["order_ts"].between(
        "2026-01-01 00:00",
        "2026-04-30 23:59",
    ).all(), (
        "Timestamps outside the expected date range."
    )

    assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
    ), (
        "Order value is not numeric."
    )

    print("All data cleaning assertions passed.")


def flag_outliers(train, test):
    """Flag unusual order values using IQR fences learned from training data."""

    train = train.copy()
    test = test.copy()

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    # Apply the training-derived fences to both datasets.
    for df in (train, test):
        df["is_value_outlier"] = (
            (df["order_value_inr"] < lower_fence)
            | (df["order_value_inr"] > upper_fence)
        ).astype(int)

    outlier_stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
    }

    return train, test, outlier_stats


def impute_train_test(train, test):
    """Impute missing values using statistics learned from training data."""

    train = train.copy()
    test = test.copy()

    numeric_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]

    # Calculate imputation values using the training set only.
    medians = train[numeric_columns].median()
    weather_mode = train["weather"].mode().iloc[0]

    for df in (train, test):
        df[numeric_columns] = df[numeric_columns].fillna(medians)

        df["weather"] = df["weather"].fillna(weather_mode)

    assert not train.isna().any().any(), (
        "Missing values remain in the imputed training set."
    )

    assert not test.isna().any().any(), (
        "Missing values remain in the imputed test set."
    )

    return train, test, medians, weather_mode
