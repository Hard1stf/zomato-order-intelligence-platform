
"""Run data cleaning, splitting, and preprocessing for Part A."""

import pandas as pd

from sklearn.model_selection import train_test_split

from src.analysis import (run_merge_numpy_audit, run_statistical_audit)

from src.cleaning import (
    MISSING_COLUMNS,
    REPORT_PATH,
    clean_orders,
    validate_cleaned_orders,
    flag_outliers,
    impute_train_test,
)


def write_preprocessing_audit(
    train,
    test,
    train_imputed,
    test_imputed,
    outlier_stats,
    medians,
    weather_mode,
):
    """Append split, outlier, and imputation results to the audit report."""

    audit_rows = []

    stages = [
        ("Training set after split", train),
        ("Test set after split", test),
        ("Training set after outlier flagging", train),
        ("Test set after outlier flagging", test),
        ("Training set after imputation", train_imputed),
        ("Test set after imputation", test_imputed),
    ]

    for stage_name, df in stages:
        missing_count = int(df[MISSING_COLUMNS].isna().sum().sum())

        audit_rows.append(
            f"| {stage_name} | {len(df):,} | {missing_count:,} |"
        )

    lines = [
        *audit_rows,
        "",
        "## Stratified Train/Test Split",
        "",
        "The split uses an 80/20 ratio, random seed 42, "
        "and stratification based on the cancelled column.",
        "",
        "| Dataset | Rows | Cancellation Rate |",
        "|---|---:|---:|",
        f"| Training | {len(train):,} | "
        f"{train['cancelled'].mean():.2%} |",
        f"| Testing | {len(test):,} | "
        f"{test['cancelled'].mean():.2%} |",
        "",
        "## Outlier Detection",
        "",
        "IQR fences are calculated on training data only "
        "and applied to both datasets.",
        "",
        "| Statistic | Value |",
        "|---|---:|",
    ]

    for name, value in outlier_stats.items():
        lines.append(f"| {name} | {value:,.2f} |")

    lines.extend([
        "",
        "| Dataset | Flagged Outliers |",
        "|---|---:|",
        f"| Training | {train['is_value_outlier'].sum():,} |",
        f"| Testing | {test['is_value_outlier'].sum():,} |",
        "",
        "Flagged orders are retained for downstream analysis.",
        "",
        "## Missing Value Imputation",
        "",
        "All imputation values are calculated exclusively "
        "from the training set.",
        "",
        "| Column | Method | Training Value |",
        "|---|---|---:|",
    ])

    for column, median in medians.items():
        lines.append(
            f"| {column} | Median | {median:,.2f} |"
        )

    lines.extend([
        f"| weather | Mode | {weather_mode} |",
        "",
        "| Dataset | Missing Values After Imputation |",
        "|---|---:|",
        f"| Training | {train_imputed.isna().sum().sum():,} |",
        f"| Testing | {test_imputed.isna().sum().sum():,} |",
        "",
    ])

    # Extend the existing cleaning table before adding new report sections.
    with REPORT_PATH.open("a", encoding="utf-8") as report:
        report.write("\n".join(lines) + "\n")


def main():
    """Execute the Part A cleaning and preprocessing pipeline."""

    print("Part A: Data Foundation and Statistical Audit")

    # Preserve literal "NA" values until string standardization.
    raw_orders = pd.read_csv(
        "data/orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    print(
        f"\nRaw orders shape: "
        f"({raw_orders.shape[0]:,}, {raw_orders.shape[1]:,})"
    )

    cleaned_orders = clean_orders(raw_orders)

    print(
        f"Cleaned orders shape: "
        f"({cleaned_orders.shape[0]:,}, "
        f"{cleaned_orders.shape[1]:,})"
    )

    print(f"Rows removed: {len(raw_orders) - len(cleaned_orders):,}")

    validate_cleaned_orders(cleaned_orders)

    # Split before learning any preprocessing statistics.
    train, test = train_test_split(
        cleaned_orders,
        test_size=0.20,
        random_state=42,
        stratify=cleaned_orders["cancelled"],
    )

    assert len(train) + len(test) == len(cleaned_orders)

    assert set(train["order_id"]).isdisjoint(test["order_id"]), (
        "Training and testing datasets contain overlapping orders."
    )

    train, test, outlier_stats = flag_outliers(train, test)

    # Retain missing values for fold-level preprocessing in Part B.
    train.to_csv(
        "data/train.csv",
        index=False,
        lineterminator="\n",
    )

    test.to_csv(
        "data/test.csv",
        index=False,
        lineterminator="\n",
    )

    train_imputed, test_imputed, medians, weather_mode = (
        impute_train_test(train, test)
    )

    train_imputed.to_csv(
        "data/train_imputed.csv",
        index=False,
        lineterminator="\n",
    )

    test_imputed.to_csv(
        "data/test_imputed.csv",
        index=False,
        lineterminator="\n",
    )

    write_preprocessing_audit(
        train,
        test,
        train_imputed,
        test_imputed,
        outlier_stats,
        medians,
        weather_mode,
    )

    print("\nData splitting and preprocessing completed.")

    print("\nRunning dataset merging and NumPy analysis...")

    imputed_tranning_data = pd.read_csv('data/train_imputed.csv')

    run_merge_numpy_audit(imputed_tranning_data, REPORT_PATH)

    print("\nRunning exploratory and statistical analysis...")

    run_statistical_audit(
        raw_orders,
        imputed_tranning_data,
        REPORT_PATH,
    )

    print("\nPart A audit:")
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
