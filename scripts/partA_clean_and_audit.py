
"""Run the raw-order cleaning audit for Part A."""

import pandas as pd

from src.cleaning import (
    REPORT_PATH,
    clean_orders,
    validate_cleaned_orders,
)


def main():
    """Clean raw orders, validate the result, and report the audit."""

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
        f"({cleaned_orders.shape[0]:,}, {cleaned_orders.shape[1]:,})"
    )

    print(f"Rows removed: {len(raw_orders) - len(cleaned_orders):,}")

    validate_cleaned_orders(cleaned_orders)

    print("\nCleaning audit:")
    print(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()