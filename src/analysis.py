
"""Analytical functions for the Part A data audit."""

import numpy as np
import pandas as pd


WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain"]
TOLERANCE = 1e-6


def merge_training_data(train_imputed):
    """Enrich training orders with restaurant and customer information."""

    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    # Preserve every training order while adding restaurant attributes.
    merged = train_imputed.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )

    # Keep the existing order city to avoid duplicate city columns.
    customers = customers.drop(columns="city")

    merged = merged.merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )

    restaurant_unmatched = int(
        merged["_merge_restaurant"].eq("left_only").sum()
    )

    customer_unmatched = int(
        merged["_merge_customer"].eq("left_only").sum()
    )

    assert restaurant_unmatched == 0, (
        "Unmatched restaurant records found."
    )

    assert customer_unmatched == 0, (
        "Unmatched customer records found."
    )

    assert len(merged) == len(train_imputed), (
        "Row count changed after merging."
    )

    print(f"Merged training rows: {len(merged):,}")
    print(f"Unmatched restaurant records: {restaurant_unmatched:,}")
    print(f"Unmatched customer records: {customer_unmatched:,}")
    print("All merge assertions passed.")

    return merged


def pandas_analysis(merged):
    """Calculate delivery and cancellation statistics using Pandas."""

    city_weather_summary = (
        merged.groupby(["city", "weather"])
        .agg(
            mean_delivery_time=("delivery_time_min", "mean"),
            order_count=("order_id", "size"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )

    # The mean of a Boolean indicator represents its proportion.
    city_late_percentage = (
        merged.assign(
            above_60=merged["delivery_time_min"] > 60
        )
        .groupby("city")["above_60"]
        .mean()
        * 100
    )

    return city_weather_summary, city_late_percentage


def numpy_analysis(merged, cities):
    """Recalculate delivery statistics with vectorized NumPy operations."""

    delivery_times = merged["delivery_time_min"].to_numpy(
        dtype=float
    )

    city_values = merged["city"].to_numpy()
    weather_values = merged["weather"].to_numpy()

    # Create one Boolean mask for each city and weather category.
    city_masks = (
        city_values[:, None] == np.array(cities)
    )

    weather_masks = (
        weather_values[:, None] == np.array(WEATHER_CATEGORIES)
    )

    city_counts = city_masks.sum(axis=0)

    assert (city_counts > 0).all(), (
        "A city has no training orders."
    )

    # Calculate the percentage of deliveries exceeding 60 minutes.
    late_mask = delivery_times > 60

    late_counts = (
        city_masks & late_mask[:, None]
    ).sum(axis=0)

    city_late_percentage = (
        late_counts / city_counts
    ) * 100

    # Combine city and weather masks into a three-dimensional array.
    combined_masks = (
        city_masks[:, :, None]
        & weather_masks[:, None, :]
    )

    group_counts = combined_masks.sum(axis=0)

    assert (group_counts > 0).all(), (
        "A city-weather group contains no orders."
    )

    group_delivery_totals = (
        combined_masks * delivery_times[:, None, None]
    ).sum(axis=0)

    mean_delivery_matrix = (
        group_delivery_totals / group_counts
    )

    return city_late_percentage, mean_delivery_matrix


def compare_analysis_results(
    city_weather_summary,
    pandas_late_percentage,
    numpy_late_percentage,
    numpy_delivery_matrix,
    cities,
):
    """Check numerical agreement between Pandas and NumPy."""

    pandas_delivery_matrix = (
        city_weather_summary.pivot(
            index="city",
            columns="weather",
            values="mean_delivery_time",
        )
        .reindex(
            index=cities,
            columns=WEATHER_CATEGORIES,
        )
        .to_numpy()
    )

    pandas_late_values = (
        pandas_late_percentage.reindex(cities).to_numpy()
    )

    percentage_difference = float(
        np.max(
            np.abs(
                pandas_late_values - numpy_late_percentage
            )
        )
    )

    delivery_difference = float(
        np.max(
            np.abs(
                pandas_delivery_matrix - numpy_delivery_matrix
            )
        )
    )

    assert percentage_difference <= TOLERANCE, (
        "City-wise late delivery percentages do not agree."
    )

    assert delivery_difference <= TOLERANCE, (
        "City-weather delivery means do not agree."
    )

    print(
        "Maximum late-delivery percentage difference: "
        f"{percentage_difference:.12e}"
    )

    print(
        "Maximum mean delivery time difference: "
        f"{delivery_difference:.12e}"
    )

    print("All Pandas and NumPy comparison assertions passed.")

    return percentage_difference, delivery_difference


def write_analysis_audit(
    report_path,
    merged,
    city_weather_summary,
    pandas_late_percentage,
    numpy_late_percentage,
    numpy_delivery_matrix,
    cities,
    percentage_difference,
    delivery_difference,
):
    """Append measured merge and numerical analysis results."""

    lines = [
        "",
        "## Dataset Merging (Task 5)",
        "",
        "Only the imputed training dataset is used.",
        "",
        "| Verification | Result |",
        "|---|---:|",
        f"| Merged training rows | {len(merged):,} |",
        f"| Unmatched restaurants | "
        f"{merged['_merge_restaurant'].eq('left_only').sum():,} |",
        f"| Unmatched customers | "
        f"{merged['_merge_customer'].eq('left_only').sum():,} |",
        "",
        "All merge assertions passed.",
        "",
        "### Delivery Statistics by City and Weather",
        "",
        "| City | Weather | Mean Delivery Time (min) | "
        "Order Count | Cancellation Rate |",
        "|---|---|---:|---:|---:|",
    ]

    for row in city_weather_summary.itertuples(index=False):
        lines.append(
            f"| {row.city} | {row.weather} | "
            f"{row.mean_delivery_time:.4f} | "
            f"{row.order_count:,} | "
            f"{row.cancellation_rate:.2%} |"
        )

    lines.extend([
        "",
        "### Deliveries Exceeding 60 Minutes",
        "",
        "| City | Pandas Percentage | NumPy Percentage |",
        "|---|---:|---:|",
    ])

    for index, city in enumerate(cities):
        lines.append(
            f"| {city} | "
            f"{pandas_late_percentage.loc[city]:.4f}% | "
            f"{numpy_late_percentage[index]:.4f}% |"
        )

    lines.extend([
        "",
        "## NumPy Analysis (Task 6)",
        "",
        "### Mean Delivery Time Matrix (minutes)",
        "",
        "| City | Clear | Rain | Heavy Rain |",
        "|---|---:|---:|---:|",
    ])

    for index, city in enumerate(cities):
        clear, rain, heavy_rain = numpy_delivery_matrix[index]

        lines.append(
            f"| {city} | "
            f"{clear:.4f} | {rain:.4f} | {heavy_rain:.4f} |"
        )

    lines.extend([
        "",
        "### Pandas and NumPy Agreement",
        "",
        "| Verification | Maximum Absolute Difference | Status |",
        "|---|---:|---|",
        f"| Late delivery percentages | "
        f"{percentage_difference:.12e} | PASSED |",
        f"| City-weather delivery times | "
        f"{delivery_difference:.12e} | PASSED |",
        "",
        "Both calculations agree within the required tolerance of 1e-6.",
        "",
    ])

    with report_path.open("a", encoding="utf-8") as report:
        report.write("\n".join(lines) + "\n")


def run_merge_numpy_audit(train_imputed, report_path):
    """Execute dataset merging and verify Pandas/NumPy agreement."""

    merged = merge_training_data(train_imputed)

    cities = sorted(merged["city"].unique())

    city_weather_summary, pandas_late_percentage = (
        pandas_analysis(merged)
    )

    numpy_late_percentage, numpy_delivery_matrix = (
        numpy_analysis(merged, cities)
    )

    percentage_difference, delivery_difference = (
        compare_analysis_results(
            city_weather_summary,
            pandas_late_percentage,
            numpy_late_percentage,
            numpy_delivery_matrix,
            cities,
        )
    )

    write_analysis_audit(
        report_path,
        merged,
        city_weather_summary,
        pandas_late_percentage,
        numpy_late_percentage,
        numpy_delivery_matrix,
        cities,
        percentage_difference,
        delivery_difference,
    )

    return merged
