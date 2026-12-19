
"""Analytical functions for the Part A data audit."""

import numpy as np
import pandas as pd
# import scipy as stats
from scipy import stats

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


def exploratory_analysis(train):
    """Calculate training-only skewness and feature correlations."""

    lines = [
        "",
        "## Exploratory Data Analysis (Task 7)",
        "",
        "All exploratory statistics are calculated using training data.",
        "",
        "### Skewness Before and After Log Transformation",
        "",
        "| Variable | Original Skewness | Log-Transformed Skewness |",
        "|---|---:|---:|",
    ]

    columns = [
        "delivery_time_min",
        "order_value_inr",
    ]

    for column in columns:
        original_skew = train[column].skew()

        # log1p calculates log(1 + x) and supports zero values.
        transformed_skew = np.log1p(train[column]).skew()

        lines.append(
            f"| {column} | {original_skew:.6f} | "
            f"{transformed_skew:.6f} |"
        )

        print(
            f"{column} skewness: "
            f"{original_skew:.6f} -> {transformed_skew:.6f}"
        )

    # Exclude identifiers, targets, and post-outcome information.
    features = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
    ]

    correlations = (
        train[features + ["delivery_time_min"]]
        .corr(method="pearson")["delivery_time_min"]
        .drop("delivery_time_min")
        .sort_values(key=abs, ascending=False)
        .head(3)
    )

    lines.extend([
        "",
        "### Top Three Features Correlated with Delivery Time",
        "",
        "Features are ranked by absolute Pearson correlation.",
        "Identifiers and post-outcome variables are excluded.",
        "",
        "| Feature | Pearson Correlation |",
        "|---|---:|",
    ])

    for feature, coefficient in correlations.items():
        lines.append(f"| {feature} | {coefficient:.6f} |")

        print(f"{feature} correlation: {coefficient:.6f}")

    lines.extend([
        "",
        "Correlation measures linear association and does not establish causation.",
    ])

    return lines


def data_quality_assessment(raw_orders):
    """Assess the four required data quality dimensions."""

    # Accuracy: operationally impossible values.
    invalid_items = raw_orders["items"] <= 0
    negative_distance = raw_orders["distance_km"] < 0

    accuracy_mask = invalid_items | negative_distance

    # Completeness: genuinely missing fields and literal NA weather.
    missing_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    missing_fields = (
        raw_orders[missing_columns].isna().any(axis=1)
    )

    literal_na = raw_orders["weather"].eq("NA")

    completeness_mask = missing_fields | literal_na

    # Consistency: alternate timestamp, city, and currency formats.
    timestamps = (
        raw_orders["order_ts"].astype("string").str.strip()
    )

    day_first = timestamps.str.contains(
        "/", regex=False, na=False
    )

    normalized_city = (
        raw_orders["city"]
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )

    inconsistent_city = (
        raw_orders["city"] != normalized_city
    )

    formatted_currency = (
        raw_orders["order_value_inr"]
        .astype("string")
        .str.contains("INR|,", regex=True, na=False)
    )

    consistency_mask = (
        day_first | inconsistent_city | formatted_currency
    )

    # Timeliness: parse both formats and verify the expected date window.
    year_first_dates = pd.to_datetime(
        timestamps[~day_first],
        format="%Y-%m-%d %H:%M",
        errors="coerce",
    )

    day_first_dates = pd.to_datetime(
        timestamps[day_first],
        format="%d/%m/%Y %H:%M",
        errors="coerce",
    )

    parsed_dates = pd.concat([
        year_first_dates,
        day_first_dates,
    ]).reindex(raw_orders.index)

    outside_window = ~parsed_dates.between(
        "2026-01-01 00:00",
        "2026-04-30 23:59",
    )

    future_dates = parsed_dates > pd.Timestamp.now()

    timeliness_mask = outside_window | future_dates

    lines = [
        "",
        "### Data Quality Assessment",
        "",
        "Counts represent affected raw rows, including duplicate rows.",
        "A row with multiple defects within one dimension is counted once.",
        "",
        "| Dimension | Observed Defect | Affected Rows | Cleaning Action |",
        "|---|---|---:|---|",
        (
            f"| Accuracy | Non-positive items: {invalid_items.sum():,}; "
            f"negative distances: {negative_distance.sum():,} | "
            f"{accuracy_mask.sum():,} | Step 4: remove impossible values |"
        ),
        (
            f"| Completeness | Empty fields and literal NA weather "
            f"({literal_na.sum():,} literal NA rows) | "
            f"{completeness_mask.sum():,} | "
            "Step 2: standardize missing markers; Task 4: impute |"
        ),
        (
            f"| Consistency | Alternate timestamps: {day_first.sum():,}; "
            f"city inconsistencies: {inconsistent_city.sum():,}; "
            f"currency formatting: {formatted_currency.sum():,} | "
            f"{consistency_mask.sum():,} | "
            "Steps 2 and 3: standardize strings and types |"
        ),
        (
            f"| Timeliness | Out-of-window timestamps: "
            f"{outside_window.sum():,}; future timestamps: "
            f"{future_dates.sum():,} | "
            f"{timeliness_mask.sum():,} | "
            "Step 3 parsing and Task 3 date validation |"
        ),
        "",
    ]

    return lines


def hypothesis_testing(train):
    """Perform the required statistical tests on training data."""

    alpha = 0.05

    lines = [
        "",
        "## Statistical Hypothesis Testing (Task 8)",
        "",
        "All tests use the imputed training dataset.",
        "Significance level: 0.05.",
        "",
    ]

    def record_test(name, h0, h1, result, reject_text, retain_text):
        """Record the statistic, p-value, and business interpretation."""

        rejected = result.pvalue < alpha

        decision = reject_text if rejected else retain_text

        lines.extend([
            f"### {name}",
            "",
            f"- H0: {h0}",
            f"- H1: {h1}",
            f"- Test statistic: {result.statistic:,.6f}",
            f"- p-value: {result.pvalue:.6e}",
            f"- Significance level: {alpha:.2f}",
            f"- Decision: {decision}",
            "",
        ])

        print(
            f"{name}: statistic={result.statistic:,.6f}, "
            f"p-value={result.pvalue:.6e}"
        )
        print(decision)

    # Test 1: Weather and delivery time.
    clear = train.loc[
        train["weather"] == "clear",
        "delivery_time_min",
    ]

    rain = train.loc[
        train["weather"] == "rain",
        "delivery_time_min",
    ]

    clear_sample = clear.sample(n=500, random_state=42)
    rain_sample = rain.sample(n=500, random_state=42)

    clear_normality = stats.shapiro(clear_sample)
    rain_normality = stats.shapiro(rain_sample)

    for name, result in [
        ("Clear Weather", clear_normality),
        ("Rainy Weather", rain_normality),
    ]:
        record_test(
            f"Shapiro-Wilk Normality Test: {name}",
            "Delivery times follow a normal distribution.",
            "Delivery times do not follow a normal distribution.",
            result,
            "Reject H0: delivery times show evidence of non-normality.",
            "Fail to reject H0: insufficient evidence of non-normality.",
        )

    both_normal = (
        clear_normality.pvalue >= alpha
        and rain_normality.pvalue >= alpha
    )

    if both_normal:
        lines.append(
            "Both normality tests failed to reject H0; "
            "Welch's independent t-test is selected."
        )

        weather_result = stats.ttest_ind(
            clear,
            rain,
            equal_var=False,
        )

        record_test(
            "Welch's Independent T-Test",
            "Mean delivery times are equal in clear and rainy weather.",
            "Mean delivery times differ between clear and rainy weather.",
            weather_result,
            "Reject H0: weather groups have significantly different mean delivery times.",
            "Fail to reject H0: insufficient evidence of different mean delivery times.",
        )

    else:
        lines.append(
            "At least one normality test rejected H0; "
            "the Mann-Whitney U test is selected."
        )

        weather_result = stats.mannwhitneyu(
            clear,
            rain,
            alternative="two-sided",
        )

        record_test(
            "Mann-Whitney U Test",
            "Delivery-time distributions are equal in clear and rainy weather.",
            "Delivery-time distributions differ between the weather groups.",
            weather_result,
            "Reject H0: delivery-time distributions differ significantly between clear and rainy weather.",
            "Fail to reject H0: insufficient evidence that weather-group delivery-time distributions differ.",
        )

    # Test 2: City and delivery time.
    cities = sorted(train["city"].unique())

    city_groups = [
        train.loc[
            train["city"] == city,
            "delivery_time_min",
        ]
        for city in cities
    ]

    lines.extend([
        "",
        "The city test follows the normality-based selection "
        "rule specified in the capstone instructions. "
        "Weather-group normality does not independently "
        "establish normality for every city.",
        "",
    ])

    if both_normal:
        city_result = stats.f_oneway(*city_groups)

        record_test(
            "One-Way ANOVA",
            "All five cities have equal mean delivery times.",
            "At least one city has a different mean delivery time.",
            city_result,
            "Reject H0: at least one city differs significantly in mean delivery time.",
            "Fail to reject H0: insufficient evidence of different city means.",
        )

    else:
        city_result = stats.kruskal(*city_groups)

        record_test(
            "Kruskal-Wallis Test",
            "Delivery-time distributions are equal across the five cities.",
            "At least one city has a different delivery-time distribution.",
            city_result,
            "Reject H0: delivery times differ significantly across at least one city.",
            "Fail to reject H0: insufficient evidence of differences in city delivery-time distributions.",
        )

    # Test 3: Payment mode and cancellation independence.
    observed = pd.crosstab(
        train["payment_mode"],
        train["cancelled"],
    ).reindex(columns=[0, 1], fill_value=0)

    chi_result = stats.chi2_contingency(observed)

    record_test(
        "Chi-Square Test of Independence",
        "Payment mode and cancellation status are independent.",
        "Payment mode and cancellation status are associated.",
        chi_result,
        "Reject H0: payment mode is significantly associated with cancellation.",
        "Fail to reject H0: insufficient evidence of an association.",
    )

    lines.extend([
        f"Degrees of freedom: {chi_result.dof}",
        "",
        "#### Observed Frequencies",
        "",
        "| Payment Mode | Not Cancelled | Cancelled |",
        "|---|---:|---:|",
    ])

    for mode, row in observed.iterrows():
        lines.append(
            f"| {mode} | {row[0]:,} | {row[1]:,} |"
        )

    lines.extend([
        "",
        "#### Expected Frequencies",
        "",
        "| Payment Mode | Not Cancelled | Cancelled |",
        "|---|---:|---:|",
    ])

    for mode, row in zip(
        observed.index,
        chi_result.expected_freq,
    ):
        lines.append(
            f"| {mode} | {row[0]:,.4f} | {row[1]:,.4f} |"
        )

    lines.extend([
        "",
        "A significant association does not prove that payment mode "
        "causes cancellation. Other variables may explain the association.",
        "",
    ])

    # Test 4: Confidence interval for mean delivery time.
    delivery_times = train["delivery_time_min"]

    n = len(delivery_times)
    mean = delivery_times.mean()
    std = delivery_times.std(ddof=1)

    standard_error = std / np.sqrt(n)
    margin = 1.96 * standard_error

    lower = mean - margin
    upper = mean + margin

    lines.extend([
        "### 95% Confidence Interval for Mean Delivery Time",
        "",
        "| Statistic | Value |",
        "|---|---:|",
        f"| Sample size | {n:,} |",
        f"| Sample mean (minutes) | {mean:.6f} |",
        f"| Sample standard deviation | {std:.6f} |",
        f"| Standard error | {standard_error:.6f} |",
        f"| Lower confidence bound | {lower:.6f} |",
        f"| Upper confidence bound | {upper:.6f} |",
        "",
        "If this sampling procedure were repeated many times, "
        "approximately 95% of the constructed intervals would "
        "contain the true population mean delivery time.",
        "",
        "### Type I and Type II Errors",
        "",
        "- Type I error: conclude that delivery times differ between "
        "clear and rainy weather when the null hypothesis is true.",
        "- Type II error: fail to detect a genuine difference in "
        "delivery times between the two weather groups.",
        "",
    ])

    print(
        f"95% confidence interval: "
        f"[{lower:.6f}, {upper:.6f}] minutes"
    )

    return lines


def run_statistical_audit(raw_orders, train, report_path):
    """Execute exploratory analysis and statistical hypothesis tests."""

    lines = []

    lines.extend(exploratory_analysis(train))
    lines.extend(data_quality_assessment(raw_orders))
    lines.extend(hypothesis_testing(train))

    with report_path.open("a", encoding="utf-8") as report:
        report.write("\n".join(lines) + "\n")

    print("\nExploratory and statistical analysis completed.")
