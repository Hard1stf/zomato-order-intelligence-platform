"""Compare reference and observed distributions without modifying the saved datasets."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import FEATURE_COLUMNS
from src.serving import ROOT

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def psi(expected, actual):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = np.where(expected == 0, 1e-4, expected)
    actual = np.where(actual == 0, 1e-4, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(reference, observed):
    reference, observed = np.asarray(reference.dropna()), np.asarray(observed.dropna())
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    # Extend the outer limits to include every observation, even novel extremes.
    edges = np.r_[-np.inf, edges[1:-1], np.inf]
    ref_counts = np.histogram(reference, bins=edges)[0]
    obs_counts = np.histogram(observed, bins=edges)[0]
    assert ref_counts.sum() == len(reference) and obs_counts.sum() == len(observed)
    return psi(ref_counts / len(reference), obs_counts / len(observed)), len(edges) - 1


def category_shares(series):
    return series.fillna("missing").value_counts(normalize=True).reindex(CATEGORIES, fill_value=0).to_numpy()


def flag(value):
    return "no drift" if value < .1 else "monitor" if value <= .2 else "significant drift"


def compare(reference, observed):
    rows = []
    for feature in NUMERIC:
        result = ks_2samp(reference[feature].dropna(), observed[feature].dropna())
        value, bins = numeric_psi(reference[feature], observed[feature])
        rows.append([feature, bins, f"{result.statistic:.6f}", f"{result.pvalue:.6e}",
                     value, flag(value), "yes" if feature in FEATURE_COLUMNS else "not a model feature"])
    value = psi(category_shares(reference.weather), category_shares(observed.weather))
    rows.append(["weather", 4, "N/A", "N/A", value, flag(value), "yes"])
    return rows


def shifted_copy(test):
    shifted = test.copy()
    shifted["distance_km"] += 4
    already = int(shifted.weather.eq("heavy_rain").sum())
    goal = round(.25 * len(shifted))
    candidates = shifted.index[shifted.weather.fillna("missing").ne("heavy_rain")]
    chosen = np.random.default_rng(42).choice(candidates, size=goal-already, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    assert int(shifted.weather.eq("heavy_rain").sum()) == goal
    return shifted, goal-already


def drift_report(train, test):
    from mlops.reporting import table
    shifted, changed = shifted_copy(test)
    original, synthetic = compare(train, test), compare(train, shifted)
    assert all(row[4] <= .2 for row in original)
    assert next(row[4] for row in synthetic if row[0] == "distance_km") > .2
    lines = ["## Drift detection", "",
             "Reference: non-imputed training rows. Numeric missing values are ignored; weather missingness is an explicit fourth category. Quantile edges are deduplicated and outer bins include out-of-reference-range observations. Zero shares receive 0.0001. KS p-values are descriptive for discrete variables with ties.",
             "", f"Missing weather: {train.weather.isna().sum():,} training and {test.weather.isna().sum():,} test rows.",
             f"Shift: +4 km for observed distances; {changed:,} rows relabelled heavy_rain. Final heavy rain count: {shifted.weather.eq('heavy_rain').sum():,}/{len(shifted):,} ({shifted.weather.eq('heavy_rain').mean():.2%}).",
             ""]
    for title, records in [("Unshifted test", original), ("Shifted test (synthetic stress test)", synthetic)]:
        lines += [f"### {title}", "", table(["Input", "Bins", "KS statistic", "KS p-value", "PSI", "Status", "Model feature"],
                  [row[:4] + [f"{row[4]:.6f}"] + row[5:] for row in records]), ""]
    lines += ["Investigate any PSI above 0.2 and monitor values between 0.1 and 0.2 on subsequent batches, checking data quality and sample size first. Retrain only after persistent change or measured performance degradation on newly labelled data, and release only after passing the gates and reviewing fairness.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    print(drift_report(pd.read_csv(ROOT / "data/train.csv"), pd.read_csv(ROOT / "data/test.csv")))
    print("Drift comparison checks passed.")
