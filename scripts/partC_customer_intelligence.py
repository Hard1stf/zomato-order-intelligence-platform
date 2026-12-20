"""Generate the Part C customer intelligence report from committed CSV files."""

from pathlib import Path

import pandas as pd

from src.customer_intelligence import audit_baskets, segment_customers
from src.recommender import evaluate_ratings


DATA = Path("data")
REPORT = Path("reports/partC_customer_intelligence.md")


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v) for v in values) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def segmentation_section(customers):
    scores, profiles, ratios, needed, centers = segment_customers(customers)
    k_rows = [[k, f"{wcss:,.4f}", f"{dunn:.8f}"] for k, wcss, dunn in scores]
    # Match actions to profiles sorted by monthly frequency, independent of cluster IDs.
    names = ["Occasional small baskets", "Late-night large baskets", "Frequent promo users"]
    actions = [
        "Test a small meal bundle after 14 days of inactivity.",
        "Reserve extra rider capacity near late-night kitchens.",
        "Test a loyalty reward after five orders against a coupon-only control.",
    ]
    if len(profiles) != len(names):
        raise ValueError("Review segment names and actions for these profiles.")
    assert profiles.avg_order_value_inr.argmax() == profiles.late_night_share.argmax() == 1
    assert profiles.promo_share.argmax() == 2
    profile_rows, center_rows = [], []
    for i, (size, orders, value, promo, late) in enumerate(profiles.itertuples(index=False, name=None)):
        profile_rows.append([names[i], f"{size:,}", f"{orders:.4f}", f"{value:.4f}",
                             f"{promo:.6f}", f"{late:.6f}", actions[i]])
        center_rows.append([names[i], f"{centers[i, 0]:.6f}", f"{centers[i, 1]:.6f}"])
    variance = [[i + 1, f"{ratio:.9f}", f"{ratios[:i+1].sum():.9f}"]
                for i, ratio in enumerate(ratios)]
    drop_three = 1 - scores[1][1] / scores[0][1]
    drop_four = 1 - scores[2][1] / scores[1][1]
    return [
        "## Customer segments",
        f"K-Means used {len(customers):,} customers, 10 initializations per K and seed 42. "
        "Monthly orders, average order value, promotional share and late-night share were "
        "standardized so that rupee amounts would not dominate the distances. WCSS is the "
        "within-cluster sum of squares. The Dunn index divides the smallest Euclidean distance "
        "between points in different groups by the largest distance within a group.",
        table(["K", "WCSS", "Dunn index"], k_rows),
        f"Choose K = {len(profiles)}. WCSS falls {drop_three:.2%} from two to three groups, "
        f"then only {drop_four:.2%} from three to four. This is the largest slowdown in "
        "absolute WCSS improvement. The Dunn index also peaks at three and drops sharply "
        "at four, suggesting that the extra boundary separates customers with similar habits.",
        "### Profiles in original units",
        table(["Segment", "Customers", "Monthly orders", "Mean basket (INR)",
               "Promo share", "Late-night share", "Proposed action"], profile_rows),
        "### Principal component analysis",
        table(["Component", "Explained variance ratio", "Cumulative ratio"], variance),
        f"Retaining at least 95% of variance requires {needed} components. The first two "
        f"retain {ratios[:2].sum():.4%}. Centroids below are projected from standardized space.",
        table(["Segment", "PC1", "PC2"], center_rows),
        "PCA captures linear variation, so it can miss interactions between ordering frequency "
        "and promotion usage. A two-dimensional projection also hides some variation that may "
        "matter when deciding who should receive an offer.",
    ]


def anomaly_section(train, test, injected):
    result = audit_baskets(train, test, injected)
    def rows(values):
        return [[name, count, tp, f"{p:.6f}", f"{r:.6f}", f"{f1:.6f}"]
                for name, count, tp, p, r, f1 in values]

    columns = ["Flagged", "True positives", "Precision", "Recall", "F1"]
    z, iqr, forest = result["methods"]
    assert z[5] >= max(iqr[5], forest[5])
    deployment = (
        f"Use the z-score rule for initial review on this panel. It caught {z[2]} of "
        f"{result['positives']} injected orders with {z[1]-z[2]} false alarms. The IQR rule "
        f"added {iqr[1]-iqr[2]} false alarms, and the 1% forest missed "
        f"{result['positives']-forest[2]} anomalies. Strong skew is present: Part A training "
        f"basket skewness was {result['training_skew']:.6f}. Many extreme values can pull "
        "the mean upward and inflate the standard deviation, masking unusual baskets. "
        "The results show no missed injected baskets from masking here. Check false alarms "
        "and missed cases on fresh labels before automating any intervention."
    )
    assert len(deployment.split()) <= 120
    return [
        "## Abnormal baskets",
        f"This retrospective audit combines {result['count']:,} distinct cleaned orders "
        "from both non-imputed partitions. Missing numeric values use pooled column medians "
        "for this audit only. No predictive model is refitted. The anomaly IDs are used only "
        f"for scoring. Combined basket skewness is {result['combined_skew']:.6f}.",
        "The z-score uses the population standard deviation. The IQR rule flags values "
        "outside Q1 minus 1.5 IQR and Q3 plus 1.5 IQR. Isolation Forest uses 100 trees "
        "and seed 42 on items, basket value, distance, preparation time and rider load.",
        table(["Method", *columns], rows(result["methods"])),
        "### Isolation Forest sensitivity",
        table(["Contamination", *columns], rows(result["sensitivity"])),
        "### Deployment assessment",
        deployment,
    ]


def recommendation_section(ratings):
    results = evaluate_ratings(ratings)
    baseline, item = results["global_rmse"], results["item_rmse"]
    assert item < baseline
    picks = [[user, rank, restaurant, f"{rating:.6f}"]
             for user, pairs in results["lists"].items()
             for rank, (restaurant, rating) in enumerate(pairs, start=1)]
    return [
        "## Restaurant recommendations",
        f"The independent panel contains {len(ratings):,} ratings from {results['users']:,} "
        f"observed users across {results['items']} restaurants. Its matrix is "
        f"{results['sparsity']:.6%} empty. Panel user IDs are separate from customer IDs.",
        f"A random 80/20 split with seed 42 kept {results['train']:,} ratings for fitting "
        f"and {results['test']:,} for evaluation. The global training mean is "
        f"{results['mean']:.6f}. Training user means were subtracted from observed ratings "
        "before filling missing entries with zero and computing cosine similarity between columns.",
        "For each target, keep up to ten rated restaurants with positive similarity. Sort by "
        "descending similarity, breaking ties by smaller restaurant ID. Add the weighted sum "
        "of centered ratings divided by the sum of absolute weights to the user's mean. "
        "No positive neighbours gives the user mean. An unseen user gets the global training mean.",
        table(["Held-out predictor", "RMSE"], [
            ["Global training mean", f"{baseline:.6f}"],
            ["Item-based collaborative filtering", f"{item:.6f}"],
        ]),
        f"The item-based predictor lowers RMSE by {1-item/baseline:.2%}. Despite the "
        f"sparsity, each observed user rated {len(ratings)/results['users']:.2f} restaurants "
        "on average. Pooling overlap across users lets the model use preferences shared "
        "between restaurants while retaining a fallback for users with little history.",
        "### Top five after refitting on all ratings",
        "Only after measuring both errors were all ratings restored. Every rated restaurant "
        "was excluded. Predicted ratings are ranked after rounding to six decimals, with "
        "smaller restaurant IDs first for ties.",
        table(["User", "Rank", "Restaurant", "Predicted rating"], picks),
    ]


def main():
    lines = ["# Part C: Customer Intelligence"]
    lines.extend(segmentation_section(pd.read_csv(DATA / "customers.csv")))
    lines.extend(anomaly_section(pd.read_csv(DATA / "train.csv"),
                                 pd.read_csv(DATA / "test.csv"),
                                 pd.read_csv(DATA / "anomaly_truth.csv")))
    lines.extend(recommendation_section(pd.read_csv(DATA / "interactions.csv")))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    body = "\n\n".join(lines) + "\n"
    REPORT.write_text(body, encoding="utf-8")
    print(body)
    print(f"Customer intelligence checks passed. Report written to {REPORT.as_posix()}")


if __name__ == "__main__":
    main()
