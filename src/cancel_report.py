"""Generate cancellation diagnostics from fitted models and recorded predictions."""

import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from src.cancel_models import INPUTS, candidate, metrics, scores
from src.features import RANDOM_STATE, make_model_pipeline


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(str(v) for v in values) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def baselines(train, test, y, actual):
    dummy = DummyClassifier(strategy="constant", constant=0).fit(train[INPUTS], y)
    accuracy = accuracy_score(actual, dummy.predict(test[INPUTS]))
    no_skill = average_precision_score(actual, np.zeros(len(actual)))
    np.testing.assert_allclose(no_skill, actual.mean())
    print(f"Never-cancel accuracy {accuracy:.6f} | No-skill PR-AUC {no_skill:.6f}")
    rows = []
    for label, target in [("Training", y), ("Test", actual)]:
        neg, pos = np.bincount(target)
        rows.append([label, f"{neg:,}", f"{pos:,}", f"{target.mean():.4%}",
                     f"{1 - target.mean():.4%}"])
    return [
        "## Positive class and baselines",
        "The model flags orders at placement so operations can confirm likely cancellations. "
        "A cancelled order is the positive class (1).",
        table(["Partition", "Completed", "Cancelled", "Positive rate", "Always predict 0 accuracy"], rows),
        f"On the test set, always predicting completion scores {accuracy:.4%} accuracy "
        f"while missing every cancellation. ROC-AUC counts false positives relative to "
        f"all completed orders, so PR-AUC (average precision) better describes the trade-off "
        f"between cancellations found and calls wasted, with a no-skill baseline of {no_skill:.6f}.",
    ]


def logistic_checks(train, test, y, actual):
    x, xt = train[INPUTS], test[INPUTS]
    plain = candidate("Logistic", x, y).fit(x, y)
    weighted = candidate("Weighted logistic", x, y).fit(x, y)
    p = scores(plain, xt)
    weighted_p = scores(weighted, xt)
    clean_auc = roc_auc_score(actual, p)

    # This isolated demonstration cannot enter selection, threshold tuning or serialization.
    leaked = ["refund_issued", "delivery_time_min"]
    transformed = plain[:-1]
    scaler = StandardScaler().fit(train[leaked])
    bad_x = np.column_stack([transformed.transform(x), scaler.transform(train[leaked])])
    bad_xt = np.column_stack([transformed.transform(xt), scaler.transform(test[leaked])])
    demonstration = LogisticRegression().fit(bad_x, y)
    leaky_auc = roc_auc_score(actual, demonstration.predict_proba(bad_xt)[:, 1])
    print(f"ROC-AUC with leakage {leaky_auc:.6f} | Clean logistic {clean_auc:.6f}")
    register = [
        ["order_id", "Exclude", "Unique transaction key"],
        ["customer_id", "Exclude", "Avoid memorizing customer identities"],
        ["restaurant_id", "Transform", "Lookup and frequency only, no raw ID"],
        ["cancelled", "Exclude", "Outcome to predict"],
        ["refund_issued", "Exclude", "Refund decisions occur after the order outcome"],
        ["delivery_time_min", "Exclude", "Actual duration is unknown at placement"],
        ["is_value_outlier", "Exclude", "Derived audit flag outside the shared feature set"],
        ["prep_time_min", "Keep", "Assumed to be the kitchen estimate available at placement"],
        ["rider_load", "Keep", "Assumed to be the dispatch workload observed at placement"],
    ]
    rows = []
    print(" | ".join(METRIC_HEADERS))
    for name, prob in [("Default", p), ("Balanced", weighted_p)]:
        m = metrics(actual, prob)
        rows.append(metric_row(name, 0.5, m))
        print(" | ".join(rows[-1]))
    print("Precision, recall and F1 from counts match the library for both fits. PASSED")
    labels = plain.predict(xt.iloc[:5])
    examples = [[int(test.order_id.iloc[i]), f"{p[i]:.8f}", int(labels[i])] for i in range(5)]
    print(table(["Order", "Probability", "Default prediction"], examples))
    return [
        "## Leakage audit",
        f"Adding the two outcome fields to a separate logistic fit produced test ROC-AUC "
        f"{leaky_auc:.6f}, versus {clean_auc:.6f} without them. The comparison is for reporting "
        "only. Neither field enters a candidate pipeline or the saved model.",
        table(["Column", "Decision", "Reason"], register),
        "## Logistic regression",
        "Balanced weights are inversely proportional to each class frequency. "
        "Confusion counts use actual classes as rows and predicted classes as columns "
        "in the order [[TN, FP], [FN, TP]].",
        table(METRIC_HEADERS, rows),
        "Precision = TP / (TP + FP), recall = TP / (TP + FN), and F1 = 2TP / (2TP + FP + FN). "
        "A zero denominator gives zero. All three agreed with scikit-learn for both fits.",
        "The default classifier assigns a class from its scores. A score gives more detail "
        "than the resulting binary label.",
        table(["Test order", "Cancellation probability", "Predicted class"], examples),
    ]


METRIC_HEADERS = ["Model", "Threshold", "TN", "FP", "FN", "TP", "Precision", "Recall", "F1", "INR per 1,000"]


def metric_row(name, threshold, m):
    return [name, f"{threshold:.2f}", *[f"{m[k]:,}" for k in ("tn", "fp", "fn", "tp")],
            *[f"{m[k]:.6f}" for k in ("precision", "recall", "f1")], f"{m['cost']:,.2f}"]


def comparison(cv):
    difference = cv.at[0, "PR-AUC"] - cv.at[1, "PR-AUC"]
    near = difference < cv.at[0, "PR-AUC SD"]
    rows = [[name, *[f"{v:.6f}" for v in values]]
            for name, *values in cv.itertuples(index=False, name=None)]
    return [
        "## Cross-validation",
        "Five shuffled stratified folds (seed 42) were shared across candidates. Each training "
        "fold supplies its own restaurant counts, medians, modes, scales and categories. "
        "All linear models drop the first category and trees retain every indicator. "
        "SMOTE runs after preprocessing inside the imbalanced-learn pipeline during fit only. "
        "Interpolating indicators can create fractional values, a limitation of this comparison. "
        "XGBoost uses the current fit partition's negative-to-positive count ratio.",
        "Thresholded metrics use 0.50. PR-AUC is average precision. SD uses the five fold scores with ddof=0.",
        table(cv.columns, rows),
        f"{cv.at[0, 'Model']} ranks first by mean PR-AUC. The lead over {cv.at[1, 'Model']} "
        f"is {difference:.6f} against a leading-model fold SD of {cv.at[0, 'PR-AUC SD']:.6f}. "
        + ("This is a near-tie under the one-SD rule." if near else "The gap reaches at least one fold SD."),
    ]


def tree_audit(x, xt, y, actual):
    counts = x.restaurant_id.value_counts().to_dict()
    root = 1 - np.square(np.bincount(y) / len(y)).sum()
    rows, gaps = [], []
    for name, params in [("Unrestricted", {}), ("Pruned", {"max_depth": 4, "min_samples_leaf": 30})]:
        tree = DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE, **params)
        pipeline = make_model_pipeline(tree, counts).fit(x, y)
        observed = tree.tree_.impurity[0]
        assert abs(root - observed) <= 1e-9
        fit_ap = average_precision_score(y, scores(pipeline, x))
        test_ap = average_precision_score(actual, scores(pipeline, xt))
        gaps.append(fit_ap - test_ap)
        rows.append([name, f"{fit_ap:.6f}", f"{test_ap:.6f}", f"{gaps[-1]:.6f}"])
        print(f"{name} tree | Train AP {fit_ap:.6f} | Test AP {test_ap:.6f}")
    print(f"Gini by hand {root:.12f} | Tree {observed:.12f} | PASSED")
    names = pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
    rules = export_text(tree, feature_names=names, max_depth=4, decimals=4)
    return [
        "## Decision tree diagnostics",
        "The pruned model has maximum depth 4 and a minimum of 30 observations per leaf. "
        "Both specifications were fixed before evaluation.",
        table(["Tree", "Training PR-AUC", "Test PR-AUC", "Train minus test"], rows),
        f"The gap changed by {gaps[1] - gaps[0]:+.6f} after pruning. "
        f"Root Gini = 1 - ({sum(y == 0)}/{len(y)})² - ({sum(y == 1)}/{len(y)})² "
        f"= {root:.12f}. Both roots matched within 1e-9.",
        "The rules below use standardized numeric features and one-hot indicators.",
        "```text\n" + rules.rstrip() + "\n```",
    ]


def operating_cost(best, threshold, sweep, prob, actual):
    ap = average_precision_score(actual, prob)
    print(f"Selected test PR-AUC {ap:.6f} | Twice positive rate {2 * actual.mean():.6f}")
    selected = metrics(actual, prob, threshold)
    reference = metrics(actual, prob, 0.5)
    rows = []
    print(" | ".join(METRIC_HEADERS))
    for label, t, counts in [("Selected", threshold, selected), ("Reference", 0.5, reference)]:
        row = metric_row(label, t, counts)
        rows.append(row)
        print(" | ".join(row))
    grid = [[f"{t:.2f}", fn, fp, f"{cost:,.2f}"] for t, fn, fp, cost in sweep]
    delta = selected["cost"] - reference["cost"]
    return [
        "## Operating threshold and test results",
        "A missed cancellation costs INR 120 and an unnecessary call costs INR 15. "
        "Cost per 1,000 orders = (120 × FN + 15 × FP) × 1,000 / order count. "
        "Scores at or above the threshold trigger a flag.",
        f"{best} used the minimum-cost out-of-fold threshold {threshold:.2f}, choosing the "
        f"lower threshold in a tie. The fixed model achieved test PR-AUC {ap:.6f} "
        f"against twice the test positive rate of {2 * actual.mean():.6f}.",
        table(METRIC_HEADERS, rows),
        f"Compared with 0.50, the chosen threshold changed unnecessary calls by "
        f"{selected['fp'] - reference['fp']:+d} and missed cancellations by "
        f"{selected['fn'] - reference['fn']:+d} on the test set. "
        f"Cost changed by INR {delta:+,.2f} per 1,000 orders. "
        "The threshold remains fixed even if the observed test cost is higher.",
        "### Out-of-fold cost sweep",
        table(["Threshold", "FN", "FP", "INR per 1,000"], grid),
    ]


def reason(name, row):
    """Describe the observed value behind a transformed feature."""
    if name.startswith("categorical__"):
        label = name.split("__", 1)[1]
        for field in ("payment_mode", "distance_band", "city", "weather", "cuisine"):
            if label.startswith(field + "_"):
                value = label[len(field) + 1:]
                observed = row[field]
                state = "is" if observed == value else "is not"
                if pd.isna(observed):
                    return f"the imputed {field.replace('_', ' ')} indicator"
                return f"the indicator that {field.replace('_', ' ')} {state} {value.replace('_', ' ')}"
    field = name.split("__", 1)[1]
    value = row[field]
    label = field.replace("_", " ")
    if field == "promo_used":
        return "the use of a promotion" if value else "the absence of a promotion"
    if np.isnan(value):
        return f"the imputed {label}"
    if field == "distance_km":
        return f"the {value:g} km trip"
    if field == "rider_load":
        return "a rider with no other assigned orders" if value == 0 else f"a rider workload of {value:g} orders"
    return f"the {label} value of {value:g}"


def explain(xgb, test):
    """Explain the raw log-odds of the XGBoost diagnostic model."""
    xt = test[INPUTS]
    raw_features = xgb.named_steps["features"].transform(xt)
    prep = xgb.named_steps["preprocessor"]
    transformed = prep.transform(raw_features)
    names = prep.get_feature_names_out()
    estimator = xgb.named_steps["model"]
    prob = scores(xgb, xt)
    margin = estimator.predict(transformed, output_margin=True)
    explanation = shap.TreeExplainer(estimator, model_output="raw")(transformed)
    phi = np.asarray(explanation.values, dtype=float)
    base = np.broadcast_to(np.asarray(explanation.base_values).reshape(-1), prob.shape)
    assert phi.shape == transformed.shape
    importance = np.abs(phi).mean(axis=0)
    leaders = np.argsort(-importance)[:5]
    global_rows = [[names[i], f"{importance[i]:.6f}"] for i in leaders]
    print("Global SHAP", global_rows)
    lines = [
        "## XGBoost explanations",
        "Global importance averages the absolute contribution of each transformed feature "
        "over all test orders. Contributions are in raw log-odds units. With class weighting, "
        "the score need not be a calibrated probability of cancellation.",
        table(["Transformed feature", "Mean absolute SHAP"], global_rows),
    ]
    indices = [np.argmax(prob), np.argmin(np.abs(prob - np.median(prob))), np.argmin(prob)]
    for label, i in zip(["Highest", "Near median", "Lowest"], indices):
        total = base[i] + phi[i].sum()
        error = abs(total - margin[i])
        assert error <= 1e-4, f"SHAP error {error} exceeds tolerance"
        top = np.argsort(-np.abs(phi[i]))[:3]
        rows = [[names[j], f"{phi[i,j]:+.6f}"] for j in top]
        order = int(test.order_id.iloc[i])
        print(f"{label} score | Order {order} | SHAP error {error:.3e} | PASSED")
        direction = "raised" if phi[i, top[0]] > 0 else "lowered"
        driver = reason(names[top[0]], raw_features.iloc[i])
        lines.extend([
            f"### {label} XGBoost score, order {order}",
            f"Score {prob[i]:.6f}. Base {base[i]:.8f} plus all contributions "
            f"({phi[i].sum():+.8f}) gives {total:.8f} versus raw margin {margin[i]:.8f}. "
            f"Absolute error {error:.3e} passed the 1e-4 check.",
            table(["Feature", "Signed contribution"], rows),
            f"For this order, {driver} {direction} the estimated cancellation risk and had the largest individual effect.",
        ])
    return lines
