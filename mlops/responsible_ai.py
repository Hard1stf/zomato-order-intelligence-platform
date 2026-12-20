"""Fairness, privacy and human oversight on the same held-out predictions."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score, root_mean_squared_error)

from mlops.reporting import table
from src.serving import ROOT, ETA_FILE, CANCEL_FILE, SERVING_META, sha256

DATA = ROOT / "data"


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else float("nan")


def fairness(test, probability, threshold):
    frame = test.assign(flag=(probability >= threshold).astype(int))
    rows = []
    for city, group in frame.groupby("city", sort=True):
        y, f = group.cancelled, group.flag
        tp, fp = int(((y == 1) & (f == 1)).sum()), int(((y == 0) & (f == 1)).sum())
        positives = int(y.sum())
        rows.append([city, len(group), positives, f.mean(), safe_ratio(tp, positives),
                     safe_ratio(fp, len(group)-positives), safe_ratio(tp, tp+fp)])
    assert len(rows) == 5 and np.isfinite(np.array([row[3:] for row in rows])).all()
    selection = [row[3] for row in rows]
    tpr = [row[4] for row in rows]
    parity, opportunity = max(selection)-min(selection), max(tpr)-min(tpr)
    ratio = safe_ratio(min(selection), max(selection))
    table_text = table(["City", "Orders", "Actual positives", "Selection rate", "TPR", "FPR", "Precision"],
                       [r[:3]+[f"{v:.4f}" for v in r[3:]] for r in rows])
    return rows, table_text, parity, opportunity, ratio


# Classification concerns identifiability in a real analogous system.
DIRECT = {"order_id", "customer_id", "user_id", "ticket_id"}
QUASI = {"restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
         "prep_time_min", "rider_load", "payment_mode", "promo_used", "monthly_orders",
         "avg_order_value_inr", "promo_share", "late_night_share", "rating", "avg_prep_min",
         "price_tier", "delivery_time_min", "cancelled", "refund_issued", "is_value_outlier",
         "text", "question", "answer"}
NON = {"weather", "cuisine", "category", "doc_id", "expected_doc_id", "domain", "score"}


def privacy_report():
    rows = []
    for path in sorted(list(DATA.glob("*.csv")) + list(DATA.glob("*.json"))):
        if path.suffix == ".csv":
            fields = pd.read_csv(path, nrows=0).columns
        else:
            values = json.loads(path.read_text(encoding="utf-8"))
            fields = sorted({key for record in values for key in record})
        for field in fields:
            if field in DIRECT:
                kind, reason = "Direct identifier", "Unique linkable entity or event key; synthetic pseudonym here"
            elif field in QUASI:
                kind, reason = "Quasi-identifier", "Free text may expose identifiers" if field in {"text", "question", "answer"} else "Can contribute to linkage with other attributes"
                if path.name == "help_center.json" and field == "text":
                    kind, reason = "Non-identifying", "Fixed synthetic policy text, not a customer message"
            elif field in NON:
                kind, reason = "Non-identifying", "Policy, environmental or evaluation category in this dataset"
            else:
                raise AssertionError(f"Unclassified field {path.name}:{field}")
            rows.append([path.name, field, kind, reason])
    return "\n".join(["## Privacy inventory", "",
        "All records are synthetic. This conservative classification considers the analogous fields in a real system; unique synthetic record keys are treated as linkable identifiers, not actual names. Outcomes and behavioural attributes can aid reidentification when combined.",
        "", table(["Data file", "Column or key", "Classification", "Reason"], rows), "",
        "Pseudonymisation replaces identifying values with tokens while allowing linkage or reidentification using additional information. Anonymisation removes or transforms information so individuals cannot reasonably be identified, including through linkage.",
        "", "Decision: do not store identifiers at all in prediction logs, not even hashes or pseudonyms. A stable pseudonym would still permit tracking people over time and is unnecessary for aggregate operations. Log only timestamps, artifact version, endpoint, prediction, confidence proxy, latency and error flag. Restrict access and retention because timestamps and predictions can still be sensitive in a real deployment. Do not log support questions or request bodies.", ""])


def oversight(test, probability, threshold):
    lower = .50  # Part B's explicitly evaluated reference threshold
    bands = [(probability < lower, f"below {lower:.2f}", "No action"),
             ((probability >= lower) & (probability < threshold), f"{lower:.2f} to below {threshold:.2f}", "Proactive confirmation message"),
             (probability >= threshold, f"{threshold:.2f} or above", "Human support call")]
    rows = []
    for index, (mask, interval, action) in enumerate(bands):
        positives = int(test.loc[mask, "cancelled"].sum())
        negatives = int(mask.sum())-positives
        cost = (15*negatives if index == 2 else 120*positives)*1000/len(test)
        rows.append([interval, action, int(mask.sum()), f"{mask.mean()*1000:,.2f}",
                     positives, negatives, f"{cost:,.2f}"])
    assert sum(row[2] for row in rows) == len(test)
    def cost_at(t):
        f = probability >= t
        y = test.cancelled.to_numpy()
        return (120*int(((y == 1) & ~f).sum())+15*int(((y == 0) & f).sum()))*1000/len(y)
    return "\n".join(["## Human oversight", "",
        "The lower boundary is the Part B 0.50 reference and the upper boundary is the selected 0.55 training out-of-fold cost-minimising threshold. Both were included in the Part B sweep. Scores are uncalibrated prioritisation signals, not certain outcomes.",
        "", table(["Risk score", "Action", "Test orders", "Per 1,000", "Actual cancelled", "Actual completed", "Proxy cost INR/1,000"], rows), "",
        f"The Part B proxy charges INR 120 for each missed cancellation and INR 15 for each unnecessary call. With a call at {threshold:.2f}, the historical proxy cost is INR {cost_at(threshold):,.2f}/1,000; calling from {lower:.2f} raises it to INR {cost_at(lower):,.2f}/1,000. For messages, conservatively count the missed-cancellation cost until a trial estimates their price and effect. Extra message cost is not known and is not included. These retrospective proxies do not show that messages or calls prevent cancellations.",
        "", "A human reviews high-risk flags and can override them; no order is rejected, price changed or customer penalised solely from a model score.", ""])


def model_cards(train, test, models, eta, probability, fair_table, parity, opportunity, ratio):
    target = test.delivery_time_min
    rmse = root_mean_squared_error(target, eta)
    baseline = root_mean_squared_error(target, np.full(len(test), train.delivery_time_min.mean()))
    gain = 1-rmse/baseline
    SERVING_META.write_text(json.dumps({"eta_sha256": sha256(ETA_FILE), "cancel_sha256": sha256(CANCEL_FILE),
        "eta_test_rmse": float(rmse), "eta_baseline_rmse": float(baseline),
        "eta_model_quality_proxy": float(gain)}, indent=2)+"\n", encoding="utf-8")
    frame = test.assign(eta=eta)
    frame["band"] = pd.cut(frame.distance_km, [0,3,6,np.inf], labels=["short","medium","long"], include_lowest=True).astype(object).fillna("distance missing")
    segments = []
    for key in ("city", "band"):
        for label, group in frame.groupby(key, sort=True):
            segments.append([key, label, len(group), f"{root_mean_squared_error(group.delivery_time_min, group.eta):.6f}",
                             f"{mean_absolute_error(group.delivery_time_min, group.eta):.6f}"])
    common = f"Training: {len(train):,} cleaned synthetic orders, seed 42, with {len(test):,} held-out test orders. The fitted pipelines contain shared order-time features, training restaurant frequencies and training-only preprocessing."
    eta_text = "\n".join(["# Model card: Delivery-Time Estimation", "", "## Intended use", "",
        "Lasso regression for approximate delivery-time planning on synthetic data. It is not a contractual ETA or a reason to penalise a rider.", "",
        "## Data and evaluation", "", common, "", f"Artifact SHA-256: {sha256(ETA_FILE)}.", "",
        table(["Metric", "Held-out value"], [["RMSE (minutes)", f"{rmse:.6f}"], ["MAE (minutes)", f"{mean_absolute_error(target, eta):.6f}"],
             ["R-squared", f"{r2_score(target, eta):.6f}"], ["Mean baseline RMSE", f"{baseline:.6f}"], ["Relative improvement", f"{gain:.2%}"]]), "",
        "## Segments", "", table(["Segment type","Segment","Orders","RMSE","MAE"], segments), "",
        "## Limitations and ethics", "", "Missing distance has much higher error. Real traffic, weather, restaurant coverage and rider estimates can differ from synthetic data. Monitor error by city and distance, provide ranges or uncertainty after calibration, and allow human corrections. The logged ETA confidence is only the overall held-out relative RMSE improvement, not a per-order probability. Do not use predictions to rate workers or deny service.", ""])
    flags = models.flags(probability)
    y = test.cancelled
    cancel_text = "\n".join(["# Model card: Cancellation-Risk Classification", "", "## Intended use", "",
        "Weighted XGBoost to prioritise voluntary confirmation and human support. Never cancel orders automatically or penalise customers based on a flag.", "",
        "## Data and evaluation", "", common, "", f"Artifact SHA-256: {sha256(CANCEL_FILE)}. Threshold {models.threshold:.2f} chosen on training out-of-fold scores.", "",
        table(["Metric","Held-out value"], [["Average precision", f"{average_precision_score(y, probability):.6f}"],
             ["ROC-AUC", f"{roc_auc_score(y, probability):.6f}"], ["Recall", f"{recall_score(y, flags):.6f}"],
             ["Precision", f"{precision_score(y, flags):.6f}"], ["Positive rate", f"{y.mean():.6f}"],
             ["False negatives", int(((y == 1) & (flags == 0)).sum())], ["False positives", int(((y == 0) & (flags == 1)).sum())]]), "",
        "## Segments", "", fair_table, "", f"Demographic parity difference {parity:.6f}; equal-opportunity difference {opportunity:.6f}; selection ratio {ratio:.6f}.",
        "", "## Limitations and ethics", "", "Weighted scores need separate calibration before interpretation as probabilities. Most flagged orders do not cancel. Small city samples give uncertain rates, and the synthetic population does not establish real-world fairness. The neural challenger had lower average precision and higher proxy cost. Confirm or override flags with a human, monitor disparities and false alarms, and validate on independent real data before deployment.", ""])
    (ROOT/"docs/model_card_eta.md").write_text(eta_text+"\n", encoding="utf-8")
    (ROOT/"docs/model_card_cancel_risk.md").write_text(cancel_text+"\n", encoding="utf-8")
    return rmse, gain


def responsible_report(train, test, models, eta, scores):
    rows, fair_table, parity, opportunity, ratio = fairness(test, scores, models.threshold)
    rmse, gain = model_cards(train, test, models, eta, scores, fair_table, parity, opportunity, ratio)
    group_sizes = [row[2] for row in rows]
    return "\n".join(["## Fairness", "", f"Operating threshold: {models.threshold:.2f}. Selection rate is the share flagged; TPR and FPR condition on actual cancelled and completed orders respectively. Precision conditions on flagged orders.", "",
        fair_table, "", table(["Measure","Value"], [["Demographic parity difference (maximum minus minimum selection)", f"{parity:.6f}"],
        ["Equal-opportunity difference (maximum minus minimum TPR)", f"{opportunity:.6f}"],
        ["Selection ratio (minimum / maximum selection)", f"{ratio:.6f} ({'FLAGGED' if ratio < .8 else 'not flagged'} at 0.80)"]]), "",
        f"These are descriptive, not a legal or statistical guarantee of fairness. There are only {min(group_sizes)} to {max(group_sizes)} actual positives per city. Review uncertainty and larger independent samples before drawing conclusions. One mitigation is to evaluate city-specific thresholds on new validation data to reduce TPR gaps; this can increase false calls, cost and complexity, so adopt only with human review and a documented audit.",
        "", privacy_report(), oversight(test, scores, models.threshold),
        "## Documentation", "", "Both model cards contain held-out aggregate and segment results. The risk register and release decisions are in docs/decisions.md.",
        f"The ETA quality proxy is relative test RMSE improvement ({gain:.2%}, RMSE {rmse:.6f} minutes); it is not a calibrated per-request confidence. Cancellation confidence is the uncalibrated score for the binary decision.", ""])
