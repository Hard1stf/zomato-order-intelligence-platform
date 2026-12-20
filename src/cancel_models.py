"""Training and operating-cost calculations for order cancellation risk."""

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.features import RANDOM_STATE, make_model_pipeline


INPUTS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "prep_time_min", "rider_load", "weather", "payment_mode",
    "promo_used",
]
CANDIDATES = ("Logistic", "Weighted logistic", "SMOTE logistic", "Weighted forest", "XGBoost")
FN_COST = 120
FP_COST = 15


def candidate(name, orders, y):
    """Create an unfitted pipeline using only this training partition."""
    counts = orders["restaurant_id"].value_counts().to_dict()
    if name in CANDIDATES[:3]:
        weight = "balanced" if name == "Weighted logistic" else None
        pipeline = make_model_pipeline(
            LogisticRegression(class_weight=weight), counts, linear_family=True
        )
        if name == "SMOTE logistic":
            # fit_resample runs on transformed training rows only. Prediction skips it.
            return SamplingPipeline([
                pipeline.steps[0],
                pipeline.steps[1],
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                pipeline.steps[2],
            ])
        return pipeline
    if name == "Weighted forest":
        estimator = RandomForestClassifier(
            n_estimators=160, min_samples_leaf=10, class_weight="balanced",
            n_jobs=2, random_state=RANDOM_STATE,
        )
    elif name == "XGBoost":
        ratio = (y == 0).sum() / (y == 1).sum()
        estimator = XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.06,
            scale_pos_weight=float(ratio), tree_method="hist", n_jobs=2,
            random_state=RANDOM_STATE, eval_metric="logloss",
        )
    else:
        raise ValueError(f"Unknown classifier {name}")
    return make_model_pipeline(estimator, counts)


def scores(model, orders):
    """Return the probability column for the positive class."""
    assert list(model.classes_) == [0, 1]
    prob = model.predict_proba(orders)[:, 1].astype(float)
    assert len(prob) == len(orders) and np.isfinite(prob).all()
    assert ((prob >= 0) & (prob <= 1)).all()
    return prob


def metrics(y, prob, threshold=0.5):
    """Compare library scores with direct calculations from confusion counts."""
    flags = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    library = precision_recall_fscore_support(y, flags, average="binary", zero_division=0)
    np.testing.assert_allclose([precision, recall, f1], library[:3], atol=1e-12, rtol=0)
    cost = 1000 * (FN_COST * fn + FP_COST * fp) / len(y)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=precision, recall=recall, f1=f1, cost=cost)


def compare(orders, y):
    """Reuse identical splits and keep one unseen score per order and candidate."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(orders, y))
    results = []
    predictions = {}
    for name in CANDIDATES:
        print(f"Cross-validating {name}", flush=True)
        oof = np.full(len(y), np.nan)
        rows = []
        for fit_idx, val_idx in folds:
            x_fit, y_fit = orders.iloc[fit_idx], y[fit_idx]
            x_val, y_val = orders.iloc[val_idx], y[val_idx]
            assert np.isnan(oof[val_idx]).all()
            model = candidate(name, x_fit, y_fit).fit(x_fit, y_fit)
            p = scores(model, x_val)
            oof[val_idx] = p
            m = metrics(y_val, p)
            rows.append([m["precision"], m["recall"], m["f1"],
                         average_precision_score(y_val, p), roc_auc_score(y_val, p)])
        assert np.isfinite(oof).all()
        predictions[name] = oof
        means = np.mean(rows, axis=0)
        results.append([name, *means, np.std(rows, axis=0, ddof=0)[3]])
    table = pd.DataFrame(results, columns=[
        "Model", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC", "PR-AUC SD",
    ])
    table = table.sort_values("PR-AUC", ascending=False, kind="stable").reset_index(drop=True)
    best = table.at[0, "Model"]
    print(table.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    return table, best, predictions[best]


def choose_threshold(y, oof):
    """Choose the lowest threshold in a cost tie, favouring recall."""
    sweep = []
    for tick in range(5, 96):
        threshold = tick / 100
        row = metrics(y, oof, threshold)
        sweep.append((threshold, row["fn"], row["fp"], row["cost"]))
    assert len(sweep) == 91
    best = min(sweep, key=lambda row: (row[3], row[0]))
    return best[0], sweep
