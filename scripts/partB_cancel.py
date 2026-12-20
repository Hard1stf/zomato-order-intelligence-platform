"""Run Part B cancellation-risk classification from the project root."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import cancel_report as report
from src.cancel_models import INPUTS, candidate, choose_threshold, compare, scores
from src.features import build_features


def save_model(pipeline, name, threshold, xt, expected):
    path = Path("models/cancel_pipeline.joblib")
    path.parent.mkdir(exist_ok=True)
    threshold_path = path.with_name("cancel_threshold.json")
    joblib.dump(pipeline, path, compress=3)
    size = path.stat().st_size
    assert size < 25_000_000
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = {
        "model": name, "threshold": threshold, "comparison": ">=",
        "positive_class": 1, "selection": "minimum training out-of-fold cost",
        "model_sha256": digest,
    }
    threshold_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    # Reload only the file written locally above.
    loaded = joblib.load(path)
    assert loaded.steps[0][1].func is build_features
    restored = scores(loaded, xt)
    np.testing.assert_allclose(restored, expected, atol=1e-8, rtol=0)
    saved_threshold = json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"]
    np.testing.assert_array_equal(restored >= saved_threshold, expected >= threshold)
    print(f"Pipeline {size:,} bytes | SHA-256 {digest}")
    print(f"Reloaded probabilities and flags match for {len(xt):,} orders. PASSED")
    return [
        "## Saved classifier",
        f"The pipeline starts with build_features and stores the restaurant frequencies of "
        f"the full training partition. Its size is {size:,} bytes, below 25 MB. "
        f"Reloaded probabilities and flags agreed across {len(xt):,} test orders.",
        f"- Pipeline `{path.as_posix()}`\n- Threshold `{threshold_path.as_posix()}`\n- SHA-256 `{digest}`",
        "Only load trusted model files. Deserialization can execute arbitrary code.",
    ]


def main():
    print("Part B: Cancellation-Risk Classification")
    train = pd.read_csv("data/train.csv")
    x, y = train[INPUTS], train.cancelled.to_numpy()
    assert train.order_id.is_unique and set(y) == {0, 1}
    print(f"Training counts [completed, cancelled] {np.bincount(y).tolist()}")
    cv, best, oof = compare(x, y)
    threshold, sweep = choose_threshold(y, oof)
    print(f"Selected {best} | OOF threshold {threshold:.2f} | {len(sweep)} thresholds")
    pipeline = candidate(best, x, y).fit(x, y)
    diagnostic = pipeline if best == "XGBoost" else candidate("XGBoost", x, y).fit(x, y)

    # All training choices are fixed before any test observations are read.
    test = pd.read_csv("data/test.csv")
    assert test.order_id.is_unique and not test.order_id.isin(train.order_id).any()
    xt, actual = test[INPUTS], test.cancelled.to_numpy()
    assert set(actual) == {0, 1}
    print(f"Test counts [completed, cancelled] {np.bincount(actual).tolist()}")
    prob = scores(pipeline, xt)
    lines = ["# Part B: Cancellation-Risk Classification"]
    lines.extend(report.baselines(train, test, y, actual))
    lines.extend(report.logistic_checks(train, test, y, actual))
    lines.extend(report.comparison(cv))
    lines.extend(report.tree_audit(x, xt, y, actual))
    lines.extend(report.operating_cost(best, threshold, sweep, prob, actual))
    lines.extend(report.explain(diagnostic, test))
    lines.extend(save_model(pipeline, best, threshold, xt, prob))
    path = Path("reports/partB_cancel_risk.md")
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    print(f"Cancellation-risk checks passed. Report written to {path.as_posix()}")


if __name__ == "__main__":
    main()
