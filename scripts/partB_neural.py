"""Compare the cancellation pipeline and its PyTorch challenger."""

import hashlib
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from src.cancel_models import INPUTS, choose_threshold, metrics, scores
from src.features import RANDOM_STATE, build_features
from src.neural import dense_inputs, fit_challenger, predict_logits
from src.neural_report import write_report


def load_classifier():
    # Only use a trusted local artifact. This check detects mismatched files.
    path = Path("models/cancel_pipeline.joblib")
    metadata = json.loads(Path("models/cancel_threshold.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["model_sha256"]:
        raise ValueError("The classifier and threshold file belong to different runs.")
    assert metadata["comparison"] == ">=" and metadata["positive_class"] == 1
    classifier = joblib.load(path)
    assert classifier.steps[0][1].func is build_features
    assert 0.05 <= metadata["threshold"] <= 0.95
    return classifier, metadata


def main():
    print("Part B: Neural Network Challenger")
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(f"PyTorch {torch.__version__} | CPU | Seed {RANDOM_STATE}")
    classifier, metadata = load_classifier()
    transformer = classifier[:2]
    train = pd.read_csv("data/train.csv")
    assert train.order_id.is_unique and set(train.cancelled) == {0, 1}
    fit, val = train_test_split(
        train, test_size=0.20, stratify=train.cancelled, random_state=RANDOM_STATE
    )
    assert not fit.order_id.isin(val.order_id).any()
    print(f"Training pool {len(train):,} | Fit {len(fit):,} | Validation {len(val):,}")
    y_val = val.cancelled.to_numpy()
    network, val_scores, run = fit_challenger(
        dense_inputs(transformer, fit), fit.cancelled.to_numpy(),
        dense_inputs(transformer, val), y_val,
    )
    threshold, sweep = choose_threshold(y_val, val_scores)
    assert len(sweep) == 91
    run["val_cost"] = metrics(y_val, val_scores, threshold)["cost"]
    run["val_size"] = len(val)
    print(f"Neural threshold {threshold:.2f} from {len(sweep)} validation thresholds "
          f"| INR {run['val_cost']:,.2f} per 1,000")

    # Both models and both operating points are fixed before reading test labels.
    test = pd.read_csv("data/test.csv")
    assert test.order_id.is_unique and not test.order_id.isin(train.order_id).any()
    actual = test.cancelled.to_numpy()
    assert set(actual) == {0, 1}
    net_scores = torch.sigmoid(predict_logits(network, dense_inputs(transformer, test))).numpy()
    rows = []
    for name, cutoff, p in [
        (metadata["model"], metadata["threshold"], scores(classifier, test[INPUTS])),
        ("Neural network", threshold, net_scores),
    ]:
        row = metrics(actual, p, cutoff)
        row.update(name=name, threshold=cutoff, ap=average_precision_score(actual, p))
        assert sum(row[key] for key in ("tn", "fp", "fn", "tp")) == len(test)
        rows.append(row)
    write_report(run, rows, len(test))


if __name__ == "__main__":
    main()
