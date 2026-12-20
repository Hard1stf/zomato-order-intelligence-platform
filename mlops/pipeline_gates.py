"""Release checks on the fixed training and test snapshots. Nonzero means do not release."""
import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import FEATURE_COLUMNS
from src.serving import load_predictors, ROOT

EXPECTED_FEATURE_COUNT = 20


@dataclass
class Gate:
    name: str
    checks: list

    @property
    def passed(self):
        return all(ok for ok, _ in self.checks)

    def print(self):
        print(f"{self.name}: {'PASS' if self.passed else 'FAIL'}")
        for ok, reason in self.checks:
            print(f"  {'PASS' if ok else 'FAIL'} | {reason}")


def data_gate(train, models, minority_min=0.05):
    target = train["cancelled"]
    checks = [(not bool(target.isna().any()) and set(target) == {0, 1},
               f"Target values {sorted(target.dropna().unique())}; required both zero and one")]
    share = float(target.value_counts(normalize=True).min())
    checks.append((share >= minority_min, f"Minority share {share:.6f}; minimum {minority_min:.6f}"))
    for name, pipeline in (("ETA", models.eta), ("Cancel", models.cancel)):
        features = pipeline.steps[0][1].transform(train)
        after = np.asarray(pipeline.steps[1][1].transform(features))
        constant_names = features.columns[features.nunique(dropna=True) <= 1].tolist()
        constant_encoded = np.where(np.ptp(after, axis=0) == 0)[0].tolist()
        checks.extend([
            (features.shape[1] == EXPECTED_FEATURE_COUNT and list(features.columns) == FEATURE_COLUMNS,
             f"{name} engineered features: {features.shape[1]}, expected {EXPECTED_FEATURE_COUNT}; order checked"),
            (bool(np.isfinite(after).all()), f"{name} non-finite cells after imputation: {int((~np.isfinite(after)).sum())}"),
            (not constant_names and not constant_encoded,
             f"{name} constant features: {constant_names}; constant encoded indices: {constant_encoded}"),
        ])
    return Gate("DATA QUALITY", checks)


def model_gate(train, test, eta, probability):
    baseline = root_mean_squared_error(test["delivery_time_min"],
                                       np.full(len(test), train["delivery_time_min"].mean()))
    rmse = root_mean_squared_error(test["delivery_time_min"], eta)
    gain = 1 - rmse / baseline
    finite = bool(np.isfinite(probability).all() and np.isfinite(eta).all())
    ap = average_precision_score(test["cancelled"], probability) if finite else float("nan")
    positive = float(test["cancelled"].mean())
    return Gate("MODEL", [
        (gain >= .30, f"ETA RMSE {rmse:.6f}, baseline {baseline:.6f}, reduction {gain:.2%}; minimum 30%"),
        (ap >= 2 * positive, f"Cancellation AP {ap:.6f}, 2x positive rate {2*positive:.6f}"),
        (finite and bool(((0 <= probability) & (probability <= 1)).all()), "Predictions finite; cancellation scores in [0, 1]"),
    ])


def output_gate(eta, flags):
    return Gate("OUTPUT", [
        (set(flags).issubset({0, 1}), f"Cancellation labels {sorted(set(flags))}"),
        (bool(np.isfinite(eta).all() and (eta > 0).all()), f"Minimum ETA {float(np.min(eta)):.6f} minutes"),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fail-demo", action="store_true")
    parser.add_argument("--minority-min", type=float, default=.05)
    args = parser.parse_args()
    if not 0 < args.minority_min <= .5:
        parser.error("--minority-min must be in (0, .5]")
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    models = load_predictors()
    if args.fail_demo:
        train = train.copy()
        train["items"] = 1
        print("Deliberate failure: copy of training frame with items set to 1; original CSV unchanged.")
    eta = models.eta_values(test)
    probability = models.cancel_values(test)
    gates = [data_gate(train, models, args.minority_min), model_gate(train, test, eta, probability),
             output_gate(eta, models.flags(probability))]
    for gate in gates:
        gate.print()
    print("Release gates:", "PASSED" if all(g.passed for g in gates) else "FAILED")
    print("The minority-share minimum is configurable because naturally rare outcomes can need a lower documented threshold.")
    raise SystemExit(0 if all(g.passed for g in gates) else 1)


if __name__ == "__main__":
    main()
