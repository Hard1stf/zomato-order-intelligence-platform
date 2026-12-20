"""Load the trusted, committed predictive artifacts and reuse their fitted pipelines."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from src.features import FEATURE_COLUMNS, build_features

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
ETA_FILE = MODELS / "eta_pipeline.joblib"
CANCEL_FILE = MODELS / "cancel_pipeline.joblib"
THRESHOLD_FILE = MODELS / "cancel_threshold.json"
SERVING_META = MODELS / "serving_metadata.json"
RAW_INPUTS = [
    "restaurant_id", "order_ts", "city", "items", "order_value_inr",
    "distance_km", "prep_time_min", "rider_load", "weather", "payment_mode", "promo_used",
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Predictors:
    eta: object
    cancel: object
    threshold: float
    eta_version: str
    cancel_version: str
    eta_confidence: float | None

    def eta_values(self, frame):
        values = np.asarray(self.eta.predict(frame), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite ETA")
        return values

    def cancel_values(self, frame):
        # Use the class position, rather than assuming an arbitrary column order.
        index = list(self.cancel.classes_).index(1)
        values = np.asarray(self.cancel.predict_proba(frame)[:, index], dtype=float)
        if not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
            raise ValueError("Invalid cancellation score")
        return values

    def flags(self, probabilities):
        return (np.asarray(probabilities) >= self.threshold).astype(int)


def load_predictors(read_metadata=True):
    """Only deserialize trusted repository artifacts; never accept user-supplied models."""
    eta = joblib.load(ETA_FILE)
    cancel = joblib.load(CANCEL_FILE)
    for pipeline in (eta, cancel):
        if pipeline.steps[0][0] != "features" or pipeline.steps[0][1].func is not build_features:
            raise ValueError("Pipeline must start with shared build_features")
        if "freq_counts" not in pipeline.steps[0][1].kw_args:
            raise ValueError("Missing fitted training frequencies")
    info = json.loads(THRESHOLD_FILE.read_text(encoding="utf-8"))
    eta_hash, cancel_hash = sha256(ETA_FILE), sha256(CANCEL_FILE)
    if info["model_sha256"] != cancel_hash:
        raise ValueError("Threshold does not belong to saved cancellation artifact")
    threshold = float(info["threshold"])
    if info["comparison"] != ">=" or info["positive_class"] != 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold configuration")
    confidence = None
    if read_metadata and SERVING_META.exists():
        meta = json.loads(SERVING_META.read_text(encoding="utf-8"))
        if meta["eta_sha256"] != eta_hash or meta["cancel_sha256"] != cancel_hash:
            raise ValueError("Serving metadata does not match model artifacts")
        confidence = float(meta["eta_model_quality_proxy"])
    return Predictors(eta, cancel, threshold, eta_hash[:12], cancel_hash[:12], confidence)


def order_payload(row):
    """Convert one complete CSV row into the public API's JSON-safe field types."""
    result = {name: row[name] for name in RAW_INPUTS}
    for name in ("restaurant_id", "items", "promo_used"):
        result[name] = int(result[name])
    for name in ("order_value_inr", "distance_km", "prep_time_min", "rider_load"):
        result[name] = float(result[name])
    for name in ("order_ts", "city", "weather", "payment_mode"):
        result[name] = str(result[name])
    return result
