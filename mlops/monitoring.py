"""In-process counters, rolling gauge, latency samples and privacy-minimal JSONL."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock

import numpy as np

LOG_PATH = Path("logs/predictions.jsonl")


class Monitor:
    def __init__(self, path=LOG_PATH):
        self.path = Path(path)
        self.lock = Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self.cancel_flags = deque(maxlen=100)
        self.latencies = deque(maxlen=10_000)

    def record(self, *, endpoint, version, prediction, confidence, latency_ms, error=False):
        # Construct a closed schema from service-calculated values only.
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 6),
            "error": bool(error),
        }
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            self.total_errors += int(error)
            self.total_predictions += int(not error)
            if endpoint == "/predict/cancel-risk" and not error:
                self.cancel_flags.append(int(prediction["flag"]))
            self.latencies.append(float(latency_ms))

    def snapshot(self):
        with self.lock:
            values = np.percentile(self.latencies, [50, 95, 99]) if self.latencies else [0.0] * 3
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "last_100_cancel_flag_share": sum(self.cancel_flags) / len(self.cancel_flags) if self.cancel_flags else 0.0,
                "latency_samples": len(self.latencies),
                "p50_ms": float(values[0]), "p95_ms": float(values[1]), "p99_ms": float(values[2]),
            }
