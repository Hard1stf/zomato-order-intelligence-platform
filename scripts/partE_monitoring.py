"""Measure a fresh 200-request in-process run and print real privacy-minimal logs."""
import json

from fastapi.testclient import TestClient
import pandas as pd

from app.main import app
from mlops.monitoring import LOG_PATH
from src.serving import ROOT, RAW_INPUTS, order_payload


def main():
    rows = pd.read_csv(ROOT / "data/test.csv").dropna(subset=RAW_INPUTS).head(200)
    assert len(rows) == 200
    offset = LOG_PATH.stat().st_size if LOG_PATH.exists() else 0
    flags = []
    with TestClient(app) as client:
        for index, (_, row) in enumerate(rows.iterrows()):
            route = "/predict/eta" if index % 2 == 0 else "/predict/cancel-risk"
            response = client.post(route, json=order_payload(row))
            assert response.status_code == 200
            if index % 2:
                flags.append(response.json()["flag"])
        metrics = client.get("/metrics").json()
    assert metrics["total_predictions"] == 200 and metrics["total_errors"] == 0
    assert metrics["latency_samples"] == 200
    assert metrics["last_100_cancel_flag_share"] == sum(flags)/len(flags)
    with LOG_PATH.open("rb") as stream:
        stream.seek(offset)
        records = stream.read().decode("utf-8").splitlines()
    assert len(records) == 200, 'Run monitoring without another process writing to predictions.jsonl'
    for record in records:
        data = json.loads(record)
        assert set(data) == {"timestamp","model_version","endpoint","prediction","confidence","latency_ms","error"}
        fields = {"eta_minutes"} if data["endpoint"] == "/predict/eta" else {"cancel_probability","flag"}
        assert set(data["prediction"]) == fields and 0 <= data["confidence"] <= 1
    print("200 simulated prediction requests: 100 ETA and 100 cancellation.")
    print(f"Successful predictions: {metrics['total_predictions']} | Errors: {metrics['total_errors']} | Last 100 cancellation flag share: {metrics['last_100_cancel_flag_share']:.2%}")
    print("| Latency percentile | Milliseconds |\n|---|---:|")
    for key in ("p50", "p95", "p99"):
        print(f"| {key.upper()} | {metrics[key+'_ms']:.6f} |")
    print("P99 exposes slow tail requests that the average can conceal.")
    print("20 sample JSONL records (of 200; no raw payload or identifiers):")
    print("\n".join(records[:20]))
    print("All monitoring checks passed.")


if __name__ == "__main__":
    main()
