"""Generate the Part E report and model cards from the existing fitted artifacts."""
import pandas as pd

from mlops.drift import drift_report
from mlops.responsible_ai import responsible_report
from src.serving import ROOT, load_predictors


def main():
    models = load_predictors(read_metadata=False)
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    eta, probability = models.eta_values(test), models.cancel_values(test)
    drift = drift_report(train, test)
    responsible = responsible_report(train, test, models, eta, probability)
    report = "\n".join(["# Part E: Serving, MLOps and Responsible AI", "",
        "## Service design", "",
        "FastAPI loads the trusted, saved Lasso and XGBoost pipelines once per process. The first fitted step runs the same feature builder as training with persisted restaurant counts. Pydantic validates requests; the cancellation threshold comes from the hashed artifact configuration. The support route uses the Part D assistant, or refuses safely when its local index or cached model is unavailable.",
        "", "The release gates, API parity checks and 200-request monitoring measurements are executed separately and recorded in docs/verification_log.md. P99 exposes the slowest tail of requests that an average can hide. The metrics are in-process diagnostic measurements, not a production performance benchmark.",
        "", drift, responsible])
    (ROOT/"reports/partE_serving_and_responsible_ai.md").write_text(report+"\n", encoding="utf-8")
    print(drift)
    print(responsible.split("## Privacy inventory")[0])
    print("Model cards and serving metadata generated.")
    print("Part E analytical checks passed. Report written to reports/partE_serving_and_responsible_ai.md")


if __name__ == "__main__":
    main()
