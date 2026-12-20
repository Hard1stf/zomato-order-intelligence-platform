"""FastAPI service; one startup load per worker, identical fitted feature path."""
from contextlib import asynccontextmanager
import logging
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
import pandas as pd

from app.schemas import OrderRequest, SupportRequest
from app.support import REFUSAL, load_assistant
from guardrails.input_guard import BLOCKED, SUPPORTIVE, content_action, security_check
from guardrails.output_guard import sanitize
from mlops.monitoring import Monitor, LOG_PATH
from src.features import FEATURE_COLUMNS
from src.serving import RAW_INPUTS, load_predictors

LOGGER = logging.getLogger(__name__)
PREDICT_ENDPOINTS = {"/predict/eta", "/predict/cancel-risk"}


def unavailable_support(question):
    decisions = security_check(question)
    decisions["content"] = content_action(question)
    decisions["threshold"] = "not_checked"
    decisions["dense_similarity"] = None
    decisions["index"] = "unavailable"
    text = SUPPORTIVE if decisions["content"] == "support" else BLOCKED if decisions["content"] == "block" else REFUSAL
    clean = sanitize(text)
    decisions["output_modified"] = clean != text
    return {"answer": clean, "refused": True, "sources": [], "guardrails": decisions}


def request_frame(body):
    # CSV parsing represents missing numeric values as NaN, not Python None.
    # Match that representation before invoking the unchanged trained pipeline.
    frame = pd.DataFrame([body.model_dump()])
    for name in ("distance_km", "prep_time_min", "rider_load"):
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype(float)
    return frame


def create_app(log_path=LOG_PATH):
    @asynccontextmanager
    async def lifespan(application):
        application.state.predictors = load_predictors()
        application.state.monitor = Monitor(log_path)
        try:
            application.state.assistant = load_assistant()
        except Exception:
            # Missing local index/cache must not cause an unsupported answer.
            LOGGER.warning("Support index or cached models unavailable; support will refuse.")
            application.state.assistant = None
        try:
            yield
        finally:
            assistant = application.state.assistant
            if assistant is not None:
                assistant.index.client.close()

    application = FastAPI(title="Zomato Order Intelligence Platform", lifespan=lifespan)

    @application.middleware("http")
    async def prediction_logging(request: Request, call_next):
        endpoint = request.url.path
        if request.method != "POST" or endpoint not in PREDICT_ENDPOINTS:
            return await call_next(request)
        start = perf_counter()
        models = application.state.predictors
        version = models.eta_version if endpoint == "/predict/eta" else models.cancel_version
        response = await call_next(request)
        output = getattr(request.state, "logged_prediction", None)
        confidence = getattr(request.state, "logged_confidence", None)
        application.state.monitor.record(
            endpoint=endpoint, version=version, prediction=output,
            confidence=confidence, latency_ms=(perf_counter() - start) * 1000,
            error=response.status_code >= 400,
        )
        return response

    @application.get("/")
    def root():
        return {"message": "Welcome to the Zomato Order Intelligence Platform (synthetic demonstration)"}

    @application.get("/health")
    def health():
        return {"status": "ok"}

    @application.get("/info")
    def info():
        models = application.state.predictors
        return {
            "eta": {"name": type(models.eta.steps[-1][1]).__name__, "version": models.eta_version,
                    "features": FEATURE_COLUMNS},
            "cancel": {"name": type(models.cancel.steps[-1][1]).__name__, "version": models.cancel_version,
                       "features": FEATURE_COLUMNS, "threshold": models.threshold},
            "raw_inputs": RAW_INPUTS, "support_available": application.state.assistant is not None,
            "confidence_definition": {"eta": "offline model quality proxy, not a per-order interval",
                                      "cancel": "uncalibrated score for the flagged or unflagged decision"},
        }

    @application.post("/predict/eta")
    def predict_eta(body: OrderRequest, request: Request):
        models = application.state.predictors
        try:
            eta = float(models.eta_values(request_frame(body))[0])
            if eta <= 0:
                raise ValueError("Non-positive ETA")
        except Exception:
            raise HTTPException(status_code=503, detail="ETA prediction unavailable") from None
        request.state.logged_prediction = {"eta_minutes": eta}
        request.state.logged_confidence = models.eta_confidence
        return {"eta_minutes": eta, "model_version": models.eta_version}

    @application.post("/predict/cancel-risk")
    def predict_cancel(body: OrderRequest, request: Request):
        models = application.state.predictors
        try:
            probability = float(models.cancel_values(request_frame(body))[0])
            flag = int(models.flags([probability])[0])
        except Exception:
            raise HTTPException(status_code=503, detail="Cancellation prediction unavailable") from None
        request.state.logged_prediction = {"cancel_probability": probability, "flag": flag}
        request.state.logged_confidence = probability if flag else 1 - probability
        return {"cancel_probability": probability, "flag": flag, "threshold": models.threshold,
                "model_version": models.cancel_version}

    @application.post("/support/ask")
    def support(body: SupportRequest):
        assistant = application.state.assistant
        if assistant is None:
            return unavailable_support(body.question)
        try:
            return assistant.answer(body.question)
        except Exception:
            return unavailable_support(body.question)

    @application.get("/metrics")
    def metrics():
        return application.state.monitor.snapshot()

    return application


app = create_app()
