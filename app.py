"""Serve the SentinelNet workbench and its stateless inference API."""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, IPvAnyAddress, model_validator
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
FEATURE_NAMES = ("duration", "src_bytes", "dst_bytes")
FEATURE_LIMITS = (100_000, 1_000_000_000, 1_000_000_000)
PREDICTION_PATHS = {"/predict", "/predict/batch"}
MAX_PAYLOAD_BYTES = 128 * 1024


class PacketInput(BaseModel):
    """Aggregated HTTP connection features in seconds and bytes."""

    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")

    duration: float = Field(description="Connection duration in seconds")
    src_bytes: float = Field(description="Bytes sent by the source")
    dst_bytes: float = Field(description="Bytes returned by the destination")
    source_ip: IPvAnyAddress | None = Field(default=None, description="Optional source address, echoed to the caller")
    profile: str = Field(default="Manual entry", min_length=1, max_length=64)
    log_scaled: bool = Field(default=False, description="Features already transformed as ln(x + 0.1)")

    @model_validator(mode="after")
    def validate_feature_ranges(self) -> PacketInput:
        tolerance = 0.00005 if self.log_scaled else 0
        for feature, limit in zip(FEATURE_NAMES, FEATURE_LIMITS):
            low, high = (math.log(0.1), math.log(limit + 0.1)) if self.log_scaled else (0, limit)
            if not low - tolerance <= getattr(self, feature) <= high + tolerance:
                raise ValueError(f"{feature} is outside its supported range ({low:g} to {high:g})")
        return self


class BatchPacketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    packets: list[PacketInput] = Field(min_length=1, max_length=250)


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    is_intrusion: bool
    attack_probability: float
    normal_probability: float
    confidence: float
    severity: str
    reason: str
    inference_latency_ms: float
    model_version: str
    timestamp_utc: str
    source_ip: str | None
    profile: str
    features: dict[str, float]
    log_scaled: bool


class BatchPrediction(BaseModel):
    count: int
    intrusions_detected: int
    normal_packets: int
    results: list[PredictionResponse]


class ModelService:
    def __init__(self) -> None:
        model_path = BASE_DIR / "nids_model.joblib"
        metrics_path = BASE_DIR / "metrics.json"
        if not model_path.is_file() or not metrics_path.is_file():
            raise RuntimeError("Model artifacts are missing. Run train.py to generate them.")
        self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.version = self.metrics["model_version"]
        if self.metrics["scikit_learn_version"] != sklearn.__version__:
            raise RuntimeError("Install the scikit-learn version recorded in metrics.json.")
        artifact = model_path.read_bytes()
        if hashlib.sha256(artifact).hexdigest() != self.metrics["model_sha256"]:
            raise RuntimeError("Model and metrics artifacts do not match.")
        self.pipeline = joblib.load(io.BytesIO(artifact))
        if tuple(self.pipeline.classes_) != (0, 1) or self.pipeline.n_features_in_ != len(FEATURE_NAMES):
            raise RuntimeError("Model artifact has incompatible inputs or classes.")
        self.pipeline.named_steps["classifier"].n_jobs = 1
        self.pipeline.predict_proba(np.log([[0.1, 240.1, 1800.1]]))

    def predict(self, packets: list[PacketInput]) -> BatchPrediction:
        features = [{name: getattr(packet, name) for name in FEATURE_NAMES} for packet in packets]
        matrix = np.array([list(record.values()) for record in features])
        unscaled = np.array([not packet.log_scaled for packet in packets])
        matrix[unscaled] = np.log(matrix[unscaled] + 0.1)
        start = time.perf_counter()
        probabilities = self.pipeline.predict_proba(matrix)
        per_record_ms = round((time.perf_counter() - start) * 1000 / len(packets), 3)
        timestamp = datetime.now(timezone.utc).isoformat()
        results = []
        for packet, record, (normal_score, attack_score) in zip(packets, features, probabilities):
            flagged = attack_score >= 0.5
            severity = "LOW"
            if flagged:
                severity = "MEDIUM"
            if attack_score >= 0.65:
                severity = "HIGH"
            if attack_score >= 0.85:
                severity = "CRITICAL"
            results.append(PredictionResponse(
                prediction=int(flagged),
                label="Intrusion Attack" if flagged else "Normal Traffic",
                is_intrusion=bool(flagged),
                attack_probability=round(float(attack_score), 4),
                normal_probability=round(float(normal_score), 4),
                confidence=round(float(max(normal_score, attack_score)), 4),
                severity=severity,
                reason="Forest score meets the 0.50 review threshold." if flagged else "Forest score is below the 0.50 review threshold.",
                inference_latency_ms=per_record_ms,
                model_version=self.version,
                timestamp_utc=timestamp,
                source_ip=str(packet.source_ip) if packet.source_ip is not None else None,
                profile=packet.profile,
                features=record,
                log_scaled=packet.log_scaled,
            ))
        flagged_count = sum(result.is_intrusion for result in results)
        return BatchPrediction(
            count=len(results), intrusions_detected=flagged_count,
            normal_packets=len(results) - flagged_count, results=results,
        )


class RequestPolicy:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope["path"].rstrip("/") or "/"

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                if path not in ("/docs", "/redoc"):
                    headers["Content-Security-Policy"] = (
                        "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
                    )
                if path in PREDICTION_PATHS:
                    headers["Cache-Control"] = "no-store"
            await send(message)

        if scope["method"] != "POST" or path not in PREDICTION_PATHS:
            await self.app(scope, receive, send_with_headers)
            return

        content_type = Headers(scope=scope).get("content-type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            await JSONResponse({"detail": "Send application/json."}, status_code=415)(scope, receive, send_with_headers)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_PAYLOAD_BYTES:
                await JSONResponse({"detail": "Request body exceeds 128 KiB."}, status_code=413)(
                    scope, receive, send_with_headers,
                )
                return
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        request_body = bytes(body)

        async def receive_body() -> Message:
            return {"type": "http.request", "body": request_body, "more_body": False}

        await self.app(scope, receive_body, send_with_headers)


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.model = ModelService()
    yield


app = FastAPI(
    title="SentinelNet Inference API",
    description="Classify aggregate HTTP connection telemetry with a bundled KDD Cup 99 benchmark model. Submitted records are processed in memory.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(RequestPolicy)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(RequestValidationError)
async def validation_error(_request: Request, error: RequestValidationError) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": [{"loc": item["loc"], "msg": item["msg"], "type": item["type"]} for item in error.errors()]},
    )


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health(request: Request) -> dict:
    model = request.app.state.model
    return {
        "status": "online",
        "model_version": model.version,
        "algorithm": model.metrics["algorithm"],
        "dataset": model.metrics["dataset"],
    }


@app.get("/metrics")
def metrics(request: Request) -> dict:
    """Return offline benchmark results."""
    return request.app.state.model.metrics


@app.post("/predict", response_model=PredictionResponse)
def predict(packet: PacketInput, request: Request) -> PredictionResponse:
    return request.app.state.model.predict([packet]).results[0]


@app.post("/predict/batch", response_model=BatchPrediction)
def predict_batch(payload: BatchPacketInput, request: Request) -> BatchPrediction:
    return request.app.state.model.predict(payload.packets)
