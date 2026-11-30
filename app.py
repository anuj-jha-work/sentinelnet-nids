"""
FastAPI REST API and SOC Telemetry Server for SentinelNet AI NIDS.

Serves the interactive SOC Dashboard at GET /, exposes health and model
evaluation telemetry at GET /health and GET /metrics, and provides low-latency
network intrusion inference at POST /predict and POST /predict/batch.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from train import METRICS_PATH, MODEL_PATH, train_and_evaluate

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_VERSION = os.environ.get("MODEL_VERSION", "RF-v1.0")
GITHUB_URL = os.environ.get("GITHUB_REPO_URL", "https://github.com/anuj-jha-work/sentinelnet-nids")


class PacketInput(BaseModel):
    """Single HTTP connection telemetry record for real-time intrusion detection."""

    duration: float = Field(
        ...,
        ge=0.0,
        le=100_000.0,
        description="Connection duration in seconds",
        examples=[0.0],
    )
    src_bytes: float = Field(
        ...,
        ge=0.0,
        le=1_000_000_000.0,
        description="Bytes transferred from source to destination",
        examples=[240.0],
    )
    dst_bytes: float = Field(
        ...,
        ge=0.0,
        le=1_000_000_000.0,
        description="Bytes transferred from destination to source",
        examples=[1800.0],
    )
    source_ip: str = Field(
        default="10.24.8.14",
        max_length=64,
        description="Optional source IP address for SOC audit logging",
    )
    profile: str = Field(
        default="Manual Probe",
        max_length=64,
        description="Optional traffic profile label",
    )
    log_scaled: bool = Field(
        default=False,
        description="Set true only if values are already ln(x + 0.1) transformed",
    )


class BatchPacketInput(BaseModel):
    """Batch packet telemetry request for bulk SOC inspection."""

    packets: list[PacketInput] = Field(..., min_length=1, max_length=250)


class PredictionResponse(BaseModel):
    """Intrusion detection verdict and inference telemetry."""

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
    source_ip: str
    profile: str
    features: dict[str, float]


class TelemetryStore:
    """Thread-safe runtime telemetry store for packet counters, latency, and audit events."""

    def __init__(self, max_latency_samples: int = 500, max_events: int = 50) -> None:
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.total_scanned_packets = 0
        self.total_intrusions_detected = 0
        self.total_normal_packets = 0
        self._latencies_ms: deque[float] = deque(maxlen=max_latency_samples)
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self.baseline_latency_ms = 1.5

    def record(self, result: dict[str, Any]) -> None:
        with self._lock:
            self.total_scanned_packets += 1
            if result["is_intrusion"]:
                self.total_intrusions_detected += 1
            else:
                self.total_normal_packets += 1
            self._latencies_ms.append(result["inference_latency_ms"])
            self._events.appendleft(result)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            avg_latency = (
                sum(self._latencies_ms) / len(self._latencies_ms)
                if self._latencies_ms
                else self.baseline_latency_ms
            )
            return {
                "uptime_seconds": round(time.monotonic() - self.started_at, 1),
                "total_scanned_packets": self.total_scanned_packets,
                "total_intrusions_detected": self.total_intrusions_detected,
                "total_normal_packets": self.total_normal_packets,
                "avg_inference_latency_ms": round(avg_latency, 3),
                "recent_events": list(self._events),
            }


class ModelService:
    """Manages loading, warming up, and executing the trained NIDS sklearn pipeline."""

    def __init__(self) -> None:
        self.pipeline: Any = None
        self.metrics_data: dict[str, Any] = {}
        self.telemetry = TelemetryStore()
        self._predict_lock = threading.Lock()

    def load(self) -> None:
        """Load serialized model and metrics, training automatically if missing."""
        if not MODEL_PATH.exists() or not METRICS_PATH.exists():
            train_and_evaluate(model_path=MODEL_PATH, metrics_path=METRICS_PATH)

        self.pipeline = joblib.load(MODEL_PATH)
        # Single-threaded prediction avoids joblib worker-pool dispatch overhead on 1-row requests.
        if hasattr(self.pipeline, "named_steps") and "classifier" in self.pipeline.named_steps:
            self.pipeline.named_steps["classifier"].n_jobs = 1

        self.metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        self.telemetry.baseline_latency_ms = self._benchmark_warmup()

    def _benchmark_warmup(self) -> float:
        sample = np.log(np.array([[0.0, 240.0, 1800.0]], dtype=float) + 0.1)
        with joblib.parallel_backend("sequential"):
            self.pipeline.predict_proba(sample)
            start = time.perf_counter()
            for _ in range(10):
                self.pipeline.predict_proba(sample)
            elapsed_ms = ((time.perf_counter() - start) / 10.0) * 1000.0
        return round(elapsed_ms, 3)

    @staticmethod
    def _to_model_matrix(packets: list[PacketInput]) -> np.ndarray:
        raw = np.array(
            [[p.duration, p.src_bytes, p.dst_bytes] for p in packets],
            dtype=float,
        )
        # sklearn's fetch_kddcup99(subset="http") applies ln(x + 0.1) to duration, src_bytes, dst_bytes.
        needs_transform = np.array([not p.log_scaled for p in packets], dtype=bool)
        if np.any(needs_transform):
            raw[needs_transform] = np.log(raw[needs_transform] + 0.1)
        return raw

    @staticmethod
    def _classify_severity(attack_prob: float) -> str:
        if attack_prob >= 0.85:
            return "CRITICAL"
        if attack_prob >= 0.65:
            return "HIGH"
        if attack_prob >= 0.45:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _explain_packet(packet: PacketInput, is_intrusion: bool) -> str:
        if not is_intrusion:
            return "Connection duration and payload byte ratio match normal HTTP traffic baseline."
        if packet.src_bytes >= 10_000 and packet.src_bytes > packet.dst_bytes * 2:
            return "Abnormal outbound source byte spike indicative of HTTP flood / DoS burst."
        if packet.src_bytes >= 10_000:
            return "Elevated source payload volume matching high-rate intrusion signature."
        if packet.duration >= 5.0 and (packet.src_bytes == 0 or packet.dst_bytes == 0):
            return "Prolonged half-open or zero-payload connection resembling scan/probe behavior."
        return "Anomalous duration-to-byte distribution flagged by Random Forest ensemble."

    def predict_batch(self, packets: list[PacketInput]) -> list[dict[str, Any]]:
        if self.pipeline is None:
            raise HTTPException(status_code=503, detail="NIDS model is not loaded")

        X_input = self._to_model_matrix(packets)

        with self._predict_lock:
            start = time.perf_counter()
            with joblib.parallel_backend("sequential"):
                probabilities = self.pipeline.predict_proba(X_input)
            total_ms = (time.perf_counter() - start) * 1000.0

        per_packet_ms = round(total_ms / len(packets), 3)
        now_utc = datetime.now(timezone.utc).isoformat()
        version = self.metrics_data.get("model_version", MODEL_VERSION)

        results: list[dict[str, Any]] = []
        for packet, probs in zip(packets, probabilities):
            normal_prob = float(probs[0])
            attack_prob = float(probs[1])
            prediction = 1 if attack_prob >= 0.5 else 0
            is_intrusion = prediction == 1
            result = {
                "prediction": prediction,
                "label": "Intrusion Attack" if is_intrusion else "Normal Traffic",
                "is_intrusion": is_intrusion,
                "attack_probability": round(attack_prob, 4),
                "normal_probability": round(normal_prob, 4),
                "confidence": round(max(normal_prob, attack_prob), 4),
                "severity": self._classify_severity(attack_prob),
                "reason": self._explain_packet(packet, is_intrusion),
                "inference_latency_ms": per_packet_ms,
                "model_version": version,
                "timestamp_utc": now_utc,
                "source_ip": packet.source_ip,
                "profile": packet.profile,
                "features": {
                    "duration": packet.duration,
                    "src_bytes": packet.src_bytes,
                    "dst_bytes": packet.dst_bytes,
                },
            }
            self.telemetry.record(result)
            results.append(result)

        return results


service = ModelService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.load()
    yield


app = FastAPI(
    title="SentinelNet AI — Network Intrusion Detection API",
    description=(
        "Real-time AI Network Intrusion Detection System powered by Scikit-Learn "
        "(StandardScaler + RandomForestClassifier) trained on KDD Cup 99 HTTP traffic telemetry."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard UI not found")
    return FileResponse(index_file)


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return live model status, evaluation KPIs, and runtime packet counters."""
    if service.pipeline is None:
        raise HTTPException(status_code=503, detail="Model initializing")

    snap = service.telemetry.snapshot()
    eval_metrics = service.metrics_data.get("metrics", {})
    version = service.metrics_data.get("model_version", MODEL_VERSION)

    return {
        "status": "online",
        "badge": f"MODEL ONLINE • {version}",
        "model_version": version,
        "algorithm": service.metrics_data.get("algorithm", "RandomForestClassifier"),
        "dataset": service.metrics_data.get("dataset", "KDD Cup 99 (http)"),
        "github_url": GITHUB_URL,
        "uptime_seconds": snap["uptime_seconds"],
        "metrics": {
            "accuracy": eval_metrics.get("accuracy", 0.0),
            "precision": eval_metrics.get("precision", 0.0),
            "recall": eval_metrics.get("recall", 0.0),
            "f1_score": eval_metrics.get("f1_score", 0.0),
            "roc_auc": eval_metrics.get("roc_auc", 0.0),
        },
        "confusion_matrix": service.metrics_data.get("confusion_matrix", {}),
        "telemetry": {
            "total_scanned_packets": snap["total_scanned_packets"],
            "total_intrusions_detected": snap["total_intrusions_detected"],
            "total_normal_packets": snap["total_normal_packets"],
            "avg_inference_latency_ms": snap["avg_inference_latency_ms"],
        },
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Return full offline evaluation metrics and live runtime telemetry."""
    if service.pipeline is None:
        raise HTTPException(status_code=503, detail="Model initializing")
    return {
        **service.metrics_data,
        "live_telemetry": service.telemetry.snapshot(),
    }


@app.get("/events")
def get_recent_events() -> dict[str, Any]:
    """Return the most recent packet inspection events recorded by the SOC engine."""
    snap = service.telemetry.snapshot()
    return {
        "total_scanned_packets": snap["total_scanned_packets"],
        "events": snap["recent_events"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_packet(packet: PacketInput) -> PredictionResponse:
    """Classify a single network connection record as Normal Traffic or Intrusion Attack."""
    result = service.predict_batch([packet])[0]
    return PredictionResponse(**result)


@app.post("/predict/batch")
def predict_packet_batch(payload: BatchPacketInput) -> dict[str, Any]:
    """Classify a batch of up to 250 network connection records."""
    results = service.predict_batch(payload.packets)
    intrusions = sum(1 for item in results if item["is_intrusion"])
    return {
        "count": len(results),
        "intrusions_detected": intrusions,
        "normal_packets": len(results) - intrusions,
        "results": results,
    }
