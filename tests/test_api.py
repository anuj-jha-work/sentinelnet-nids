"""Automated integration tests for SentinelNet AI NIDS API and ML pipeline."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from app import app, service


def _run_with_client(coro_fn: Callable[[httpx.AsyncClient], Awaitable[Any]]) -> Any:
    async def runner() -> Any:
        service.load()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await coro_fn(client)

    return asyncio.run(runner())


def test_health_and_metrics_endpoints() -> None:
    async def check(client: httpx.AsyncClient) -> None:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "online"
        assert "MODEL ONLINE" in health["badge"]
        assert health["metrics"]["f1_score"] > 0.99
        assert health["metrics"]["recall"] > 0.99
        assert health["telemetry"]["avg_inference_latency_ms"] >= 0.0

        metrics_resp = await client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics = metrics_resp.json()
        assert metrics["dataset_summary"]["total_samples"] == 58725
        assert metrics["confusion_matrix"]["true_positive"] > 400

    _run_with_client(check)


def test_predict_normal_and_attack_traffic() -> None:
    async def check(client: httpx.AsyncClient) -> None:
        before_count = (await client.get("/health")).json()["telemetry"]["total_scanned_packets"]

        # Normal web browsing profile
        normal_resp = await client.post(
            "/predict",
            json={
                "duration": 0.0,
                "src_bytes": 240.0,
                "dst_bytes": 1800.0,
                "profile": "Normal Web Browsing",
            },
        )
        assert normal_resp.status_code == 200
        normal_data = normal_resp.json()
        assert normal_data["prediction"] == 0
        assert normal_data["is_intrusion"] is False
        assert normal_data["label"] == "Normal Traffic"

        # DDoS / SYN Flood Burst (KDD HTTP back attack profile)
        ddos_resp = await client.post(
            "/predict",
            json={
                "duration": 0.0,
                "src_bytes": 54540.0,
                "dst_bytes": 8314.0,
                "profile": "DDoS / SYN Flood Burst",
            },
        )
        assert ddos_resp.status_code == 200
        ddos_data = ddos_resp.json()
        assert ddos_data["prediction"] == 1
        assert ddos_data["is_intrusion"] is True
        assert ddos_data["label"] == "Intrusion Attack"
        assert ddos_data["attack_probability"] >= 0.9

        # Data Exfiltration Anomaly profile
        exfil_resp = await client.post(
            "/predict",
            json={
                "duration": 12.0,
                "src_bytes": 95000.0,
                "dst_bytes": 120.0,
                "profile": "Data Exfiltration Anomaly",
            },
        )
        assert exfil_resp.status_code == 200
        exfil_data = exfil_resp.json()
        assert exfil_data["prediction"] == 1
        assert exfil_data["is_intrusion"] is True

        after_count = (await client.get("/health")).json()["telemetry"]["total_scanned_packets"]
        assert after_count == before_count + 3

    _run_with_client(check)


def test_batch_predict_and_validation() -> None:
    async def check(client: httpx.AsyncClient) -> None:
        batch_resp = await client.post(
            "/predict/batch",
            json={
                "packets": [
                    {"duration": 0.0, "src_bytes": 215.0, "dst_bytes": 1450.0},
                    {"duration": 0.0, "src_bytes": 54540.0, "dst_bytes": 8314.0},
                ]
            },
        )
        assert batch_resp.status_code == 200
        body = batch_resp.json()
        assert body["count"] == 2
        assert body["intrusions_detected"] == 1
        assert body["normal_packets"] == 1

        bad_resp = await client.post(
            "/predict",
            json={"duration": 0.0, "src_bytes": -10.0, "dst_bytes": 100.0},
        )
        assert bad_resp.status_code == 422

    _run_with_client(check)


def test_dashboard_and_docs_served() -> None:
    async def check(client: httpx.AsyncClient) -> None:
        root_resp = await client.get("/")
        assert root_resp.status_code == 200
        assert "SentinelNet AI" in root_resp.text

        docs_resp = await client.get("/docs")
        assert docs_resp.status_code == 200

    _run_with_client(check)
