"""Integration checks for SentinelNet's public sandbox and bundled model."""

import math

import pytest
from httpx import ASGITransport, AsyncClient

from app import MAX_PAYLOAD_BYTES, app

CLEAR = {"duration": 0, "src_bytes": 240, "dst_bytes": 1800}
FLAGGED = {"duration": 0, "src_bytes": 54540, "dst_bytes": 8314}


pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
async def client():
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as test_client:
            yield test_client


async def test_health_and_benchmark(client):
    health = (await client.get("/health")).json()
    benchmark = (await client.get("/metrics")).json()
    assert health["status"] == "online"
    assert health["model_version"] == benchmark["model_version"]
    assert benchmark["metrics"]["f1_score"] > 0.99
    grouped = benchmark["grouped_evaluation"]
    assert len(grouped["folds"]) == 5
    assert sum(grouped["confusion_matrix"].values()) == benchmark["dataset_summary"]["total_samples"]
    assert sum(fold["positive_samples"] for fold in grouped["folds"]) == benchmark["dataset_summary"]["attack_samples"]
    assert grouped["feature_groups"] < benchmark["dataset_summary"]["total_samples"]


async def test_batch_predictions_match_single_predictions(client):
    response = await client.post("/predict/batch", json={"packets": [CLEAR, FLAGGED]})
    assert response.status_code == 200
    batch = response.json()
    assert batch["count"] == 2
    assert batch["intrusions_detected"] == batch["normal_packets"] == 1
    assert [row["is_intrusion"] for row in batch["results"]] == [False, True]
    for record, result in zip((CLEAR, FLAGGED), batch["results"]):
        single = (await client.post("/predict", json=record)).json()
        assert single["features"] == result["features"]
        assert single["attack_probability"] == result["attack_probability"]


async def test_pretransformed_inputs_match_raw_scores(client):
    scaled = {key: math.log(value + 0.1) for key, value in CLEAR.items()}
    response = await client.post("/predict", json={**scaled, "log_scaled": True})
    assert response.status_code == 200
    assert response.json()["attack_probability"] == (await client.post("/predict", json=CLEAR)).json()["attack_probability"]
    assert response.json()["log_scaled"] is True


@pytest.mark.parametrize("changes", [
    {"src_bytes": -1},
    {"duration": 100_001},
    {"dst_bytes": "Infinity"},
    {"source_ip": "invalid address"},
    {"log_scaled": True, "src_bytes": -3},
    {"unknown": "value"},
])
async def test_invalid_records_are_rejected(client, changes):
    assert (await client.post("/predict", json={**CLEAR, **changes})).status_code == 422


@pytest.mark.parametrize("size, status", [(0, 422), (250, 200), (251, 422)])
async def test_batch_bounds(client, size, status):
    assert (await client.post("/predict/batch", json={"packets": [CLEAR] * size})).status_code == status


async def test_request_body_and_content_type_are_bounded(client):
    assert (await client.post("/predict", content="{}")).status_code == 415
    async def chunks():
        yield b" " * MAX_PAYLOAD_BYTES
        yield b" "

    response = await client.post("/predict/batch", content=chunks(), headers={"Content-Type": "application/json"})
    assert response.status_code == 413


async def test_submitted_values_are_never_published(client):
    marker = "private-profile-test"
    payload = {**CLEAR, "source_ip": "192.0.2.8", "profile": marker}
    response = await client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["source_ip"] == payload["source_ip"]
    assert response.json()["profile"] == marker
    invalid = await client.post("/predict", json={**payload, "src_bytes": -2})
    assert marker not in invalid.text
    for url in ("/health", "/metrics", "/events"):
        public = await client.get(url)
        assert marker not in public.text
        assert payload["source_ip"] not in public.text
    assert (await client.get("/events")).status_code == 404


async def test_dashboard_assets_and_openapi(client):
    response = await client.get("/")
    assert response.status_code == 200
    assert "SentinelNet" in response.text
    assert "Built by Anuj Jha" in response.text
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    for url in ("/static/dashboard.css", "/static/dashboard.js", "/static/favicon.svg", "/docs"):
        assert (await client.get(url)).status_code == 200
    paths = (await client.get("/openapi.json")).json()["paths"]
    assert "post" in paths["/predict/batch"]
