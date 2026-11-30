---
title: SentinelNet AI — Network Intrusion Detection System
emoji: 🛡️
colorFrom: cyan
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# SentinelNet AI — Real-Time Network Intrusion Detection System (NIDS)

[![Live SOC Dashboard](https://img.shields.io/badge/Live%20Demo-SOC%20Dashboard-0ea5e9?style=for-the-badge&logo=render)](https://sentinelnet-nids-xqfr.onrender.com)
[![Swagger API Docs](https://img.shields.io/badge/API%20Docs-Swagger%20UI-10b981?style=for-the-badge&logo=fastapi)](https://sentinelnet-nids-xqfr.onrender.com/docs)

> **Live Deployment (Render):** **[https://sentinelnet-nids-xqfr.onrender.com](https://sentinelnet-nids-xqfr.onrender.com)**  
> **Interactive Swagger API:** **[https://sentinelnet-nids-xqfr.onrender.com/docs](https://sentinelnet-nids-xqfr.onrender.com/docs)** • **Health & Telemetry:** **[https://sentinelnet-nids-xqfr.onrender.com/health](https://sentinelnet-nids-xqfr.onrender.com/health)**

Production-ready AI-powered Network Intrusion Detection System featuring an automated Scikit-Learn ML pipeline trained on real KDD Cup 99 HTTP intrusion telemetry (`99.89% F1-Score`, `99.77% Recall`, `100% Precision`, `0.999999 ROC-AUC`), a high-performance FastAPI inference service, and a real-time Security Operations Center (SOC) dashboard.

## Architecture

- **`train.py`**: Automated ML pipeline fetching `kddcup99` (`subset="http"`, `percent10=True`), performing an 80/20 stratified split prior to `StandardScaler` + `RandomForestClassifier(n_estimators=60, random_state=42, n_jobs=-1)`, exporting `nids_model.joblib` and `metrics.json`.
- **`app.py`**: Production FastAPI backend serving the SOC UI (`GET /`), real-time health & telemetry (`GET /health`), packet inference (`POST /predict`, `POST /predict/batch`), model metrics (`GET /metrics`), and Swagger docs (`GET /docs`).
- **`static/index.html`**: Responsive dark-themed SOC dashboard with live KPI cards, interactive packet telemetry sliders, one-click attack presets, automated live traffic stream simulator, Chart.js analytics, and a real-time incident audit log.

## Quickstart (Local)

```bash
pip install -r requirements.txt
python train.py
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` for the SOC Dashboard and `http://localhost:8000/docs` for the OpenAPI Swagger UI.

## Cloud Deployment

### Hugging Face Spaces (Docker)
This repository includes the required Hugging Face Spaces YAML frontmatter (`sdk: docker`, `app_port: 7860`) and a production `Dockerfile` that pre-trains `nids_model.joblib` during the container build. Push to a Docker Space to go live immediately.

### Render
Use the included `render.yaml` Blueprint:
- **Build Command**: `pip install --no-cache-dir -r requirements.txt && python train.py`
- **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- **Health Check Path**: `/health`
