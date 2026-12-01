---
title: SentinelNet
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# SentinelNet

An HTTP traffic review workbench that turns aggregate connection records into a searchable queue of model verdicts and makes the underlying benchmark easy to inspect.

[Open the live SentinelNet demo](https://sentinelnet-nids-xqfr.onrender.com/)

A binary verdict leaves an analyst with two questions: which connections deserve review, and how much confidence should they place in the benchmark? SentinelNet puts the score, cutoff, and three submitted features next to every verdict. A public sandbox opens with 12 synthetic records scored by the same API used for manual inspection.

![SentinelNet traffic review with a flagged synthetic connection selected](docs/traffic-review.png)

[Mobile workbench](docs/mobile-review.png) · [Model evaluation](docs/model-evaluation.png)

## Explore the workbench

- **Review the replay.** Open **Traffic review**, select **Flagged**, then open a connection to inspect its duration, bytes sent, bytes returned, and score.
- **Score a connection.** Use **Inspect a record** to send three aggregate values to FastAPI. Search and filter the tab’s queue, then export the current view as JSON.
- **Compare evaluations.** Open **Model evaluation** for the row holdout, grouped cross-validation, and out-of-fold confusion matrix.

## Architecture

```mermaid
flowchart LR
    Browser["Browser workbench · tab-local review queue"] -->|"POST single or batch"| API["FastAPI · validation and inference"]
    Browser -->|"GET benchmark"| API
    API --> Model["Bundled scikit-learn Random Forest"]
    Train["train.py · KDD Cup 99 HTTP subset"] --> Model
    Train --> Metrics["metrics.json · evaluation and artifact checksum"]
    API --> Metrics
```

**Stack.** Python 3.12, FastAPI, Pydantic, NumPy, scikit-learn, and browser-native HTML, CSS, and JavaScript.

- **Inference.** The service loads and checks the bundled artifact once per process. It applies the dataset’s log transform to raw features and scores up to 250 records in one vectorized call.
- **Public access.** The demo needs no account, database, or API key. The application processes request bodies in memory and does not publish a shared record log. Prediction payloads are capped at 128 KiB, and validation errors omit submitted values. Keep submissions to synthetic or sanitized aggregate telemetry.
- **Evaluation.** The served forest uses a stratified 80/20 row split. A five-fold grouped check keeps identical duration/byte tuples out of both training and test for each fold. The grouped benchmark scored **99.84% F1**, with **86.21% recall in the weakest fold**. One tuple accounts for 2,091 of 2,209 positive rows. These figures characterize the historical HTTP dataset. They do not establish performance on modern traffic.

## Run locally

With Python 3.12 installed, create and activate a virtual environment, then run:

```sh
python -m venv .venv
# PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn app:app --port 8000
```

Open **http://127.0.0.1:8000**. The API reference is at **/docs**, the OpenAPI schema at **/openapi.json**, readiness at **/health**, and offline evaluation at **/metrics**. The bundled model and evaluation data are sufficient to start. Run `python train.py` to reproduce the artifacts using the cached dataset or its upstream download. Load only trusted Joblib artifacts.

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Deploy

The Docker image runs as an unprivileged user, serves both the UI and API, and uses the bundled model. It defaults to port 7860 and honors the host’s `PORT`. Use `.env.example` when running with an env file. No application credentials are required.

```sh
docker build -t sentinelnet .
docker run --rm -p 7860:7860 sentinelnet
```

Use the Docker Blueprint in `render.yaml` on Render or the Docker configuration in this README on Hugging Face Spaces. GitHub Actions runs the API suite, checks JavaScript syntax, and builds and smoke-tests the image.

Built by Anuj Jha. [GitHub profile](https://github.com/anuj-jha-work)
