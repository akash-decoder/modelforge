# ModelForge

A full-stack machine learning workbench for reproducible classification experiments, model comparison, version management, inference, and basic monitoring.

**[Public demo](https://modelforge-blush.vercel.app)** · **[Source code](https://github.com/akash-decoder/modelforge)**

The public demo uses a real exported scikit-learn KNN model. It computes predictions in the browser using development vectors and lets you replay every frozen holdout example. It does not pretend to train or persist models on Vercel. Run the Python service locally or on your own authenticated server for CSV training, hyperparameter search, optional PyTorch and MLflow, SQLite/PostgreSQL registry, promotion/rollback and persistent request monitoring. The Vercel demo stays read-only. Open the Experiments page and select **Tuned Iris example** to inspect the real exported 11-configuration comparison and holdout evaluation. Regenerate this report with `python export_iris.py` after installing PyTorch.

![ModelForge dashboard in local mode](docs/dashboard.png)

![Hyperparameter search and holdout evaluation on the Iris dataset](docs/experiments.png)

## Engineering case study

- **Problem:** A high score tells you little if the same data helped choose the model and measure its final performance.
- **Decision:** Compare candidates with cross-validation on development data, then evaluate the selected pipeline on a separate holdout.
- **Verification:** [Reproduce the benchmark](#verification) and replay a misclassified digit in the public demo. The browser engine matched all 360 frozen predictions, including five errors.
- **Next:** Validate on independently collected data. The [churn case study](examples/churn-cost.md) shows how different decision costs can matter more than a single model score.

## Benchmark

[Scikit-learn's built-in handwritten digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) (UCI Optical Recognition of Handwritten Digits) has 1,797 examples, 64 features (8 × 8 pixels) and 10 classes. A fixed stratified 80/20 split separates 1,437 development samples from 360 holdout samples. Selection uses five-fold stratified cross-validation on the development set; the holdout evaluates only the selected pipeline.

| Candidate | Development CV macro F1 |
| --- | ---: |
| Logistic regression | 96.79% |
| Random forest | 97.34% |
| K-nearest neighbors (selected) | 98.68% |

Selected model holdout accuracy: **98.61% (355 / 360)**. Holdout macro F1: **98.59%**. Five errors are visible in the dashboard, including three actual 8s classified as 1. These scores are specific to this dataset and split, not a claim about performance on arbitrary images. Neighbor vote shares are not calibrated probabilities.

## Data science case study

[Choose a churn outreach threshold](examples/churn-cost.md) using a synthetic time split, explicit costs and a held-out comparison against contact-all/none and the default threshold. This is a reproducible decision exercise, not customer data or evidence of retention lift.

## Local setup

Requirements: Python 3.12 and Node.js 22. Do not expose the unauthenticated local API to the public internet.

```bash
git clone https://github.com/akash-decoder/modelforge.git
cd modelforge
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python export_demo.py
npm ci
npm run build
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Visit http://127.0.0.1:8000 for the dashboard and http://127.0.0.1:8000/docs for the interactive API docs.

To generate a reproducible example, run `python examples/make_iris_csv.py` and upload `examples/iris.csv` with target column `species`. The example uses scikit-learn’s built-in Iris dataset.

1. Open Experiments; upload a CSV, enter a name and the target column.
2. Train logistic regression, random forest and KNN with a reproducible split. Parameter search evaluates three configurations per classical estimator (nine total); optional PyTorch adds two network widths. Only development-fold scores select the pipeline. Numeric missing cells are imputed inside each training fold; logistic and KNN pipelines scale features inside each fold.
3. Review the saved model and metrics. Open Model registry and promote it. Promote a previous saved model to roll back.
4. Open Inference to provide each named feature, then inspect Monitoring for measured latency, request counts and feature-range alerts.

CSV constraints: at most 1 MB, 5,000 rows, 64 numeric features, 2–20 target classes, at least 12 rows per class. Every target must be present. Missing numeric values may be blank; infinity and feature magnitudes over 1e12 are rejected. The UI submits an asynchronous job and polls for completion; the synchronous API remains available. Training is bounded to one concurrent job per server process. Job status is in memory and resets if the process restarts; completed models and telemetry persist. A row must have the same number of values as the header.

## Architecture

```mermaid
flowchart LR
  A[React + TypeScript UI] --> B[FastAPI authenticated workbench]
  A --> C[Browser KNN inference]
  B --> D[CSV validation]
  D --> E[Stratified dev / holdout]
  E --> F[5-fold parameter search]
  F --> G[Selected model + holdout metrics]
  G --> H[SQLite / PostgreSQL registry + trusted local artifacts]
  H --> I[Promoted model inference]
  I --> J[Request telemetry]
  C --> K[Frozen benchmark JSON]
```

| Layer | Implementation |
| --- | --- |
| UI | React, TypeScript, Vite, Lucide |
| API | FastAPI, Pydantic |
| ML | scikit-learn, NumPy, optional PyTorch, fold-local preprocessing, GridSearchCV |
| Storage | SQLite or PostgreSQL metadata and request telemetry, persistent joblib artifacts |
| Demo | Static Vercel deployment, portable JavaScript KNN |
| Automation | GitHub Actions, Python unit/integration tests, Node prediction parity tests |
| Container | Multi-stage Dockerfile + PostgreSQL Compose |

### API

| Endpoint | Purpose |
| --- | --- |
| GET /health | Digit benchmark readiness |
| GET /metrics | Benchmark metrics |
| GET /sample/{index} | Holdout digit |
| POST /predict | Digit model prediction |
| GET /api/capabilities | Report configured backend features and whether auth is required |
| POST /api/jobs | Submit a background training job |
| GET /api/jobs/{id} | Poll job status and completed report |
| GET /api/registry | Saved versions and active version |
| POST /api/experiments | Validate CSV and train experiment |
| POST /api/registry/{id}/promote | Activate a saved version |
| POST /api/inference | Predict with active CSV model |
| GET /api/monitor | Persisted request summaries |

Every private /api route except capabilities requires a bearer token when MODELFORGE_API_TOKEN is configured. With MODELFORGE_REQUIRE_AUTH=1, private routes fail closed if no token is configured. The token is held in browser memory only. This is single-operator access, not multi-user accounts or tenant isolation. Public benchmark routes remain read-only except for stateless digit inference.

Registry artifact files are generated by ModelForge only. Never load untrusted joblib files, which may execute code. Set MODELFORGE_STATE to a persistent local directory. The state folder and trained binary artifacts are excluded from Git.

## Advanced setup (v0.3)

Install optional integrations in the same virtual environment:

```bash
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-torch.txt
```

- **PyTorch:** choose Include PyTorch in Experiments. A seeded CPU MLP uses one or two widths, with 30 epochs per fit. The winning network can be registered and served using its NumPy weights without a torch runtime.
- **MLflow:** set MLFLOW_TRACKING_URI to a trusted tracking server (or a local absolute file URI and MLFLOW_ALLOW_FILE_STORE=true for local development). The tracking client writes model configuration, dataset hash and evaluation metrics, not CSV rows or model artifacts. MLflow SDK usage telemetry is disabled. Tracking failure is visible in the report and does not discard an otherwise successful local model.
- **PostgreSQL:** set DATABASE_URL to a dedicated PostgreSQL database; leave unset for SQLite. The registry metadata and inference telemetry use the database, but artifacts stay in MODELFORGE_STATE. Preserve both together. No automatic migration from SQLite is provided.

### Authenticated self-hosting

Copy the example configuration and set a strong random operator token and database password. Update the DSN with the same password (URL-encode reserved characters). The Compose setup runs the app and PostgreSQL with persistent volumes and binds the service to localhost.

```bash
cp .env.example .env
# Edit .env before running; generate a token with python -c "import secrets; print(secrets.token_urlsafe(32))"
docker compose up --build
```

Open http://127.0.0.1:8000, connect using the configured access token, and train from the Experiments page. To host on a VM, keep the backend behind a trusted HTTPS reverse proxy with request-size and rate limits, run exactly one application worker, and back up the database plus artifact volume. Never expose the development service directly to the internet. This template does not automatically provision any cloud infrastructure, or deploy private training on Vercel.

## Verification

```bash
python train.py
python export_demo.py
python -m unittest discover -s tests -v
npm test
npm run build
```

The portable inference test checks agreement with scikit-learn's frozen predictions on all 360 holdout samples. The API tests cover invalid inputs, evaluation consistency, failure replay, CSV validation, versioning, rollback, telemetry, parameter search, authenticated background jobs, and (when installed) real PyTorch and MLflow. The PostgreSQL round-trip test is enabled with MODELFORGE_TEST_POSTGRES pointing to a **dedicated disposable test database**. See the integration job in CI.

```bash
docker build -t modelforge .
docker run --rm -p 127.0.0.1:8000:8000 modelforge
```

The Dockerfile is provided for reproducible packaging; Docker runtime verification is not claimed. For persistent container storage, mount a writable state volume at /app/state.

## Current scope and limitations

- Public deployment serves the real benchmark and browser inference. User CSVs and private training state stay on your local or self-hosted server.
- Classification only; no regression, categorical feature encoding, unstructured image ingestion, distributed training or unrestricted hyperparameter searches.
- SQLite suits a single local instance, not a multi-tenant cloud service.
- Feature-range alerts flag extrapolation, not statistically verified drift. No live accuracy estimate without outcome labels.
- The holdout results are a reproducible demonstration; repeated model iteration on this benchmark can overfit to the holdout.
- v0.3 provides single-operator authentication, in-process background jobs, optional MLflow/PyTorch, and a PostgreSQL adapter. Multi-user accounts, external durable job queues, managed object storage and a provisioned cloud backend remain future work. Docker runtime verification is not claimed.
