"""Run locally with python -m uvicorn api:app --host 127.0.0.1."""
import json
from typing import Annotated

import joblib
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sklearn.datasets import load_digits

from train import ROOT, split

app = FastAPI(title="ModelForge", version="0.3.0")
# Only load artifacts you trained locally.
bundle = joblib.load(ROOT / "artifacts" / "winner.joblib")
data = load_digits()
_, holdout = split(data.target)
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))


class Digit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixels: list[Annotated[int, Field(strict=True, ge=0, le=16)]] = Field(
        min_length=64, max_length=64
    )


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "dist" / "index.html" if (ROOT / "dist" / "index.html").exists() else ROOT / "index.html")


@app.get("/health")
def health():
    return {"status": "ready", "model": bundle["name"]}


@app.get("/metrics")
def report():
    return metrics


@app.get("/sample/{index}")
def sample(index: int):
    if index not in holdout:
        raise HTTPException(404, "Choose an index in the holdout set")
    return {"index": index, "pixels": data.data[index].astype(int).tolist(),
            "actual": int(data.target[index])}


@app.post("/predict")
def predict(digit: Digit):
    model = bundle["model"]
    votes = model.predict_proba([digit.pixels])[0]
    return {"model": bundle["name"], "prediction": int(model.classes_[votes.argmax()]),
            "scores": {str(k): float(v) for k,v in zip(model.classes_, votes, strict=True)}}

# Local full-stack workbench. The public static demo never calls these routes.
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from fastapi.staticfiles import StaticFiles
from workbench import Registry
from modeling import torch_available
from security import configured_token, require_operator

registry = Registry(os.environ.get("MODELFORGE_STATE", str(ROOT / "state")), os.environ.get("DATABASE_URL"))
training_lock = threading.Lock()
job_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=1)
jobs = {}
operator = [Depends(require_operator)]


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    target: str = Field(min_length=1, max_length=100)
    csv: str = Field(min_length=1, max_length=1_000_000)
    tune: bool = True
    deep: bool = False


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Annotated[float, Field(strict=True, allow_inf_nan=False)]]


@app.get("/api/registry", dependencies=operator)
def list_models():
    return registry.list()


@app.post("/api/experiments", status_code=201, dependencies=operator)
def experiment(payload: Experiment):
    if not training_lock.acquire(blocking=False):
        raise HTTPException(409, "Another experiment is training")
    try:
        return registry.train(payload.csv, payload.target, payload.name, payload.tune, payload.deep)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        training_lock.release()


@app.post("/api/registry/{identifier}/promote", dependencies=operator)
def promote(identifier: str):
    try:
        registry.promote(identifier)
    except KeyError as exc:
        raise HTTPException(404, "Model not found") from exc
    return registry.list()


@app.post("/api/inference", dependencies=operator)
def inference(payload: Features):
    try:
        return registry.predict(payload.features)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/monitor", dependencies=operator)
def monitor():
    return registry.monitor()


@app.get("/api/capabilities")
def capabilities():
    return {"training": True, "auth_required": bool(configured_token()) or os.environ.get("MODELFORGE_REQUIRE_AUTH") == "1",
            "pytorch": torch_available(), "mlflow": bool(os.environ.get("MLFLOW_TRACKING_URI")),
            "database": "postgresql" if registry.dsn else "sqlite"}


def run_job(identifier, payload, store):
    result = {"status": "failed", "error": "Training interrupted"}
    try:
        report = store.train(payload.csv, payload.target, payload.name, payload.tune, payload.deep)
        result = {"status": "completed", "report": report}
    except ValueError as exc:
        result = {"status": "failed", "error": str(exc)}
    except Exception:
        result = {"status": "failed", "error": "Training failed; check server logs."}
    finally:
        with job_lock:
            jobs[identifier].update(result)
        training_lock.release()


@app.post("/api/jobs", status_code=202, dependencies=operator)
def submit_job(payload: Experiment):
    if not training_lock.acquire(blocking=False):
        raise HTTPException(409, "Another experiment is training")
    identifier = uuid.uuid4().hex
    with job_lock:
        while len(jobs) >= 50:
            del jobs[next(iter(jobs))]
        jobs[identifier] = {"id": identifier, "status": "running", "created": time.time()}
    try:
        executor.submit(run_job, identifier, payload, registry)
    except Exception:
        with job_lock:
            jobs.pop(identifier, None)
        training_lock.release()
        raise
    return {"id": identifier, "status": "running"}


@app.get("/api/jobs/{identifier}", dependencies=operator)
def job_status(identifier: str):
    with job_lock:
        if identifier not in jobs:
            raise HTTPException(404, "Job not found (server may have restarted)")
        return dict(jobs[identifier])


# Mount only after API routes. The existing root route serves the built UI if present.
if (ROOT / "dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "dist", html=True), name="static")
