"""Run locally with python -m uvicorn api:app --host 127.0.0.1."""
import json
from typing import Annotated

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sklearn.datasets import load_digits

from train import ROOT, split

app = FastAPI(title="ModelForge", version="0.1.0")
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

from fastapi.staticfiles import StaticFiles
from workbench import Registry

registry = Registry(os.environ.get("MODELFORGE_STATE", str(ROOT / "state")))
training_lock = threading.Lock()


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=100)
    target: str = Field(min_length=1, max_length=100)
    csv: str = Field(min_length=1, max_length=1_000_000)


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: dict[str, Annotated[float, Field(strict=True, allow_inf_nan=False)]]


@app.get("/api/registry")
def list_models():
    return registry.list()


@app.post("/api/experiments", status_code=201)
def experiment(payload: Experiment):
    if not training_lock.acquire(blocking=False):
        raise HTTPException(409, "Another experiment is training")
    try:
        return registry.train(payload.csv, payload.target, payload.name)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        training_lock.release()


@app.post("/api/registry/{identifier}/promote")
def promote(identifier: str):
    try:
        registry.promote(identifier)
    except KeyError as exc:
        raise HTTPException(404, "Model not found") from exc
    return registry.list()


@app.post("/api/inference")
def inference(payload: Features):
    try:
        return registry.predict(payload.features)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/monitor")
def monitor():
    return registry.monitor()


# Mount only after API routes. The existing root route serves the built UI if present.
if (ROOT / "dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "dist", html=True), name="static")
