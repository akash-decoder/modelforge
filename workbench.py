"""Bounded local experiment service. Only load artifacts produced by this service."""
import csv
import hashlib
import io
import json
import math
import sqlite3
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from train import SEED


def parse_csv(content, target):
    if len(content.encode("utf-8")) > 1_000_000:
        raise ValueError("CSV exceeds 1 MB")
    reader = csv.DictReader(io.StringIO(content))
    names = reader.fieldnames or []
    if any(not n.strip() for n in names) or len(names) != len(set(names)) or target not in names:
        raise ValueError("Headers must be unique and include the target column")
    features = [name for name in names if name != target]
    if not 1 <= len(features) <= 64:
        raise ValueError("Use 1 to 64 numeric feature columns")
    X, y = [], []
    for row in reader:
        if len(X) >= 5000:
            raise ValueError("Use at most 5,000 rows")
        if None in row or any(value is None for value in row.values()):
            raise ValueError("A row has the wrong number of columns")
        label = row[target].strip()
        if not label or len(label) > 100:
            raise ValueError("Every target must have a nonempty label up to 100 characters")
        values = [float(row[k]) if row[k].strip() else float("nan") for k in features]
        if any(math.isinf(v) or (not math.isnan(v) and abs(v) > 1e12) for v in values):
            raise ValueError("Features must be finite numeric values within ±1e12, or blank")
        X.append(values)
        y.append(label)
    X = np.asarray(X, dtype=float)
    labels, counts = np.unique(y, return_counts=True)
    if not 2 <= len(labels) <= 20 or min(counts) < 12:
        raise ValueError("Use 2 to 20 classes, with at least 12 rows per class")
    if np.isnan(X).all(axis=0).any():
        raise ValueError("A feature column is entirely missing")
    return X, np.asarray(y), features


class Registry:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "registry.sqlite3"
        with self.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY, created REAL NOT NULL, report TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS active(slot INTEGER PRIMARY KEY CHECK(slot=1), id TEXT NOT NULL REFERENCES models(id));
                CREATE TABLE IF NOT EXISTS requests(model_id TEXT NOT NULL, elapsed_ms REAL NOT NULL, outside INTEGER NOT NULL, created REAL NOT NULL);
            """)

    def connect(self):
        conn = sqlite3.connect(self.db, timeout=15)
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def list(self):
        with self.connect() as conn:
            active = conn.execute("SELECT id FROM active WHERE slot=1").fetchone()
            return {"active": active[0] if active else None,
                    "models": [json.loads(row[0]) for row in conn.execute("SELECT report FROM models ORDER BY created DESC")]}

    def train(self, content, target, name):
        X, y, features = parse_csv(content, target)
        dev, holdout = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
        if np.isnan(X[dev]).all(axis=0).any():
            raise ValueError("A feature has no observed development values")
        cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
        candidates = {
            "logistic": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=2000)),
            "random_forest": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)),
            "knn": make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), KNeighborsClassifier(n_neighbors=3, weights="distance")),
        }
        scores = {}
        with threadpool_limits(limits=1):
            for key, model in candidates.items():
                fold = cross_val_score(model, X[dev], y[dev], cv=cv, scoring="f1_macro", error_score="raise")
                scores[key] = {"mean": float(fold.mean()), "sd": float(fold.std()), "folds": fold.tolist()}
            winner = max(scores, key=lambda key: scores[key]["mean"])
            model = candidates[winner].fit(X[dev], y[dev])
            predicted = model.predict(X[holdout])
        identifier = uuid.uuid4().hex
        report = {"id": identifier, "name": name, "created": time.time(), "dataset_sha256": hashlib.sha256(content.encode()).hexdigest(),
                  "features": features, "labels": model.classes_.tolist(), "winner": winner, "development": len(dev), "holdout": len(holdout),
                  "cv_macro_f1": scores, "test_accuracy": float(accuracy_score(y[holdout], predicted)),
                  "test_macro_f1": float(f1_score(y[holdout], predicted, average="macro")),
                  "confusion_matrix": confusion_matrix(y[holdout], predicted, labels=model.classes_).tolist(),
                  "seed": SEED, "sklearn": sklearn.__version__}
        artifact = self.root / (identifier + ".joblib")
        joblib.dump({"model": model, "low": np.nanmin(X[dev], axis=0), "high": np.nanmax(X[dev], axis=0),
                     "features": features}, artifact)
        try:
            with self.connect() as conn:
                conn.execute("INSERT INTO models VALUES(?,?,?)", (identifier, report["created"], json.dumps(report)))
        except Exception:
            artifact.unlink(missing_ok=True)
            raise
        return report

    def promote(self, identifier):
        with self.connect() as conn:
            if not conn.execute("SELECT 1 FROM models WHERE id=?", (identifier,)).fetchone():
                raise KeyError("Model not found")
            conn.execute("INSERT INTO active VALUES(1,?) ON CONFLICT(slot) DO UPDATE SET id=excluded.id", (identifier,))

    def predict(self, features):
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM active WHERE slot=1").fetchone()
        if not row:
            raise ValueError("Promote a trained model first")
        identifier = row[0]
        bundle = joblib.load(self.root / (identifier + ".joblib"))
        if set(features) != set(bundle["features"]):
            raise ValueError("Provide exactly the active model's feature names")
        values = np.asarray([features[k] for k in bundle["features"]], dtype=float)
        if not np.isfinite(values).all() or (np.abs(values) > 1e12).any():
            raise ValueError("Features must be finite numbers within ±1e12")
        start = time.perf_counter()
        scores = bundle["model"].predict_proba([values])[0]
        ms = (time.perf_counter() - start) * 1000
        outside = bool(((values < bundle["low"]) | (values > bundle["high"])).any())
        with self.connect() as conn:
            conn.execute("INSERT INTO requests VALUES(?,?,?,?)", (identifier, ms, int(outside), time.time()))
        return {"id": identifier, "prediction": str(bundle["model"].classes_[scores.argmax()]),
                "scores": dict(zip(bundle["model"].classes_.tolist(), scores.tolist())), "elapsed_ms": ms, "outside_range": outside}

    def monitor(self):
        with self.connect() as conn:
            rows = conn.execute("SELECT model_id, COUNT(*), AVG(elapsed_ms), SUM(outside) FROM requests GROUP BY model_id").fetchall()
        return [{"id": r[0], "requests": r[1], "mean_ms": r[2], "outside_range": r[3]} for r in rows]
