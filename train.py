"""Select by cross-validation, then evaluate one frozen pipeline on the holdout."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 42


def split(y):
    return train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED, stratify=y)


def train():
    X, y = load_digits(return_X_y=True)
    dev, test = split(y)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1),
        "knn": KNeighborsClassifier(n_neighbors=3, weights="distance"),
    }
    scores = {}
    for name, model in models.items():
        values = cross_val_score(model, X[dev], y[dev], cv=folds, scoring="f1_macro",
                                 error_score="raise")
        scores[name] = {"mean": float(values.mean()), "sd": float(values.std()),
                        "folds": values.tolist()}
    winner = max(scores, key=lambda name: scores[name]["mean"])
    model = models[winner].fit(X[dev], y[dev])
    predicted = model.predict(X[test])
    matrix = confusion_matrix(y[test], predicted, labels=np.arange(10))
    wrong = np.flatnonzero(predicted != y[test])
    report = {
        "seed": SEED, "sklearn": sklearn.__version__, "development": len(dev),
        "holdout": len(test), "dataset_sha256": hashlib.sha256(
            X.astype("<f8").tobytes() + y.astype("<i8").tobytes()).hexdigest(),
        "cv_macro_f1": scores, "winner": winner,
        "test_accuracy": float(accuracy_score(y[test], predicted)),
        "test_macro_f1": float(f1_score(y[test], predicted, average="macro")),
        "confusion_matrix": matrix.tolist(),
        "errors": [{"index": int(test[i]), "actual": int(y[test[i]]),
                    "predicted": int(predicted[i])} for i in wrong],
    }
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": winner}, artifacts / "winner.joblib")
    (reports / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "confusion_matrix"}, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
