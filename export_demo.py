"""Export the trained KNN's development vectors and untouched holdout examples."""
import json
import joblib
from sklearn.datasets import load_digits
from train import ROOT, split

data = load_digits()
dev, test = split(data.target)
bundle = joblib.load(ROOT / "artifacts" / "winner.joblib")
assert bundle["name"] == "knn", "Portable export currently supports the digits KNN"
model = bundle["model"]
report = json.loads((ROOT / "reports" / "metrics.json").read_text())
assert (model._fit_X == data.data[dev]).all()
payload = {
    "report": report, "vectors": data.data[dev].astype(int).tolist(),
    "labels": data.target[dev].astype(int).tolist(), "k": model.n_neighbors,
    "samples": [{"index": int(i), "pixels": data.data[i].astype(int).tolist(), "actual": int(data.target[i]), "predicted": int(p)}
                for i, p in zip(test, model.predict(data.data[test]), strict=True)],
}
(ROOT / "public" / "benchmark.json").write_text(json.dumps(payload, separators=(",", ":")))
