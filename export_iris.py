"""Export a real, reproducible tuned Iris experiment for the read-only public demo."""
import csv
import io
import json
import os
import tempfile

from sklearn.datasets import load_iris
from train import ROOT
from workbench import Registry


def export():
    data = load_iris()
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["sepal_length", "sepal_width", "petal_length", "petal_width", "species"])
    for features, target in zip(data.data, data.target, strict=True):
        writer.writerow([*features.tolist(), data.target_names[target]])
    # Public example uses no remote tracking destination.
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    with tempfile.TemporaryDirectory() as directory:
        report = Registry(directory).train(stream.getvalue(), "species", "Iris classification", tune=True, deep=True)
    for key in ("id", "created"):
        report.pop(key, None)
    report["dataset"] = "scikit-learn Iris (150 examples; 4 numeric features; 3 classes)"
    (ROOT / "public" / "iris-experiment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["winner"], report["test_accuracy"], report["test_macro_f1"], len(report["trials"]))


if __name__ == "__main__":
    export()
