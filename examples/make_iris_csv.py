"""Generate a reproducible CSV example from scikit-learn's built-in Iris data."""
import csv
from pathlib import Path

from sklearn.datasets import load_iris

iris = load_iris()
destination = Path(__file__).resolve().parent / "iris.csv"
with destination.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["sepal_length", "sepal_width", "petal_length", "petal_width", "species"])
    for features, target in zip(iris.data, iris.target, strict=True):
        writer.writerow([*features.tolist(), iris.target_names[target]])
print(destination)
