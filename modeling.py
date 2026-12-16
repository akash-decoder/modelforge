"""Deterministic, bounded classifier selection on development folds only."""
import importlib.util

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from train import SEED


def torch_available():
    return importlib.util.find_spec("torch") is not None


class TorchClassifier(ClassifierMixin, BaseEstimator):
    """Small CPU MLP, persisted as NumPy arrays rather than a Python torch module."""
    def __init__(self, hidden=32, epochs=30, learning_rate=0.01, seed=SEED):
        self.hidden = hidden
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.seed = seed

    def fit(self, X, y):
        import torch
        from torch import nn

        X = np.asarray(X, dtype=np.float32)
        self.classes_, indices = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            network = nn.Sequential(nn.Linear(X.shape[1], self.hidden), nn.ReLU(),
                                    nn.Linear(self.hidden, len(self.classes_)))
            opt = torch.optim.Adam(network.parameters(), lr=self.learning_rate)
            inputs, targets = torch.from_numpy(X), torch.from_numpy(indices.astype(np.int64))
            rng = torch.Generator().manual_seed(self.seed)
            for _ in range(self.epochs):
                for batch in torch.randperm(len(X), generator=rng).split(128):
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(network(inputs[batch]), targets[batch])
                    loss.backward()
                    opt.step()
            self.weights_ = [v.detach().numpy().copy() for v in network.parameters()]
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "weights_")
        w1, b1, w2, b2 = self.weights_
        logits = np.maximum(np.asarray(X, dtype=np.float32) @ w1.T + b1, 0) @ w2.T + b2
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def select_model(X, y, tune=True, deep=False):
    impute = lambda: SimpleImputer(strategy="median", keep_empty_features=True)
    models = {
        "logistic": (make_pipeline(impute(), StandardScaler(), LogisticRegression(max_iter=2000)),
                     {"logisticregression__C": [0.1, 1, 10]} if tune else {"logisticregression__C": [1]}),
        "random_forest": (make_pipeline(impute(), RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)),
                          {"randomforestclassifier__max_depth": [4, 10, None]} if tune else {"randomforestclassifier__max_depth": [None]}),
        "knn": (make_pipeline(impute(), StandardScaler(), KNeighborsClassifier(weights="distance")),
                {"kneighborsclassifier__n_neighbors": [3, 5, 7]} if tune else {"kneighborsclassifier__n_neighbors": [3]}),
    }
    if deep:
        if not torch_available():
            raise ValueError("Install requirements-torch.txt to enable PyTorch")
        import torch
        torch.set_num_threads(1)
        models["pytorch"] = (make_pipeline(impute(), StandardScaler(), TorchClassifier()),
                             {"torchclassifier__hidden": [16, 32]} if tune else {"torchclassifier__hidden": [32]})
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores, fitted, trials = {}, {}, []
    with threadpool_limits(limits=1):
        for name, (model, grid) in models.items():
            search = GridSearchCV(model, grid, cv=cv, scoring="f1_macro", error_score="raise",
                                  return_train_score=False, n_jobs=1, refit=True)
            search.fit(X, y)
            result = search.cv_results_
            idx = search.best_index_
            folds = [float(result[f"split{i}_test_score"][idx]) for i in range(5)]
            scores[name] = {"mean": float(search.best_score_), "sd": float(result["std_test_score"][idx]),
                            "folds": folds, "params": search.best_params_}
            fitted[name] = search.best_estimator_
            for i, params in enumerate(result["params"]):
                trials.append({"algorithm": name, "params": params, "mean": float(result["mean_test_score"][i]),
                               "sd": float(result["std_test_score"][i])})
    winner = max(scores, key=lambda name: scores[name]["mean"])
    return winner, fitted[winner], scores, trials
