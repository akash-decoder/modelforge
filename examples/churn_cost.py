"""Synthetic example: compare policies without tuning on the final time block."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
MISSED_CHURN_COST = 20
UNNECESSARY_CONTACT_COST = 2


def fixture():
    rng = np.random.default_rng(SEED)
    month = np.repeat(np.arange(1, 13), 200)
    inactivity = rng.gamma(2, 5, len(month))
    tickets = rng.poisson(1.1, len(month))
    tenure = rng.uniform(1, 48, len(month))
    # Only features known at scoring time. Deliberate small shift in later cohorts.
    score = -3.3 + 0.105 * inactivity + 0.36 * tickets - 0.02 * tenure + 0.05 * month
    y = rng.binomial(1, 1 / (1 + np.exp(-score)))
    return month, np.column_stack((inactivity, tickets, tenure)), y


def policy(y, p, threshold):
    act = p >= threshold
    tp = int(np.sum((y == 1) & act))
    fp = int(np.sum((y == 0) & act))
    fn = int(np.sum((y == 1) & ~act))
    return {"contacts": int(act.sum()), "true_positives": tp, "false_positives": fp,
            "false_negatives": fn, "cost": MISSED_CHURN_COST * fn + UNNECESSARY_CONTACT_COST * fp}


def report():
    month, X, y = fixture()
    train, tune, holdout = month <= 8, (month >= 9) & (month <= 10), month >= 11
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=SEED))
    model.fit(X[train], y[train])
    validation_scores = model.predict_proba(X[tune])[:, 1]
    grid = tuple(step / 100 for step in range(5, 51, 5))
    threshold = min(grid, key=lambda t: (policy(y[tune], validation_scores, t)["cost"], -t))
    scores = model.predict_proba(X[holdout])[:, 1]
    return {
        "dataset": "synthetic customer cohorts", "seed": SEED,
        "cohorts": {"train_1_to_8": int(train.sum()), "validation_9_to_10": int(tune.sum()), "holdout_11_to_12": int(holdout.sum())},
        "cost_assumptions": {"missed_churn": MISSED_CHURN_COST, "unnecessary_contact": UNNECESSARY_CONTACT_COST},
        "threshold_selected_on_validation": threshold,
        "holdout_average_precision": round(float(average_precision_score(y[holdout], scores)), 5),
        "holdout_policy": {
            "contact_none": policy(y[holdout], scores, 2.0),
            "contact_all": policy(y[holdout], scores, 0.0),
            "default_0_50": policy(y[holdout], scores, 0.5),
            "selected": policy(y[holdout], scores, threshold),
        },
    }


if __name__ == "__main__":
    result = json.dumps(report(), indent=2) + "\n"
    target = Path(__file__).with_name("churn-cost-results.json")
    target.write_text(result, encoding="utf-8")
    print(result, end="")
