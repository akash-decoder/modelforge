# Churn case study: choose a decision, not an accuracy score

**Synthetic example, not customer data, a measured campaign result or ROI.** There are 2,400 fictional customers across 12 monthly cohorts. The training period uses months 1–8, validation uses 9–10, and only the final comparison uses months 11–12. Preprocessing and logistic regression fit on training data only. Inactivity, prior support tickets and tenure are all available at scoring time.

We assign 20 cost units to a missed churner and 2 to contacting someone who would not churn. Those are assumptions for comparing policies, not observed costs. With no contact cap, the lowest validation cost among the tested thresholds selected 0.05. We froze it before scoring the 400 holdout rows.

| Frozen policy | Contacts | Missed churners | Unnecessary contacts | Assumed cost |
| --- | ---: | ---: | ---: | ---: |
| Contact none | 0 | 76 | 0 | 1,520 |
| Contact all | 400 | 0 | 324 | 648 |
| Default 0.50 | 5 | 74 | 3 | 1,486 |
| Selected 0.05 | 336 | 2 | 262 | 564 |

The selected policy misses two churners instead of 74 but would contact 336 people. If the team can only call 100 customers, the recommendation changes: decide that capacity before choosing a policy and evaluate precision and recall at the cutoff. Actual retention lift requires an experiment; predicting churn does not tell us whether contacting someone prevents it.

From the repo root with the pinned dependencies installed:

```sh
python -m examples.churn_cost
python -m unittest discover -s tests -p test_churn_cost.py -v
```

The [JSON report](churn-cost-results.json) records the cohort counts, cost assumptions and every policy result.
