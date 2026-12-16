import json
import unittest
from pathlib import Path
from examples.churn_cost import report


class ChurnCostTests(unittest.TestCase):
    def test_reproduces_reference_report(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "churn-cost-results.json"
        expected = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report(), expected)

    def test_policies_are_comparable_and_cost_identity_holds(self):
        result = report()
        self.assertEqual(sum(result["cohorts"].values()), 2400)
        rows = result["cohorts"]["holdout_11_to_12"]
        policies = result["holdout_policy"]
        self.assertEqual(policies["contact_all"]["contacts"], rows)
        self.assertEqual(policies["contact_none"]["contacts"], 0)
        for row in policies.values():
            self.assertEqual(row["contacts"], row["true_positives"] + row["false_positives"])
            self.assertEqual(row["cost"], 20 * row["false_negatives"] + 2 * row["false_positives"])
