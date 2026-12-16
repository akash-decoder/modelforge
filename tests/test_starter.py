import unittest

from fastapi.testclient import TestClient
from api import app, data, metrics
from train import split


class StarterTests(unittest.TestCase):
    client = TestClient(app)

    def test_disjoint_split(self):
        dev, test = split(data.target)
        self.assertFalse(set(dev) & set(test))
        self.assertEqual(len(set(dev) | set(test)), len(data.target))

    def test_selection(self):
        scores = metrics["cv_macro_f1"]
        self.assertEqual(metrics["winner"], max(scores, key=lambda k: scores[k]["mean"]))
        self.assertTrue(all(len(v["folds"]) == 5 for v in scores.values()))

    def test_confusion_matrix(self):
        m = metrics["confusion_matrix"]
        self.assertEqual(sum(map(sum, m)), metrics["holdout"])
        hits = sum(row[i] for i,row in enumerate(m))
        self.assertAlmostEqual(hits / metrics["holdout"], metrics["test_accuracy"])
        self.assertEqual(metrics["holdout"] - hits, len(metrics["errors"]))

    def test_bad_payload(self):
        for pixels in ([1]*63, [1]*65, [-1]*64, [17]*64, [True]*64, ["3"]*64, [0.5]*64):
            with self.subTest(value=pixels[0], length=len(pixels)):
                self.assertEqual(self.client.post("/predict",json={"pixels":pixels}).status_code,422)

    def test_prediction(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ready")
        _, test = split(data.target)
        p = self.client.get(f"/sample/{test[0]}").json()["pixels"]
        result = self.client.post("/predict", json={"pixels":p}).json()
        self.assertAlmostEqual(sum(result["scores"].values()),1)
        self.assertIn(result["prediction"],range(10))
        self.assertEqual(result["model"],metrics["winner"])

    def test_failure_replay(self):
        for case in metrics["errors"]:
            row = self.client.get("/sample/"+str(case["index"])).json()
            result = self.client.post("/predict",json={"pixels":row["pixels"]}).json()
            self.assertEqual(result["prediction"],case["predicted"])
            self.assertEqual(row["actual"],case["actual"])
            self.assertNotEqual(row["actual"],result["prediction"])

    def test_reject_training_examples(self):
        dev,_ = split(data.target)
        self.assertEqual(self.client.get(f"/sample/{dev[0]}").status_code,404)
