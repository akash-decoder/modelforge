import importlib.util
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from sklearn.base import clone

import api
from modeling import TorchClassifier, select_model
from workbench import Registry
from test_workbench import dataset


class AdvancedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = Registry(self.tmp.name)
        self.patch = patch.object(api, "registry", self.registry)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.client = TestClient(api.app)

    def test_grid_search_trials_and_holdout(self):
        report = self.registry.train(dataset(), "label", "tuned", tune=True)
        self.assertEqual(len(report["trials"]), 9)
        for score in report["cv_macro_f1"].values():
            self.assertEqual(len(score["folds"]), 5)
            self.assertTrue(score["params"])
        self.assertEqual(report["winner"], max(report["cv_macro_f1"], key=lambda k: report["cv_macro_f1"][k]["mean"]))
        self.assertEqual(sum(map(sum,report["confusion_matrix"])), report["holdout"])
        self.assertEqual(report["tracking"]["status"], "disabled")

    def test_auth_fail_closed_public_benchmark_and_job(self):
        with patch.dict(os.environ, {"MODELFORGE_REQUIRE_AUTH":"1","MODELFORGE_API_TOKEN":""}):
            self.assertEqual(self.client.get("/api/registry").status_code,503)
        with patch.dict(os.environ, {"MODELFORGE_REQUIRE_AUTH":"1","MODELFORGE_API_TOKEN":"test-only-long-token"}):
            self.assertEqual(self.client.get("/api/registry").status_code,401)
            self.assertEqual(self.client.get("/api/monitor", headers={"Authorization":"Bearer wrong"}).status_code,401)
            self.assertEqual(self.client.post("/api/experiments",json={"name":"hidden","target":"label","csv":dataset()}).status_code,401)
            self.assertEqual(self.client.get("/metrics").status_code,200)
            self.assertTrue(self.client.get("/api/capabilities").json()["auth_required"])
            headers={"Authorization":"Bearer test-only-long-token"}
            payload={"name":"background","target":"label","csv":dataset(),"tune":False}
            result=self.client.post("/api/jobs",json=payload,headers=headers)
            self.assertEqual(result.status_code,202,result.text)
            jid=result.json()["id"]
            self.assertEqual(self.client.get(f"/api/jobs/{jid}").status_code,401)
            for _ in range(100):
                r=self.client.get(f"/api/jobs/{jid}",headers=headers).json()
                if r["status"]!="running": break
                time.sleep(.05)
            self.assertEqual(r["status"], "completed",r)
            self.assertEqual(len(r["report"]["trials"]),3)
            self.assertEqual(self.client.get("/api/registry",headers=headers).json()["models"][0]["id"],r["report"]["id"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency")
    def test_torch_clone_determinism_and_probabilities(self):
        x=np.asarray([[i, i*2] for i in range(40)],dtype=float)
        y=np.asarray(["A"]*20+["B"]*20)
        prototype=TorchClassifier(hidden=16,epochs=3)
        first=clone(prototype).fit(x,y)
        second=clone(prototype).fit(x,y)
        np.testing.assert_allclose(first.predict_proba(x),second.predict_proba(x))
        np.testing.assert_allclose(first.predict_proba(x).sum(axis=1),np.ones(len(x)),rtol=1e-6)
        report=self.registry.train(dataset(),"label","deep",tune=True,deep=True)
        self.assertIn("pytorch",report["cv_macro_f1"])
        self.assertEqual(len(report["trials"]),11)

    @unittest.skipUnless(importlib.util.find_spec("mlflow"), "optional MLflow dependency")
    def test_mlflow_real_run(self):
        from mlflow.tracking import MlflowClient
        uri="file://"+self.tmp.name+"/mlruns"
        with patch.dict(os.environ,{"MLFLOW_TRACKING_URI":uri,"MLFLOW_ALLOW_FILE_STORE":"true"}):
            report=self.registry.train(dataset(),"label","tracked",tune=False)
            self.assertEqual(report["tracking"]["status"],"logged",report["tracking"])
            run=MlflowClient(tracking_uri=uri).get_run(report["tracking"]["run_id"])
            self.assertEqual(run.info.status,"FINISHED")
            self.assertAlmostEqual(run.data.metrics["test_accuracy"],report["test_accuracy"])
            self.assertEqual(run.data.params["winner"],report["winner"])

    @unittest.skipUnless(os.getenv("MODELFORGE_TEST_POSTGRES"), "requires dedicated disposable PostgreSQL")
    def test_postgres_round_trip(self):
        dsn=os.environ["MODELFORGE_TEST_POSTGRES"]
        reg=Registry(self.tmp.name,dsn)
        result=reg.train(dataset(),"label","pg",tune=False)
        reg.promote(result["id"])
        self.assertEqual(reg.list()["active"],result["id"])
        self.assertEqual(reg.predict({"x":1,"z":2})["id"],result["id"])
        self.assertGreaterEqual(len(reg.monitor()),1)
