import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import api
from workbench import Registry, parse_csv

def dataset(offset=0):
    return "x,z,label\n" + "\n".join(f"{i+offset},{'' if i==1 else i*2},{'A' if i<20 else 'B'}" for i in range(40))

class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.registry = Registry(self.tmp.name)
        self.patch = patch.object(api, "registry", self.registry)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.client = TestClient(api.app)

    def test_csv_validation(self):
        for content in ["x,label\n0,A\n1,B", dataset().replace("x,z,label","x,x,label"), dataset().replace("0,0,A","inf,0,A"), dataset().replace("0,0,A","0,A")]:
            with self.subTest(content=content[:25]):
                with self.assertRaises(ValueError):
                    parse_csv(content, "label")
        X,y,features = parse_csv(dataset(),"label")
        self.assertEqual(X.shape,(40,2))
        self.assertEqual(features,["x","z"])

    def test_experiment_versioning_monitoring_and_rollback(self):
        def train(name, data):
            response = self.client.post("/api/experiments",json={"name":name,"target":"label","csv":data})
            self.assertEqual(response.status_code,201,response.text)
            result = response.json()
            self.assertEqual(result["development"]+result["holdout"],40)
            self.assertEqual(result["winner"],max(result["cv_macro_f1"],key=lambda k:result["cv_macro_f1"][k]["mean"]))
            self.assertEqual(sum(map(sum,result["confusion_matrix"])),result["holdout"])
            return result["id"]
        a = train("first",dataset())
        b = train("second",dataset(5))
        self.assertNotEqual(a,b)
        self.assertEqual(self.client.post("/api/inference",json={"features":{"x":0,"z":0}}).status_code,422)
        for version in (a,b,a):
            result=self.client.post(f"/api/registry/{version}/promote")
            self.assertEqual(result.json()["active"],version)
        result=self.client.post("/api/inference",json={"features":{"x":100,"z":0}})
        self.assertEqual(result.status_code,200,result.text)
        self.assertTrue(result.json()["outside_range"])
        self.assertEqual(result.json()["id"],a)
        self.assertAlmostEqual(sum(result.json()["scores"].values()),1)
        self.assertEqual(self.client.post("/api/inference",json={"features":{"x":0}}).status_code,422)
        self.assertEqual(self.client.get("/api/monitor").json()[0]["outside_range"],1)
        self.assertEqual(Registry(self.tmp.name).list()["active"],a)
        self.assertEqual(self.client.post("/api/registry/not-a-model/promote").status_code,404)
