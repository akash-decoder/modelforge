import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { predict } from "./inference.mjs";
const data = JSON.parse(readFileSync(new URL("../public/benchmark.json", import.meta.url)));
test("portable predictions reproduce all 360 frozen holdout predictions", () => {
  for (const sample of data.samples) assert.equal(predict(sample.pixels,data).prediction,sample.predicted,String(sample.index));
});
test("scores sum to one and invalid pixels fail", () => {
  assert.ok(Math.abs(predict(data.samples[0].pixels,data).scores.reduce((a,b)=>a+b,0)-1)<1e-12);
  assert.throws(()=>predict(Array(64).fill(17),data));
});
test("exported Iris evaluation includes 11 configurations and consistent holdout results", () => {
  const r = JSON.parse(readFileSync(new URL("../public/iris-experiment.json", import.meta.url)));
  assert.equal(r.trials.length, 11);
  assert.equal(r.holdout, 30);
  assert.equal(r.development+r.holdout, 150);
  assert.ok(Object.hasOwn(r.cv_macro_f1,"pytorch"));
  const winner=Object.entries(r.cv_macro_f1).sort((a,b)=>b[1].mean-a[1].mean)[0][0];
  assert.equal(r.winner,winner);
  assert.equal(r.confusion_matrix.flat().reduce((a,b)=>a+b,0),r.holdout);
  assert.ok(Math.abs(r.confusion_matrix.reduce((a,row,i)=>a+row[i],0)/r.holdout-r.test_accuracy)<1e-12);
});
