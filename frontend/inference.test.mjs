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
