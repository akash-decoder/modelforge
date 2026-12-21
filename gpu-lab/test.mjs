// Run "python prepare.py" first, then "node --test test.mjs" with Node 22+.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { N, M, D, cpu, nearest, vote } from "./site/compute.js";
const bytes = readFileSync(new URL("./site/digits.bin", import.meta.url));
const db = bytes.subarray(0, N * D),
  labels = bytes.subarray(N * D, N * 65);
test("Reproduce all held-out predictions", () => {
  let hits = 0;
  const q = new Uint8Array(M * D);
  for (let i = 0; i < M; i++)
    q.set(bytes.subarray(N * 65 + i * 66, N * 65 + i * 66 + D), i * D);
  const distances = cpu(q, db);
  assert.equal(distances.length, 517320);
  for (let i = 0; i < M; i++) {
    const row = distances.subarray(i * N, (i + 1) * N);
    const guess = vote(nearest(row, 3), labels).value;
    assert.equal(guess, bytes[N * 65 + i * 66 + 65]);
    hits += Number(guess === bytes[N * 65 + i * 66 + 64]);
  }
  assert.equal(hits, 355);
});
test("Distance ties use training order and vote ties use the smallest digit", () => {
  assert.deepEqual(nearest(new Uint32Array([2, 1, 1, 1]), 2), [1, 2]);
  assert.deepEqual(vote([0, 1, 2], [9, 4, 2]), { value: 2, count: 1 });
});
test("Opposite pixel extremes and identical inputs", () => {
  const q = new Uint8Array(2 * D);
  q.fill(16, D);
  const result = cpu(q, new Uint8Array(N * D));
  assert.ok(result.slice(0, N).every((x) => x === 0));
  assert.ok(result.slice(N).every((x) => x === 16384));
});
