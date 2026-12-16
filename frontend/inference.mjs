// Pure, portable distance-weighted KNN. Training vectors are development-only.
export function predict(pixels, benchmark) {
  if (pixels.length !== 64 || pixels.some(p => !Number.isInteger(p) || p < 0 || p > 16)) throw Error("Expected 64 integer pixels in [0,16]");
  const nearest = benchmark.vectors.map((vector, i) => ({
    i, label: benchmark.labels[i], d: vector.reduce((sum, p, j) => sum + (p - pixels[j]) ** 2, 0)
  })).sort((a,b) => a.d-b.d || a.i-b.i).slice(0, benchmark.k);
  const zeros = nearest.some(n => n.d === 0);
  const votes = Array(10).fill(0);
  for (const n of nearest) votes[n.label] += zeros ? Number(n.d === 0) : 1/Math.sqrt(n.d);
  const total = votes.reduce((a,b) => a+b,0);
  return { prediction: votes.indexOf(Math.max(...votes)), scores: votes.map(v=>v/total) };
}
