// Tiny vector helpers. Vectors from embed() are L2-normalized,
// so cosine similarity is just the dot product.

export function cosine(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

// distance in [0, 2]; 0 = identical direction
export function distance(a, b) {
  return 1 - cosine(a, b);
}

// Mean vector of a set, re-normalized so it stays on the unit sphere.
export function centroid(vectors) {
  const d = vectors[0].length;
  const c = new Array(d).fill(0);
  for (const v of vectors) for (let i = 0; i < d; i++) c[i] += v[i];
  let mag = 0;
  for (let i = 0; i < d; i++) { c[i] /= vectors.length; mag += c[i] * c[i]; }
  mag = Math.sqrt(mag) || 1;
  for (let i = 0; i < d; i++) c[i] /= mag;
  return c;
}

// Mean distance from v to its k nearest neighbors in `set`.
// This is the anomaly score: far from your k nearest normals = novel.
export function kNearestMeanDist(v, set, k) {
  const dists = set.map(u => distance(v, u)).sort((a, b) => a - b);
  const kk = Math.min(k, dists.length);
  let s = 0;
  for (let i = 0; i < kk; i++) s += dists[i];
  return s / kk;
}

export function mean(xs) {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

export function stddev(xs) {
  const m = mean(xs);
  return Math.sqrt(mean(xs.map(x => (x - m) ** 2)));
}
