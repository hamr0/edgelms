// Nearest-prototype classifier — the whole "training" is: average a handful of
// labeled example vectors per class. Reused by BOTH command-anomaly and router,
// which is the point: one embedder + swapped prototypes = a different job.
import { embed } from './embed.js';
import { centroid, cosine } from './vec.js';

// labeledExamples: { classA: ["ex", ...], classB: ["ex", ...] }
export async function buildPrototypes(labeledExamples) {
  const protos = {};
  for (const [label, examples] of Object.entries(labeledExamples)) {
    protos[label] = centroid(await embed(examples));
  }
  return protos;
}

export async function classify(text, protos) {
  const v = await embed(text);
  const scored = Object.entries(protos)
    .map(([label, c]) => ({ label, score: cosine(v, c) }))
    .sort((a, b) => b.score - a.score);
  const [top, second] = scored;
  return {
    label: top.label,
    confidence: top.score,
    margin: top.score - (second ? second.score : 0), // how decisive
    scored,
  };
}
