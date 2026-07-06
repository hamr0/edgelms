// POC: per-system log anomaly detection, ZERO training.
//
// Idea: the method (embed + distance-to-normal) is SHARED and frozen.
// The baseline ("what's normal HERE") is fit per system from its own log.
// Result: the SAME line can be normal on one system and anomalous on another.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { embed } from '../../shared/embed.js';
import { kNearestMeanDist, mean, stddev } from '../../shared/vec.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const K = 3;

function loadLines(name) {
  return readFileSync(join(HERE, 'sample-logs', name), 'utf8')
    .split('\n').map(l => l.trim()).filter(Boolean);
}

// Build a per-system detector: embed baseline, learn an adaptive band from the
// baseline's OWN self-distances (mean + 2σ). No labels, no training.
async function buildDetector(name, file) {
  const lines = loadLines(file);
  const vecs = await embed(lines);
  const selfDists = vecs.map((v, i) =>
    kNearestMeanDist(v, vecs.filter((_, j) => j !== i), K));
  const threshold = mean(selfDists) + 2 * stddev(selfDists);
  return {
    name,
    score: async (line) => kNearestMeanDist((await embed(line)), vecs, K),
    threshold,
  };
}

const TESTS = [
  'nightly batch job started',       // normal for A (it runs batches), novel for B
  'GET /api/orders 200 10ms',        // normal for A, novel-ish for B
  'checkout completed order=9001',   // normal for B, novel for A
  'auth failed 500 times from 10.0.0.9', // novel/alarming for BOTH
];

const bar = (d, t) => (d > t ? '🚩 ANOMALY' : '·  normal ');

const A = await buildDetector('System A (API + nightly batch)', 'systemA.log');
const B = await buildDetector('System B (user-facing app)', 'systemB.log');

console.log('\n  Log anomaly — shared method, per-system baseline (no training)\n');
console.log(`  band  A=${A.threshold.toFixed(3)}   B=${B.threshold.toFixed(3)}\n`);
console.log(`  ${'line'.padEnd(38)} ${'System A'.padEnd(20)} System B`);
console.log('  ' + '─'.repeat(78));
for (const line of TESTS) {
  const dA = await A.score(line), dB = await B.score(line);
  const cell = (d, det) => `${bar(d, det.threshold)} (${d.toFixed(3)})`;
  console.log(`  ${line.padEnd(38)} ${cell(dA, A).padEnd(20)} ${cell(dB, B)}`);
}
console.log('\n  ↑ Same line, different verdict — the baseline is the system\'s personality.\n');
