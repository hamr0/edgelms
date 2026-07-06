// Experiment #1 — Log anomaly on REAL Loghub data (BGL sample).
//
// Riskiest assumption under test:
//   "An off-the-shelf embedder + a normal-only baseline flags the truly novel
//    line WITHOUT drowning in false alarms."
//
// Fail conditions (pre-registered):
//   (a) It can't beat a trivial 'new-template' rule  -> don't use the model here.
//   (b) False-positive rate at usable recall is too high to action.
//
// Honesty guards:
//   - We embed ONLY the message text (col 7+), never the label / IDs / timestamps.
//   - We compare against a dumb template-novelty rule (the cheap layer).
//   - We report threshold-FREE metrics (ROC-AUC, PR-AUC) so we can't cherry-pick.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';
import { cosine, mean, stddev } from '../../shared/vec.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const K = 5;                    // neighbors for the anomaly score
const BASELINE_STRIDE = 6;      // every 6th normal line -> representative, reproducible baseline

// ---- parse BGL: label + message only (drop IDs/timestamps to avoid leakage) ----
function loadBGL() {
  const raw = readFileSync(join(HERE, 'data', 'BGL_2k.log'), 'utf8').split('\n');
  const rows = [];
  for (const line of raw) {
    const t = line.split(/\s+/);
    if (t.length < 8) continue;
    const label = t[0] === '-' ? 'normal' : 'anomaly';
    const message = t.slice(6).join(' ').trim();   // col 7+ = the human-readable event
    if (message) rows.push({ label, message });
  }
  return rows;
}

// template = message with every digit-bearing token masked (Drain-lite)
const templateOf = (msg) =>
  msg.split(/\s+/).map(tok => (/\d/.test(tok) ? '<*>' : tok)).join(' ');

// ---- embedding in batches (measure, don't guess, the cost) ----
async function embedBatched(texts, size = 128) {
  const extractor = await getEmbedder();
  const out = [];
  for (let i = 0; i < texts.length; i += size) {
    const chunk = texts.slice(i, i + size);
    const res = await extractor(chunk, { pooling: 'mean', normalize: true });
    out.push(...res.tolist());
  }
  return out;
}

// anomaly score = mean cosine-distance to the K nearest baseline (normal) vectors
function knnScore(v, baseline, k) {
  const d = baseline.map(u => 1 - cosine(v, u)).sort((a, b) => a - b);
  const kk = Math.min(k, d.length);
  let s = 0; for (let i = 0; i < kk; i++) s += d[i];
  return s / kk;
}

// ---- threshold-free metrics ----
function rocAuc(scores, isPos) {
  // Mann-Whitney: prob a random positive scores above a random negative
  const idx = scores.map((s, i) => [s, i]).sort((a, b) => a[0] - b[0]);
  const ranks = new Array(scores.length);
  for (let i = 0; i < idx.length;) {          // average ranks for ties
    let j = i;
    while (j < idx.length && idx[j][0] === idx[i][0]) j++;
    const r = (i + j - 1) / 2 + 1;
    for (let k = i; k < j; k++) ranks[idx[k][1]] = r;
    i = j;
  }
  let rankPosSum = 0, nPos = 0, nNeg = 0;
  for (let i = 0; i < scores.length; i++) {
    if (isPos[i]) { rankPosSum += ranks[i]; nPos++; } else nNeg++;
  }
  return (rankPosSum - nPos * (nPos + 1) / 2) / (nPos * nNeg);
}

function avgPrecision(scores, isPos) {   // PR-AUC (area under precision-recall)
  const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
  const nPos = isPos.filter(Boolean).length;
  let tp = 0, fp = 0, ap = 0;
  for (const [, i] of order) {
    if (isPos[i]) { tp++; ap += tp / (tp + fp); }
    else fp++;
  }
  return ap / nPos;
}

// precision/recall/F1/FP for a binary flag array
function prf(flags, isPos) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < flags.length; i++) {
    if (flags[i] && isPos[i]) tp++;
    else if (flags[i] && !isPos[i]) fp++;
    else if (!flags[i] && isPos[i]) fn++;
    else tn++;
  }
  const precision = tp / (tp + fp || 1);
  const recall = tp / (tp + fn || 1);
  const f1 = 2 * precision * recall / (precision + recall || 1);
  const fpRate = fp / (fp + tn || 1);
  return { tp, fp, fn, tn, precision, recall, f1, fpRate };
}

// smallest FP rate achieving >= targetRecall, by sweeping the score threshold
function fpRateAtRecall(scores, isPos, targetRecall) {
  const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
  const nPos = isPos.filter(Boolean).length;
  const nNeg = isPos.length - nPos;
  let tp = 0, fp = 0;
  for (const [, i] of order) {
    if (isPos[i]) tp++; else fp++;
    if (tp / nPos >= targetRecall) return { fpRate: fp / nNeg, precision: tp / (tp + fp), recall: tp / nPos };
  }
  return { fpRate: 1, precision: nPos / (nPos + nNeg), recall: 1 };
}

const pct = x => (100 * x).toFixed(1) + '%';

// ===================== run =====================
const t0 = performance.now();
const rows = loadBGL();

// split: baseline = strided sample of NORMAL only; test = everything else
const normals = rows.filter(r => r.label === 'normal');
const anomalies = rows.filter(r => r.label === 'anomaly');
const baseline = normals.filter((_, i) => i % BASELINE_STRIDE === 0);
const baselineSet = new Set(baseline);
const testNormals = normals.filter(r => !baselineSet.has(r));
const test = [...testNormals, ...anomalies];
const isPos = test.map(r => r.label === 'anomaly');

console.log('\n  EXPERIMENT #1 — log anomaly on real Loghub BGL sample\n');
console.log(`  dataset     ${rows.length} lines  ·  ${normals.length} normal  ·  ${anomalies.length} anomaly (${pct(anomalies.length / rows.length)})`);
console.log(`  baseline    ${baseline.length} normal lines (every ${BASELINE_STRIDE}th)`);
console.log(`  test set    ${test.length} lines  ·  ${testNormals.length} normal  ·  ${anomalies.length} anomaly\n`);

// ---- embed ----
const tEmbed = performance.now();
const baseVecs = await embedBatched(baseline.map(r => r.message));
const testVecs = await embedBatched(test.map(r => r.message));
const embedMs = performance.now() - tEmbed;

// ---- EMBEDDING DETECTOR ----
const scores = testVecs.map(v => knnScore(v, baseVecs, K));

// adaptive threshold from baseline's OWN self-distances (mean + 2σ) — what the POC used
const selfDist = baseVecs.map((v, i) => knnScore(v, baseVecs.filter((_, j) => j !== i), K));
const thr = mean(selfDist) + 2 * stddev(selfDist);

const auc = rocAuc(scores, isPos);
const ap = avgPrecision(scores, isPos);
const atThr = prf(scores.map(s => s > thr), isPos);
const at90 = fpRateAtRecall(scores, isPos, 0.90);

// ---- TRIVIAL RIVAL: template novelty ----
const seenTemplates = new Set(baseline.map(r => templateOf(r.message)));
const tmplFlags = test.map(r => !seenTemplates.has(templateOf(r.message)));
const tmpl = prf(tmplFlags, isPos);

const totalMs = performance.now() - t0;

// ---- report ----
console.log('  ── EMBEDDING DETECTOR (all-MiniLM-L6-v2, zero training) ──');
console.log(`  ROC-AUC            ${auc.toFixed(3)}   (0.5 = random, 1.0 = perfect)`);
console.log(`  PR-AUC (AP)        ${ap.toFixed(3)}   (baseline rate = ${(anomalies.length / test.length).toFixed(3)})`);
console.log(`  @ adaptive thr     P ${pct(atThr.precision)}  R ${pct(atThr.recall)}  F1 ${atThr.f1.toFixed(3)}  · FP ${atThr.fp}/${atThr.fp + atThr.tn} (${pct(atThr.fpRate)})`);
console.log(`  @ 90% recall       FP rate ${pct(at90.fpRate)}  ·  precision ${pct(at90.precision)}`);
console.log('');
console.log('  ── TRIVIAL RIVAL: "unseen template" rule (the cheap layer) ──');
console.log(`  P ${pct(tmpl.precision)}  R ${pct(tmpl.recall)}  F1 ${tmpl.f1.toFixed(3)}  · FP ${tmpl.fp}/${tmpl.fp + tmpl.tn} (${pct(tmpl.fpRate)})`);
console.log('');

// ---- verdict against pre-registered fail conditions ----
const beatsRule = ap > 0 && atThr.f1 > tmpl.f1;
console.log('  ── VERDICT ──');
console.log(`  (a) beats trivial template rule?   ${beatsRule ? 'YES' : 'NO'}  (F1 ${atThr.f1.toFixed(3)} vs ${tmpl.f1.toFixed(3)})`);
console.log(`  (b) FP rate actionable @90% recall? ${at90.fpRate <= 0.05 ? 'YES' : 'NO'}  (${pct(at90.fpRate)}; want <=5%)`);
console.log(`\n  cost: embedded ${baseline.length + test.length} lines in ${(embedMs / 1000).toFixed(1)}s · total ${(totalMs / 1000).toFixed(1)}s\n`);
