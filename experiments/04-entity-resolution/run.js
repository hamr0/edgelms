// Experiment #4 — Entity resolution ("are these two records the same thing?") on REAL
// labeled benchmarks (ER-Magellan: Amazon-Google = Structured, Abt-Buy = Textual), ZERO training.
//
// Riskiest assumption under test:
//   "cos(embed(recordA), embed(recordB)) + ONE threshold separates same-entity from
//    different-entity pairs — and beats cheap fuzzy string matching."
//
// Method: strip the "COL field VAL value" scaffolding to natural record text, embed each
// side, score a pair by cosine similarity. Rival = token Jaccard on the same text (the
// cheap layer). Threshold-FREE ROC/PR-AUC for both (no threshold to game) + an operating
// point at the F1-maximizing threshold chosen on VALID, applied to TEST (no test tuning).
//
// Pre-registered FAIL (per dataset): cosine PR-AUC <= Jaccard PR-AUC => embedder adds
// nothing there. If it loses on BOTH datasets, the embedder has no ER niche.
// Prediction: Structured -> Jaccard competitive/wins; Textual -> embeddings win.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';
import { cosine } from '../../shared/vec.js';

const HERE = dirname(fileURLToPath(import.meta.url));

async function embedBatched(texts, size = 128) {
  const ex = await getEmbedder(); const out = [];
  for (let i = 0; i < texts.length; i += size) out.push(...(await ex(texts.slice(i, i + size), { pooling: 'mean', normalize: true })).tolist());
  return out;
}

// "COL name VAL sony bravia COL price VAL 24.99" -> "sony bravia 24.99"
const toText = (rec) => rec.replace(/COL\s+\S+\s+VAL/g, ' ').replace(/\s+/g, ' ').trim();
const tokens = (s) => new Set(toText(s).toLowerCase().split(/\s+/).filter(Boolean));

function jaccard(a, b) {
  const A = tokens(a), B = tokens(b);
  if (A.size === 0 && B.size === 0) return 1;
  let inter = 0; for (const t of A) if (B.has(t)) inter++;
  return inter / (A.size + B.size - inter || 1);
}

function loadPairs(file) {
  return readFileSync(join(HERE, 'data', file), 'utf8').split('\n').filter(Boolean).map(line => {
    const p = line.split('\t');
    return { left: p[0], right: p[1], label: Number(p[p.length - 1]) };  // 1 = same entity
  });
}

// ---------- threshold-free metrics ----------
function rocAuc(scores, isPos) {
  const idx = scores.map((s, i) => [s, i]).sort((a, b) => a[0] - b[0]);
  const ranks = new Array(scores.length);
  for (let i = 0; i < idx.length;) {
    let j = i; while (j < idx.length && idx[j][0] === idx[i][0]) j++;
    const r = (i + j - 1) / 2 + 1;
    for (let k = i; k < j; k++) ranks[idx[k][1]] = r; i = j;
  }
  let rankPosSum = 0, nPos = 0, nNeg = 0;
  for (let i = 0; i < scores.length; i++) { if (isPos[i]) { rankPosSum += ranks[i]; nPos++; } else nNeg++; }
  return (rankPosSum - nPos * (nPos + 1) / 2) / (nPos * nNeg);
}
function avgPrecision(scores, isPos) {
  const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
  const nPos = isPos.filter(Boolean).length; let tp = 0, fp = 0, ap = 0;
  for (const [, i] of order) { if (isPos[i]) { tp++; ap += tp / (tp + fp); } else fp++; }
  return ap / nPos;
}
function f1At(scores, isPos, thr) {
  let tp = 0, fp = 0, fn = 0;
  for (let i = 0; i < scores.length; i++) {
    const pred = scores[i] >= thr;
    if (pred && isPos[i]) tp++; else if (pred && !isPos[i]) fp++; else if (!pred && isPos[i]) fn++;
  }
  const precision = tp / (tp + fp || 1), recall = tp / (tp + fn || 1);
  return { precision, recall, f1: 2 * precision * recall / (precision + recall || 1) };
}
// choose the threshold that maximizes F1 on the VALID scores (honest — no test tuning)
function bestThreshold(scores, isPos) {
  const cands = [...new Set(scores)].sort((a, b) => a - b);
  let best = { thr: 0.5, f1: -1 };
  for (const thr of cands) { const { f1 } = f1At(scores, isPos, thr); if (f1 > best.f1) best = { thr, f1 }; }
  return best.thr;
}
const pct = x => (100 * x).toFixed(1) + '%';

// ---------- one dataset ----------
async function run(name, kind, validFile, testFile) {
  const valid = loadPairs(validFile), test = loadPairs(testFile);
  const all = [...valid, ...test];

  // embed every distinct side once, then look up (records repeat across pairs)
  const uniq = [...new Set(all.flatMap(p => [p.left, p.right]))];
  const vecs = new Map();
  const embedded = await embedBatched(uniq.map(toText));
  uniq.forEach((r, i) => vecs.set(r, embedded[i]));

  const cosScore = p => cosine(vecs.get(p.left), vecs.get(p.right));
  const jacScore = p => jaccard(p.left, p.right);

  const vIsPos = valid.map(p => p.label === 1), tIsPos = test.map(p => p.label === 1);
  const vCos = valid.map(cosScore), tCos = test.map(cosScore);
  const vJac = valid.map(jacScore), tJac = test.map(jacScore);

  // threshold-free (on TEST)
  const cosAuc = rocAuc(tCos, tIsPos), cosAp = avgPrecision(tCos, tIsPos);
  const jacAuc = rocAuc(tJac, tIsPos), jacAp = avgPrecision(tJac, tIsPos);
  // operating point: threshold picked on VALID, scored on TEST
  const cosThr = bestThreshold(vCos, vIsPos), jacThr = bestThreshold(vJac, vIsPos);
  const cosF1 = f1At(tCos, tIsPos, cosThr), jacF1 = f1At(tJac, tIsPos, jacThr);

  console.log(`  ── ${name}  (${kind}) ──`);
  console.log(`  test ${test.length} pairs · ${tIsPos.filter(Boolean).length} matches (${pct(tIsPos.filter(Boolean).length / test.length)})`);
  console.log(`  EMBEDDER (cosine)   ROC-AUC ${cosAuc.toFixed(3)}  PR-AUC ${cosAp.toFixed(3)}  ·  @thr ${cosThr.toFixed(3)}(valid)  P ${pct(cosF1.precision)} R ${pct(cosF1.recall)} F1 ${cosF1.f1.toFixed(3)}`);
  console.log(`  RIVAL (Jaccard)     ROC-AUC ${jacAuc.toFixed(3)}  PR-AUC ${jacAp.toFixed(3)}  ·  @thr ${jacThr.toFixed(3)}(valid)  P ${pct(jacF1.precision)} R ${pct(jacF1.recall)} F1 ${jacF1.f1.toFixed(3)}`);
  const win = cosAp > jacAp;
  console.log(`  -> embedder ${win ? 'WINS' : 'does NOT beat'} the cheap rival here  (PR-AUC ${cosAp.toFixed(3)} vs ${jacAp.toFixed(3)})\n`);
  return { name, kind, cosAp, jacAp, win };
}

// ===================== run =====================
const t0 = performance.now();
console.log('\n  EXPERIMENT #4 — entity resolution on real ER-Magellan benchmarks (zero training)\n');
const results = [];
results.push(await run('Amazon-Google', 'Structured', 'amazon-google.valid.txt', 'amazon-google.test.txt'));
results.push(await run('Abt-Buy', 'Textual', 'abt-buy.valid.txt', 'abt-buy.test.txt'));

console.log('  ── VERDICT (pre-registered: cosine PR-AUC > Jaccard PR-AUC?) ──');
for (const r of results) console.log(`  ${r.name.padEnd(14)} (${r.kind.padEnd(10)})  ${r.win ? 'embedder WINS' : 'rival wins/ties'}`);
const anyWin = results.some(r => r.win);
console.log(`\n  >>> ${anyWin ? 'Embedder has a real ER niche (at least one dataset). Where it wins vs the cheap rival is the finding.'
                            : 'FAIL — cheap Jaccard matches or beats the embedder on BOTH; no ER niche for the model.'}`);
console.log(`\n  cost: total ${((performance.now() - t0) / 1000).toFixed(1)}s\n`);
