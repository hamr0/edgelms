// Experiment #3 — The router: can a frozen embedding of the QUERY TEXT predict whether
// the small local model will fail, so we escalate only the hard ones to the frontier LLM?
// Real data: RouterBench (per-query correctness). ZERO training.
//
// Riskiest assumption: difficulty is visible on the surface of the query. A short prompt
// can be brutally hard, so this may genuinely fail — that's the point of testing it.
//
// Label (real outcome, not authored): escalate <=> SMALL model (Mistral-7B) got it wrong.
// Method: nearest-prototype — a dozen "local-ok" + a dozen "escalate" example queries ->
//   centroids -> margin = cos(escalate) - cos(local-ok). Threshold-free ROC/PR-AUC on test.
// Cheap rivals: (1) prompt LENGTH ("escalate long prompts"); (2) "always escalate" floor.
//
// Pre-registered FAIL: embedder ROC-AUC <= length-heuristic ROC-AUC (adds nothing over
// "long = hard"), OR embedder ROC-AUC < 0.60 (can't sense difficulty at all).
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';
import { centroid, cosine } from '../../shared/vec.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const N_PROTO = 12;          // a dozen examples per class — the Rung-0 budget
const TEST_STRIDE = 7;       // deterministic ~1/7 test sample (keeps runtime sane)
const PROTO_STRIDE = 101;    // deterministic prototype pick from the train remainder

async function embedBatched(texts, size = 128) {
  const ex = await getEmbedder(); const out = [];
  for (let i = 0; i < texts.length; i += size) out.push(...(await ex(texts.slice(i, i + size), { pooling: 'mean', normalize: true })).tolist());
  return out;
}

// minimal CSV parse (quoted fields may contain commas; prompt is the last field)
function parseCsv(text) {
  const rows = [];
  for (const raw of text.split('\n')) {
    const line = raw.replace(/\r$/, ''); if (!line) continue;
    const f = []; let cur = '', inQ = false;
    for (let i = 0; i < line.length; i++) {
      const c = line[i];
      if (inQ) { if (c === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else inQ = false; } else cur += c; }
      else { if (c === '"') inQ = true; else if (c === ',') { f.push(cur); cur = ''; } else cur += c; }
    }
    f.push(cur); rows.push(f);
  }
  const h = rows[0];
  return rows.slice(1).map(r => Object.fromEntries(h.map((k, i) => [k, r[i] ?? ''])));
}

// ---- threshold-free metrics ----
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
const pct = x => (100 * x).toFixed(1) + '%';

// ===================== load + deterministic split =====================
const all = parseCsv(readFileSync(join(HERE, 'data', 'router.csv'), 'utf8'))
  .map(r => ({ ...r, escalate: r.small_correct === '0', len: r.prompt.length }));

const test = all.filter((_, i) => i % TEST_STRIDE === 0);
const train = all.filter((_, i) => i % TEST_STRIDE !== 0);
// prototypes: strided pick from train, split by label
const trainLocal = train.filter(r => !r.escalate);
const trainEsc   = train.filter(r => r.escalate);
const localProto = trainLocal.filter((_, i) => i % PROTO_STRIDE === 0).slice(0, N_PROTO);
const escProto   = trainEsc.filter((_, i) => i % PROTO_STRIDE === 0).slice(0, N_PROTO);

const baseRate = test.filter(r => r.escalate).length / test.length;
console.log('\n  EXPERIMENT #3 — router: predict small-model failure from query text (zero training)\n');
console.log(`  dataset     ${all.length} RouterBench prompts  ·  small=Mistral-7B, large=GPT-4`);
console.log(`  prototypes  ${localProto.length} local-ok + ${escProto.length} escalate (from train)`);
console.log(`  test        ${test.length} prompts  ·  escalate base rate ${pct(baseRate)}\n`);

// ===================== embed + score =====================
const t0 = performance.now();
const localC = centroid(await embedBatched(localProto.map(r => r.prompt)));
const escC   = centroid(await embedBatched(escProto.map(r => r.prompt)));
const testVecs = await embedBatched(test.map(r => r.prompt));
const embedMs = performance.now() - t0;

const isPos = test.map(r => r.escalate);
const modelScore = testVecs.map(v => cosine(v, escC) - cosine(v, localC));  // higher = escalate
const lenScore   = test.map(r => r.len);                                    // longer = escalate (rival)

const mAuc = rocAuc(modelScore, isPos), mAp = avgPrecision(modelScore, isPos);
const lAuc = rocAuc(lenScore, isPos),   lAp = avgPrecision(lenScore, isPos);

console.log('  ── RESULTS (threshold-free) ──');
console.log(`  EMBEDDER (query -> escalate margin)   ROC-AUC ${mAuc.toFixed(3)}  PR-AUC ${mAp.toFixed(3)}`);
console.log(`  RIVAL: prompt length                  ROC-AUC ${lAuc.toFixed(3)}  PR-AUC ${lAp.toFixed(3)}`);
console.log(`  FLOOR: always-escalate                PR-AUC ${baseRate.toFixed(3)} (= base rate)\n`);

// ===================== verdict vs pre-registered fail =====================
const beatsLength = mAuc > lAuc;
const sensesDifficulty = mAuc >= 0.60;
const failed = !beatsLength || !sensesDifficulty;
console.log('  ── VERDICT (pre-registered) ──');
console.log(`  (a) beats the length heuristic?     ${beatsLength ? 'YES' : 'NO'}  (embedder ${mAuc.toFixed(3)} vs length ${lAuc.toFixed(3)})`);
console.log(`  (b) senses difficulty (AUC>=0.60)?  ${sensesDifficulty ? 'YES' : 'NO'}  (${mAuc.toFixed(3)})`);
console.log(`\n  >>> ${failed
  ? 'FAIL — query-text difficulty is not (usefully) embeddable at Rung 0; the router needs more than the prompt surface.'
  : 'PASS — the embedder reads difficulty off the query well enough to route, beating the cheap length rival.'}`);
console.log(`\n  cost: embedded ${localProto.length + escProto.length + test.length} prompts in ${(embedMs / 1000).toFixed(1)}s\n`);
