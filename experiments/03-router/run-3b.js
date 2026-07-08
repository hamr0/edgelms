// Experiment #3b — is the router's tiny edge over random (AUC 0.545) real DIFFICULTY
// sensing, or just TASK-GENRE clustering? Hold genre constant: run the same
// nearest-prototype difficulty router WITHIN a single benchmark. If AUC ~ 0.50 inside
// one task, difficulty is invisible to the embedder and #3's edge was genre.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';
import { centroid, cosine } from '../../shared/vec.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const N_PROTO = 12, TARGETS = ['grade-school-math', 'hellaswag'], MAX_TEST = 1500;

async function embedBatched(texts, size = 128) {
  const ex = await getEmbedder(); const out = [];
  for (let i = 0; i < texts.length; i += size) out.push(...(await ex(texts.slice(i, i + size), { pooling: 'mean', normalize: true })).tolist());
  return out;
}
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
function rocAuc(scores, isPos) {
  const idx = scores.map((s, i) => [s, i]).sort((a, b) => a[0] - b[0]);
  const ranks = new Array(scores.length);
  for (let i = 0; i < idx.length;) {
    let j = i; while (j < idx.length && idx[j][0] === idx[i][0]) j++;
    const r = (i + j - 1) / 2 + 1;
    for (let k = i; k < j; k++) ranks[idx[k][1]] = r; i = j;
  }
  let rp = 0, nP = 0, nN = 0;
  for (let i = 0; i < scores.length; i++) { if (isPos[i]) { rp += ranks[i]; nP++; } else nN++; }
  return (rp - nP * (nP + 1) / 2) / (nP * nN);
}
const pct = x => (100 * x).toFixed(1) + '%';

const all = parseCsv(readFileSync(join(HERE, 'data', 'router.csv'), 'utf8'))
  .map(r => ({ ...r, escalate: r.small_correct === '0', len: r.prompt.length }));

console.log('\n  EXPERIMENT #3b — difficulty routing WITHIN one benchmark (genre held constant)\n');
const summary = [];
for (const bench of TARGETS) {
  const rows = all.filter(r => r.eval_name === bench);
  const test0 = rows.filter((_, i) => i % 3 === 0);
  const stride = Math.max(1, Math.ceil(test0.length / MAX_TEST));
  const test = test0.filter((_, i) => i % stride === 0);
  const train = rows.filter((_, i) => i % 3 !== 0);
  const locP = train.filter(r => !r.escalate).filter((_, i) => i % 17 === 0).slice(0, N_PROTO);
  const escP = train.filter(r => r.escalate).filter((_, i) => i % 17 === 0).slice(0, N_PROTO);
  if (locP.length < N_PROTO || escP.length < N_PROTO) { console.log(`  ${bench}: too few of one class (loc ${locP.length}, esc ${escP.length}) — skip\n`); continue; }

  const locC = centroid(await embedBatched(locP.map(r => r.prompt)));
  const escC = centroid(await embedBatched(escP.map(r => r.prompt)));
  const tv = await embedBatched(test.map(r => r.prompt));
  const isPos = test.map(r => r.escalate);
  const mAuc = rocAuc(tv.map(v => cosine(v, escC) - cosine(v, locC)), isPos);
  const lAuc = rocAuc(test.map(r => r.len), isPos);
  const base = isPos.filter(Boolean).length / test.length;

  console.log(`  ── ${bench} ──`);
  console.log(`  test ${test.length} · escalate base rate ${pct(base)}`);
  console.log(`  EMBEDDER ROC-AUC ${mAuc.toFixed(3)}   ·   length ROC-AUC ${lAuc.toFixed(3)}   (0.500 = random)\n`);
  summary.push({ bench, mAuc });
}

console.log('  ── VERDICT ──');
const allNearRandom = summary.every(s => s.mAuc < 0.60);
for (const s of summary) console.log(`  ${s.bench.padEnd(20)} AUC ${s.mAuc.toFixed(3)}  ${s.mAuc < 0.55 ? '(~random)' : ''}`);
console.log(`\n  >>> ${allNearRandom
  ? 'CONFIRMED — within a fixed genre the embedder is ~random on difficulty. #3\'s 0.545 was task-genre, not difficulty sensing. Difficulty is invisible to the frozen embedder.'
  : 'Some within-genre signal exists — the embedder reads more than genre here.'}`);
console.log('');
