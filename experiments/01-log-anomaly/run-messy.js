// Experiment #1b — messy free-text log (Mac syslog), "see the patterns".
//
// Mac has NO anomaly labels, so this does NOT measure detection recall.
// It measures the two things the messy-log thesis actually claims:
//   1. The dumb "unseen-template" rule FALLS APART on messy text — it flags a
//      huge fraction of perfectly NORMAL lines (cries wolf) as line-shapes multiply.
//   2. The embedder groups semantically-similar lines that have DIFFERENT
//      templates — patterns a template rule is blind to.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';
import { cosine, mean, stddev } from '../../shared/vec.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const K = 5, STRIDE = 6;
const templateOf = (m) => m.split(/\s+/).map(t => (/\d/.test(t) ? '<*>' : t)).join(' ');
const pct = x => (100 * x).toFixed(1) + '%';

async function embedBatched(texts, size = 128) {
  const ex = await getEmbedder();
  const out = [];
  for (let i = 0; i < texts.length; i += size) out.push(...(await ex(texts.slice(i, i + size), { pooling: 'mean', normalize: true })).tolist());
  return out;
}
function knnScore(v, base, k) {
  const d = base.map(u => 1 - cosine(v, u)).sort((a, b) => a - b);
  let s = 0; for (let i = 0; i < Math.min(k, d.length); i++) s += d[i];
  return s / Math.min(k, d.length);
}
// template-rule false-alarm rate: fraction of held-out NORMAL lines with an unseen shape
function templateFalseAlarm(lines) {
  const base = lines.filter((_, i) => i % STRIDE === 0);
  const held = lines.filter((_, i) => i % STRIDE !== 0);
  const seen = new Set(base.map(templateOf));
  return held.filter(l => !seen.has(templateOf(l))).length / held.length;
}

// ---- load ----
const mac = readFileSync(join(HERE, 'data', 'mac_content.txt'), 'utf8').split('\n').map(s => s.trim()).filter(Boolean);
const bglNormals = readFileSync(join(HERE, 'data', 'BGL_2k.log'), 'utf8').split('\n')
  .map(l => l.split(/\s+/)).filter(t => t.length >= 8 && t[0] === '-').map(t => t.slice(6).join(' ').trim());

console.log('\n  EXPERIMENT #1b — messy free-text (Mac syslog), pattern discovery\n');
console.log(`  messiness   Mac ${new Set(mac.map(templateOf)).size} shapes / ${mac.length}   vs   BGL ${new Set(bglNormals.map(templateOf)).size} shapes / ${bglNormals.length}\n`);

// ---- 1. does the cheap rule cry wolf on NORMAL messy traffic? ----
console.log('  ── 1. "unseen-template" rule: false alarms on NORMAL lines ──');
console.log(`  BGL  (structured):   ${pct(templateFalseAlarm(bglNormals))} of normal lines flagged`);
console.log(`  Mac  (messy):        ${pct(templateFalseAlarm(mac))} of normal lines flagged   <- the rule breaks here\n`);

// ---- embed all Mac lines once ----
const t0 = performance.now();
const vecs = await embedBatched(mac);
const baseIdx = mac.map((_, i) => i).filter(i => i % STRIDE === 0);
const heldIdx = mac.map((_, i) => i).filter(i => i % STRIDE !== 0);
const baseVecs = baseIdx.map(i => vecs[i]);

// ---- 2. is the embedder calmer on the same normal traffic? ----
const selfD = baseVecs.map((v, i) => knnScore(v, baseVecs.filter((_, j) => j !== i), K));
const thr = mean(selfD) + 2 * stddev(selfD);
const embFalseAlarm = heldIdx.filter(i => knnScore(vecs[i], baseVecs, K) > thr).length / heldIdx.length;
console.log('  ── 2. embedding distance-to-normal: false alarms on the SAME Mac lines ──');
console.log(`  Mac  (messy):        ${pct(embFalseAlarm)} of normal lines flagged   (vs ${pct(templateFalseAlarm(mac))} for the rule)\n`);

// ---- 3. patterns: semantic groups the template rule can't see ----
// For a sample of lines, find the nearest OTHER line. Count those that are highly
// similar yet have a DIFFERENT template = the embedder unified what templating splits.
const sample = heldIdx.filter((_, n) => n % 5 === 0).slice(0, 300);
let unified = 0;
const demos = [];
const nnSims = [];
for (const i of sample) {
  let best = -1, bj = -1;
  for (let j = 0; j < vecs.length; j++) { if (j === i) continue; const s = cosine(vecs[i], vecs[j]); if (s > best) { best = s; bj = j; } }
  nnSims.push(best);
  const diffTemplate = templateOf(mac[i]) !== templateOf(mac[bj]);
  if (best > 0.80 && diffTemplate) { unified++; if (demos.length < 4) demos.push([mac[i], mac[bj], best]); }
}
const medianNN = nnSims.slice().sort((a, b) => a - b)[Math.floor(nnSims.length / 2)];
console.log('  ── 3. patterns the embedder finds that templates miss ──');
console.log(`  [scale guard] model=${process.env.EDGELMS_MODEL || 'Xenova/all-MiniLM-L6-v2'}  median nearest-neighbor sim=${medianNN.toFixed(2)}`);
console.log(`  ${pct(unified / sample.length)} of sampled lines pair with a >0.80-similar line of a DIFFERENT shape`);
console.log('  (i.e. the model groups them; the template rule treats them as unrelated)\n');
for (const [a, b, s] of demos) {
  console.log(`   sim ${s.toFixed(2)}`);
  console.log(`     · ${a.slice(0, 82)}`);
  console.log(`     · ${b.slice(0, 82)}`);
}
console.log(`\n  cost: embedded ${mac.length} lines in ${((performance.now() - t0) / 1000).toFixed(1)}s\n`);
