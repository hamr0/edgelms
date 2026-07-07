// Experiment #4b — is the embedder a good BLOCKER, even if it's a weak matcher?
//
// #4 tested MATCHING on pre-blocked hard pairs (embedder ~ttied Jaccard, both weak).
// But the embedder's real ER role is BLOCKING: cheaply proposing high-recall candidate
// pairs from the full N×M cross-product, so a precise matcher only scores the top-k.
//
// Task (Amazon-Google full tables, 1363 × 3226 = 4.4M pairs): for each gold match, rank
// ALL Google records against the Amazon record; is the true match within the top k?
//   recall@k = fraction of gold pairs whose true match survives a top-k block.
// Rival = the same recall@k using token Jaccard. Blocking to top-k cuts matcher work
// by ~M/k (e.g. top-10 of 3226 = 322× fewer pairs) — recall@k says what it costs in misses.
//
// Pre-registered FAIL: cosine misses matches even at generous k (recall@10 well under the
// rival), i.e. the embedder is no better a blocker than cheap string overlap.
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const KS = [1, 5, 10, 20, 50, 100];

async function embedBatched(texts, size = 128) {
  const ex = await getEmbedder(); const out = [];
  for (let i = 0; i < texts.length; i += size) out.push(...(await ex(texts.slice(i, i + size), { pooling: 'mean', normalize: true })).tolist());
  return out;
}
// minimal CSV: one record per line (verified: no embedded newlines), quoted fields may hold commas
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
  const header = rows[0];
  return rows.slice(1).map(r => Object.fromEntries(header.map((h, i) => [h, r[i] ?? ''])));
}
const recordText = (r) => `${r.title} ${r.description} ${r.manufacturer}`.toLowerCase().replace(/\s+/g, ' ').trim();
const tokSet = (s) => new Set(s.split(/\s+/).filter(Boolean));
const pct = x => (100 * x).toFixed(1) + '%';

// ===================== load =====================
const amazon = parseCsv(readFileSync(join(HERE, 'data', 'ag_amazon.csv'), 'utf8'));
const google = parseCsv(readFileSync(join(HERE, 'data', 'ag_google.csv'), 'utf8'));
const mapping = parseCsv(readFileSync(join(HERE, 'data', 'ag_mapping.csv'), 'utf8'));

const gById = new Map(google.map(r => [r.id, r]));
const aById = new Map(amazon.map(r => [r.id, r]));
const gold = mapping.map(m => ({ a: m.idAmazon, g: m.idGoogleBase })).filter(p => aById.has(p.a) && gById.has(p.g));

console.log('\n  EXPERIMENT #4b — entity resolution as BLOCKING (recall@k), zero training\n');
console.log(`  tables   ${amazon.length} Amazon × ${google.length} Google = ${(amazon.length * google.length / 1e6).toFixed(1)}M candidate pairs`);
console.log(`  gold     ${gold.length} true matches to recover from the cross-product\n`);

// ===================== embed once =====================
const t0 = performance.now();
const gTexts = google.map(recordText), aTexts = amazon.map(recordText);
const gVecs = await embedBatched(gTexts);
const aVecs = await embedBatched(aTexts);
const gIdx = new Map(google.map((r, i) => [r.id, i]));
const aIdx = new Map(amazon.map((r, i) => [r.id, i]));
const embedMs = performance.now() - t0;

// precompute Jaccard token sets
const gToks = gTexts.map(tokSet), aToks = aTexts.map(tokSet);
const dot = (u, v) => { let s = 0; for (let i = 0; i < u.length; i++) s += u[i] * v[i]; return s; };
const jac = (A, B) => { let inter = 0; for (const t of A) if (B.has(t)) inter++; return inter / (A.size + B.size - inter || 1); };

// rank of the true google match among ALL google, for a given amazon, under scoreFn
function rankOfTrue(scoresToAllG, trueGi) {
  const s = scoresToAllG[trueGi]; let better = 0;
  for (let j = 0; j < scoresToAllG.length; j++) if (scoresToAllG[j] > s) better++;
  return better; // 0 = top-1
}

// group gold by amazon id so we score each amazon's row against all google just once
const byAmazon = new Map();
for (const p of gold) { if (!byAmazon.has(p.a)) byAmazon.set(p.a, []); byAmazon.get(p.a).push(p.g); }

const cosHits = Object.fromEntries(KS.map(k => [k, 0]));
const jacHits = Object.fromEntries(KS.map(k => [k, 0]));
let total = 0;

for (const [aid, gids] of byAmazon) {
  const ai = aIdx.get(aid);
  const cosScores = gVecs.map(gv => dot(aVecs[ai], gv));
  const jacScores = gToks.map(gt => jac(aToks[ai], gt));
  for (const gid of gids) {
    const gi = gIdx.get(gid); total++;
    const cr = rankOfTrue(cosScores, gi), jr = rankOfTrue(jacScores, gi);
    for (const k of KS) { if (cr < k) cosHits[k]++; if (jr < k) jacHits[k]++; }
  }
}

console.log('  ── recall@k  (did the true match land in the top-k cheap candidates?) ──');
console.log(`  ${'k'.padStart(4)}   ${'reduction'.padStart(10)}   ${'EMBEDDER'.padStart(9)}   ${'Jaccard'.padStart(9)}`);
for (const k of KS) {
  const red = `${(google.length / k).toFixed(0)}×`;
  console.log(`  ${String(k).padStart(4)}   ${red.padStart(10)}   ${pct(cosHits[k] / total).padStart(9)}   ${pct(jacHits[k] / total).padStart(9)}`);
}

// verdict: at a generous-but-cheap block (top-20), does the embedder recover ~all matches, and beat the rival?
const kV = 20, cosR = cosHits[kV] / total, jacR = jacHits[kV] / total;
console.log('\n  ── VERDICT ──');
console.log(`  at top-${kV} (${(google.length / kV).toFixed(0)}× fewer pairs for the matcher):  embedder recall ${pct(cosR)}  ·  Jaccard ${pct(jacR)}`);
console.log(`  >>> ${cosR >= 0.80 && cosR >= jacR
  ? `Embedder is a STRONG blocker — recovers ${pct(cosR)} of matches at ${(google.length / kV).toFixed(0)}× reduction, ${cosR > jacR ? 'beating' : 'matching'} the cheap rival. Weak MATCHER (#4), strong BLOCKER (#4b).`
  : cosR >= jacR
    ? `Embedder blocks better than the rival but leaks matches (recall@${kV} ${pct(cosR)} < 80%) — usable only at larger k.`
    : `FAIL — cheap Jaccard blocks as well or better; no blocking niche for the embedder either.`}`);
console.log(`\n  cost: embedded ${amazon.length + google.length} records in ${(embedMs / 1000).toFixed(1)}s · total ${((performance.now() - t0) / 1000).toFixed(1)}s\n`);
