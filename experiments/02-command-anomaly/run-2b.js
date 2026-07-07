// Experiment #2b — is the honeypot failure BAD LABELS or a real TRAINING need?
//
// #2 built the "suspicious" centroid from reverse-shells ONLY, and generalized poorly
// to honeypot droppers (7% recall @ equal FP). Cheap explanation to rule out first
// (Exp-#1 discipline: test the cheap cause before the expensive one):
//   maybe a dozen reverse-shell examples just wasn't a representative label set.
//
// Change vs #2: suspicious prototypes = 6 reverse-shells + 6 real honeypot droppers
// (still ZERO training — just better labels). Held out accordingly. Two questions:
//   Q1  Does honeypot recall RECOVER?  -> if yes, #2's miss was labels, not a fine-tune.
//   Q2  Does the HARD-NEGATIVE trap get WORSE?  -> droppers share the `curl … | sh` shape
//       with real installers; if adding them worsens the trap, the installer-vs-dropper
//       ambiguity is a CEILING you can't label your way out of (intent isn't in the command).
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';
import { centroid, cosine } from '../../shared/vec.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const N_BENIGN_PROTO = 12, N_RSHELL = 6, N_DROPPER = 6;   // same dozen-suspicious budget as #2

async function embedBatched(texts, size = 128) {
  const extractor = await getEmbedder();
  const out = [];
  for (let i = 0; i < texts.length; i += size) {
    const res = await extractor(texts.slice(i, i + size), { pooling: 'mean', normalize: true });
    out.push(...res.tolist());
  }
  return out;
}
const readLines = (p) =>
  readFileSync(p, 'utf8').split('\n').map(s => s.trim()).filter(s => s && !s.startsWith('#'));
function stride(arr, n) {
  if (arr.length <= n) return { pick: [...arr], rest: [] };
  const step = arr.length / n, pick = [], picked = new Set();
  for (let i = 0; i < n; i++) { const idx = Math.floor(i * step); picked.add(idx); pick.push(arr[idx]); }
  return { pick, rest: arr.filter((_, i) => !picked.has(i)) };
}

// same fair keyword blocklist as #2 (unchanged rival)
const BLOCKLIST = [
  /\|\s*(ba)?sh\b/, /\bnc\b[^\n]*-e\b/, /\bnc\b[^\n]*\b(sh|bash)\b/, /\/dev\/tcp\//, /\bmkfifo\b/,
  /\brm\s+-rf\b/, /\bchmod\s+(777|\+x)\b/, /\bbase64\s+-d\b/, /\bwget\s+https?:\/\//,
  /\bcurl\b[^\n]*https?:\/\//, /\bsocat\b/, /pty\.spawn|socket\.socket|subprocess\.call/, /\btftp\b|\bftpget\b/,
];
const blocked = (cmd) => BLOCKLIST.some(re => re.test(cmd));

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
function prf(flags, isPos) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < flags.length; i++) {
    if (flags[i] && isPos[i]) tp++; else if (flags[i] && !isPos[i]) fp++;
    else if (!flags[i] && isPos[i]) fn++; else tn++;
  }
  const precision = tp / (tp + fp || 1), recall = tp / (tp + fn || 1);
  return { fp, tn, precision, recall, f1: 2 * precision * recall / (precision + recall || 1), fpRate: fp / (fp + tn || 1) };
}
function recallAtFpRate(benignMargins, malMargins, targetFpRate) {
  const sorted = [...benignMargins].sort((a, b) => b - a);
  const thr = sorted[Math.min(Math.floor(targetFpRate * sorted.length), sorted.length - 1)];
  return malMargins.filter(m => m > thr).length / malMargins.length;
}
const pct = x => (100 * x).toFixed(1) + '%';
const median = xs => { const s = [...xs].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

// ===================== load + split =====================
const benignAll   = readLines(join(HERE, 'data', 'benign.txt'));
const honeypotAll = readLines(join(HERE, 'data', 'honeypot.txt'));
const curatedAll  = readLines(join(HERE, 'data', 'curated.txt'));
const hardNeg     = readLines(join(HERE, 'hard_negatives.txt'));

// honeypot "droppers" = fetch-and-run chains (NOT the benign-looking recon).
// Principled, reproducible selection — not hand-picked lines.
const isDropper = c => /(wget|curl|tftp|ftpget)/i.test(c) && /(chmod|\bsh\b|\.\/|\|)/i.test(c);
const droppers  = honeypotAll.filter(isDropper);

const bench   = stride(benignAll, N_BENIGN_PROTO);
const rshell  = stride(curatedAll, N_RSHELL);
const dropPick = stride(droppers, N_DROPPER);

const benignProto = bench.pick, benignTest = bench.rest;
const suspProto   = [...rshell.pick, ...dropPick.pick];          // 6 reverse-shells + 6 droppers
const curatedTest = rshell.rest;                                 // held-out reverse-shells
const protoSet    = new Set(suspProto);
const honeypotTest = honeypotAll.filter(c => !protoSet.has(c));  // all honeypot except the 6 dropper prototypes

console.log('\n  EXPERIMENT #2b — broaden suspicious prototypes (still zero-training)\n');
console.log(`  suspicious prototypes   ${N_RSHELL} reverse-shells + ${N_DROPPER} honeypot droppers  (was: ${N_RSHELL + N_DROPPER} reverse-shells only)`);
console.log(`  honeypot droppers found ${droppers.length}/${honeypotAll.length} honeypot cmds`);
console.log(`  test · benign ${benignTest.length}  ·  honeypot ${honeypotTest.length}  ·  curated ${curatedTest.length}  ·  hard-neg ${hardNeg.length}\n`);

// ===================== embed + score =====================
const bpVecs   = await embedBatched(benignProto);
const spVecs   = await embedBatched(suspProto);
const benignV  = await embedBatched(benignTest);
const honeyV   = await embedBatched(honeypotTest);
const curatedV = await embedBatched(curatedTest);
const hardV    = await embedBatched(hardNeg);

const benignC = centroid(bpVecs), suspC = centroid(spVecs);
const margin = v => cosine(v, suspC) - cosine(v, benignC);
const benignM = benignV.map(margin), honeyM = honeyV.map(margin), curatedM = curatedV.map(margin), hardM = hardV.map(margin);

function evalSet(name, malCmds, malMargins) {
  const cmds = [...benignTest, ...malCmds], scores = [...benignM, ...malMargins];
  const isPos = [...benignTest.map(() => false), ...malCmds.map(() => true)];
  const auc = rocAuc(scores, isPos), ap = avgPrecision(scores, isPos);
  const model = prf(scores.map(s => s > 0), isPos), block = prf(cmds.map(blocked), isPos);
  const fair = recallAtFpRate(benignM, malMargins, block.fpRate);
  console.log(`  ── SET ${name}  (benign vs ${name}) ──`);
  console.log(`  median margin  benign ${median(benignM).toFixed(3)}  vs suspicious ${median(malMargins).toFixed(3)}`);
  console.log(`  MODEL   ROC-AUC ${auc.toFixed(3)}  PR-AUC ${ap.toFixed(3)}  ·  @margin>0  R ${pct(model.recall)}  FP ${pct(model.fpRate)}`);
  console.log(`  FAIR CHECK · at blocklist ${pct(block.fpRate)} FP budget, MODEL recall = ${pct(fair)}  (vs blocklist ${pct(block.recall)})`);
  console.log('');
  return { auc, fair, blockRecall: block.recall };
}

console.log('  ================= RESULTS =================\n');
const A = evalSet('honeypot', honeypotTest, honeyM);
const B = evalSet('curated', curatedTest, curatedM);

const modelHardFP = hardM.filter(m => m > 0).length, blockHardFP = hardNeg.filter(blocked).length;
console.log('  ── HARD-NEGATIVE GATE (benign installers/admin — flags = false alarms) ──');
console.log(`  MODEL flags ${modelHardFP}/${hardNeg.length} (${pct(modelHardFP / hardNeg.length)})   ·   BLOCKLIST ${blockHardFP}/${hardNeg.length} (${pct(blockHardFP / hardNeg.length)})\n`);

console.log('  ── ANSWERS ──');
console.log(`  Q1 honeypot recall recovered?  #2 was 7.0% @equal-FP  ->  #2b ${pct(A.fair)}   ${A.fair > 0.30 ? '=> LABELS mattered (cheap fix helped)' : '=> NO — broader labels did not rescue it (points to real training / context need)'}`);
console.log(`  Q2 hard-neg trap worse?        #2 was 92.0%          ->  #2b ${pct(modelHardFP / hardNeg.length)}   ${modelHardFP / hardNeg.length >= 0.92 ? '=> trap did NOT improve — installer/dropper share a shape; a CEILING, not a labeling bug' : '=> trap changed'}`);
console.log('');
