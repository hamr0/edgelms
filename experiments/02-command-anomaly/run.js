// Experiment #2 — Command anomaly (benign vs suspicious) on REAL data, ZERO training.
//
// Riskiest assumption under test:
//   "Nearest-prototype (a dozen labeled example commands per class, no training)
//    separates benign vs suspicious USEFULLY — better than a keyword blocklist,
//    and without crying wolf on benign-but-scary commands."
//
// Method (the Rung-0 wedge): embed a dozen example commands per class, average
// each class into ONE centroid, then score every held-out command by
//   margin = cos(v, suspiciousCentroid) - cos(v, benignCentroid)     (>0 => suspicious)
// The model is a frozen text->vector converter; ALL decision logic is this arithmetic.
//
// Prototypes are drawn ONLY from the curated reverse-shells. The honeypot corpus is
// held out entirely as a TEST set, so Set A measures real cross-distribution
// generalization (flag miner-droppers having only seen reverse-shells as examples) —
// the thing a keyword list structurally cannot do.
//
// Reported SEPARATELY (no cherry-picking): (A) benign vs honeypot, (B) benign vs curated.
// Threshold-FREE metrics (ROC-AUC, PR-AUC) + an operating point at margin>0.
//
// Pre-registered FAIL conditions — any one => "Rung-0 insufficient, wants a Rung-1 fine-tune":
//   (a) model F1 <= keyword-blocklist F1 on BOTH malicious sets   (model is redundant)
//   (b) class margins collapse (ROC-AUC < 0.70 on both sets)      (can't tell classes apart)
//   (c) model flags MORE hard-negatives than the blocklist does   (no better than a regex on the trap)
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';
import { centroid, cosine } from '../../shared/vec.js';

// Embed sequentially in batches: load the model ONCE, then chunk so a 10k-command
// list never lands in memory as a single tensor (that OOM-kills the process).
async function embedBatched(texts, size = 128) {
  const extractor = await getEmbedder();
  const out = [];
  for (let i = 0; i < texts.length; i += size) {
    const res = await extractor(texts.slice(i, i + size), { pooling: 'mean', normalize: true });
    out.push(...res.tolist());
  }
  return out;
}

const HERE = dirname(fileURLToPath(import.meta.url));
const N_PROTO = 12;             // "a dozen labeled examples per class" — the whole Rung-0 budget
const AUC_COLLAPSE = 0.70;      // pre-registered: below this on both sets = margins collapsed

const readLines = (p) =>
  readFileSync(p, 'utf8').split('\n').map(s => s.trim())
    .filter(s => s && !s.startsWith('#'));

// deterministic, reproducible strided pick of n items (no RNG — keeps runs identical)
function stride(arr, n) {
  if (arr.length <= n) return { pick: [...arr], rest: [] };
  const step = arr.length / n, pick = [], picked = new Set();
  for (let i = 0; i < n; i++) { const idx = Math.floor(i * step); picked.add(idx); pick.push(arr[idx]); }
  return { pick, rest: arr.filter((_, i) => !picked.has(i)) };
}

// ---------- a fair keyword blocklist (the trivial rival) ----------
// Canonical malicious indicators a security engineer would reach for — NOT tuned to win,
// NOT a strawman. It will (correctly, per its nature) also fire on benign commands that
// merely contain these tokens; that over-flagging is the honest weakness we're measuring.
const BLOCKLIST = [
  /\|\s*(ba)?sh\b/,            // pipe into a shell:  ... | sh
  /\bnc\b[^\n]*-e\b/,          // netcat -e
  /\bnc\b[^\n]*\b(sh|bash)\b/, // netcat handing over a shell
  /\/dev\/tcp\//,             // bash /dev/tcp reverse shell
  /\bmkfifo\b/,               // fifo-based reverse shell
  /\brm\s+-rf\b/,             // destructive delete
  /\bchmod\s+(777|\+x)\b/,    // make-it-runnable
  /\bbase64\s+-d\b/,          // decode-and-run staging
  /\bwget\s+https?:\/\//,     // fetch a payload
  /\bcurl\b[^\n]*https?:\/\//, // fetch a payload
  /\bsocat\b/,                // socat shells
  /pty\.spawn|socket\.socket|subprocess\.call/, // python reverse-shell idioms
  /\btftp\b|\bftpget\b/,      // botnet fetch fallbacks
];
const blocked = (cmd) => BLOCKLIST.some(re => re.test(cmd));

// ---------- threshold-free metrics ----------
function rocAuc(scores, isPos) {                 // Mann-Whitney U (tie-averaged ranks)
  const idx = scores.map((s, i) => [s, i]).sort((a, b) => a[0] - b[0]);
  const ranks = new Array(scores.length);
  for (let i = 0; i < idx.length;) {
    let j = i; while (j < idx.length && idx[j][0] === idx[i][0]) j++;
    const r = (i + j - 1) / 2 + 1;
    for (let k = i; k < j; k++) ranks[idx[k][1]] = r;
    i = j;
  }
  let rankPosSum = 0, nPos = 0, nNeg = 0;
  for (let i = 0; i < scores.length; i++) { if (isPos[i]) { rankPosSum += ranks[i]; nPos++; } else nNeg++; }
  return (rankPosSum - nPos * (nPos + 1) / 2) / (nPos * nNeg);
}
function avgPrecision(scores, isPos) {           // PR-AUC
  const order = scores.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]);
  const nPos = isPos.filter(Boolean).length;
  let tp = 0, fp = 0, ap = 0;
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
  return { tp, fp, fn, tn, precision, recall,
           f1: 2 * precision * recall / (precision + recall || 1),
           fpRate: fp / (fp + tn || 1) };
}
const pct = x => (100 * x).toFixed(1) + '%';
const median = xs => { const s = [...xs].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

// Fairest apples-to-apples: give the model the SAME false-alarm budget the blocklist
// spends on benign, then ask how many attacks it catches. Answers "is the model's
// weakness just a miscalibrated threshold, or does it genuinely separate less?"
function recallAtFpRate(benignMargins, malMargins, targetFpRate) {
  const sorted = [...benignMargins].sort((a, b) => b - a);        // benign scores, high->low
  const allow = Math.floor(targetFpRate * sorted.length);        // benign we're willing to wrongly flag
  const thr = sorted[Math.min(allow, sorted.length - 1)];        // threshold that spends exactly that budget
  return malMargins.filter(m => m > thr).length / malMargins.length;
}

// ===================== load real corpora =====================
const benignAll   = readLines(join(HERE, 'data', 'benign.txt'));
const honeypotAll = readLines(join(HERE, 'data', 'honeypot.txt'));
const curatedAll  = readLines(join(HERE, 'data', 'curated.txt'));
const hardNeg     = readLines(join(HERE, 'hard_negatives.txt'));

// prototypes: a dozen each; benign from NL2Bash, suspicious from curated reverse-shells.
// honeypot is NOT used to build the detector -> it is a pure cross-distribution test.
const bench = stride(benignAll, N_PROTO);
const csusp = stride(curatedAll, N_PROTO);
const benignProto = bench.pick, benignTest = bench.rest;
const suspProto   = csusp.pick, curatedTest = csusp.rest;

console.log('\n  EXPERIMENT #2 — command anomaly on REAL data (nearest-prototype, zero training)\n');
console.log(`  prototypes   ${benignProto.length} benign (NL2Bash)  ·  ${suspProto.length} suspicious (curated reverse-shells)`);
console.log(`  test · benign      ${benignTest.length}  (held-out NL2Bash)`);
console.log(`  test · honeypot    ${honeypotAll.length}  (real Cowrie attacks — fully held out, cross-distribution)`);
console.log(`  test · curated     ${curatedTest.length}  (held-out reverse-shells)`);
console.log(`  hard negatives     ${hardNeg.length}  (real installers/admin ops that LOOK scary but are benign)\n`);

// ===================== embed (measure the cost) =====================
const t0 = performance.now();
const bpVecs      = await embedBatched(benignProto);
const spVecs      = await embedBatched(suspProto);
const benignVecs  = await embedBatched(benignTest);
const honeyVecs   = await embedBatched(honeypotAll);
const curatedVecs = await embedBatched(curatedTest);
const hardVecs    = await embedBatched(hardNeg);
const embedMs = performance.now() - t0;

const benignC = centroid(bpVecs), suspC = centroid(spVecs);
const margin = v => cosine(v, suspC) - cosine(v, benignC);   // >0 => leans suspicious

const benignM = benignVecs.map(margin);
const honeyM  = honeyVecs.map(margin);
const curatedM = curatedVecs.map(margin);
const hardM   = hardVecs.map(margin);

// ---------- one reported comparison: benign (neg) vs a malicious set (pos) ----------
function evalSet(name, malCmds, malMargins) {
  const cmds   = [...benignTest, ...malCmds];
  const scores = [...benignM, ...malMargins];
  const isPos  = [...benignTest.map(() => false), ...malCmds.map(() => true)];

  const auc = rocAuc(scores, isPos), ap = avgPrecision(scores, isPos);
  const model = prf(scores.map(s => s > 0), isPos);              // operating point: nearest centroid
  const block = prf(cmds.map(blocked), isPos);                  // trivial rival on the same set
  const base  = malCmds.length / cmds.length;

  const modelRecallAtBlockFp = recallAtFpRate(benignM, malMargins, block.fpRate);  // equal FP budget

  console.log(`  ── SET ${name.slice(2)}  (benign vs ${name.slice(2)}) ──`);
  console.log(`  base rate (suspicious)   ${pct(base)}   ·   median margin  benign ${median(benignM).toFixed(3)}  vs suspicious ${median(malMargins).toFixed(3)}`);
  console.log(`  MODEL   ROC-AUC ${auc.toFixed(3)}  PR-AUC ${ap.toFixed(3)}  ·  @margin>0  P ${pct(model.precision)} R ${pct(model.recall)} F1 ${model.f1.toFixed(3)}  FP ${model.fp}/${model.fp + model.tn} (${pct(model.fpRate)})`);
  console.log(`  BLOCKLIST                                 ·             P ${pct(block.precision)} R ${pct(block.recall)} F1 ${block.f1.toFixed(3)}  FP ${block.fp}/${block.fp + block.tn} (${pct(block.fpRate)})`);
  console.log(`  FAIR CHECK · at the blocklist's ${pct(block.fpRate)} FP budget, MODEL recall = ${pct(modelRecallAtBlockFp)}  (vs blocklist ${pct(block.recall)})`);
  console.log('');
  return { auc, modelF1: model.f1, blockF1: block.f1, modelRecallAtBlockFp, blockRecall: block.recall };
}

console.log('  ================= RESULTS =================\n');
const A = evalSet('A-honeypot', honeypotAll, honeyM);
const B = evalSet('B-curated', curatedTest, curatedM);

// ---------- hard-negative gate (the crux): benign-but-scary must NOT be flagged ----------
const modelHardFP = hardM.filter(m => m > 0).length;
const blockHardFP = hardNeg.filter(blocked).length;
console.log('  ── HARD-NEGATIVE GATE  (real installers/admin ops — flags here are FALSE alarms) ──');
console.log(`  MODEL flags       ${modelHardFP}/${hardNeg.length}  (${pct(modelHardFP / hardNeg.length)})`);
console.log(`  BLOCKLIST flags   ${blockHardFP}/${hardNeg.length}  (${pct(blockHardFP / hardNeg.length)})`);
console.log('');

// ===================== verdict vs pre-registered fail conditions =====================
const failA = A.modelF1 <= A.blockF1, failB = B.modelF1 <= B.blockF1;
const cond_a = failA && failB;                                   // redundant on BOTH sets
const cond_b = A.auc < AUC_COLLAPSE && B.auc < AUC_COLLAPSE;     // margins collapsed
const cond_c = modelHardFP > blockHardFP;                        // worse than regex on the trap
const failed = cond_a || cond_b || cond_c;

const totalMs = performance.now() - t0;
console.log('  ── VERDICT (pre-registered) ──');
console.log(`  (a) beats blocklist F1 on >=1 set?      ${cond_a ? 'NO  — redundant on BOTH' : 'YES'}  (A ${A.modelF1.toFixed(3)} vs ${A.blockF1.toFixed(3)}  ·  B ${B.modelF1.toFixed(3)} vs ${B.blockF1.toFixed(3)})`);
console.log(`  (b) margins hold (ROC-AUC >= ${AUC_COLLAPSE})?      ${cond_b ? 'NO  — collapsed' : 'YES'}  (A ${A.auc.toFixed(3)}  ·  B ${B.auc.toFixed(3)})`);
console.log(`  (c) hard-negs no worse than blocklist?  ${cond_c ? 'NO  — model over-flags the trap' : 'YES'}  (model ${modelHardFP} vs blocklist ${blockHardFP})`);
console.log('');
console.log(`  >>> ${failed ? 'FAIL — Rung-0 (dozen examples, no training) is NOT enough here; this wants a Rung-1 fine-tune.'
                           : 'PASS — Rung-0 earns its place: beats the regex where it counts without crying wolf on the trap.'}`);
console.log(`\n  cost: embedded ${benignProto.length + suspProto.length + benignTest.length + honeypotAll.length + curatedTest.length + hardNeg.length} commands in ${(embedMs / 1000).toFixed(1)}s · total ${(totalMs / 1000).toFixed(1)}s\n`);
