// Decompose the model's benign false positives (Exp #2 config: 12 reverse-shell prototypes).
// Question: of the ~11% benign commands flagged (margin>0), how many REACH A REMOTE
// ENDPOINT (a URL/host a cheap "URL-LLM" could adjudicate) vs how many have NO network
// excuse at all (residual spam the URL stage cannot fix)?
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { getEmbedder } from '../../shared/embed.js';
import { centroid, cosine } from '../../shared/vec.js';

const HERE = dirname(fileURLToPath(import.meta.url));
async function embedBatched(texts, size = 128) {
  const ex = await getEmbedder(); const out = [];
  for (let i = 0; i < texts.length; i += size) out.push(...(await ex(texts.slice(i, i + size), { pooling: 'mean', normalize: true })).tolist());
  return out;
}
const readLines = p => readFileSync(p, 'utf8').split('\n').map(s => s.trim()).filter(s => s && !s.startsWith('#'));
function stride(arr, n) {
  const step = arr.length / n, pick = [], picked = new Set();
  for (let i = 0; i < n; i++) { const idx = Math.floor(i * step); picked.add(idx); pick.push(arr[idx]); }
  return { pick, rest: arr.filter((_, i) => !picked.has(i)) };
}
const pct = x => (100 * x).toFixed(1) + '%';

// "URL-LLM-addressable" = reaches a remote endpoint or pipes a download into a shell.
const REMOTE = /\b(curl|wget|nc|ncat|netcat|ssh|scp|sftp|rsync|ftp|ftpget|tftp|telnet|socat)\b|https?:\/\/|ftp:\/\/|\/dev\/tcp\//i;
const PIPE_SH = /\|\s*(ba)?sh\b/;
const addressable = c => REMOTE.test(c) || PIPE_SH.test(c);
// characterize the residual: "scary but purely local" destructive/permission ops
const LOCAL_DESTRUCTIVE = /\b(rm|rmdir|dd|mkfs|shred|chmod|chown|chattr|kill|pkill|killall|truncate)\b|>\s*\/dev\/|:\(\)\s*\{/i;

const benignAll  = readLines(join(HERE, 'data', 'benign.txt'));
const curatedAll = readLines(join(HERE, 'data', 'curated.txt'));
const bench = stride(benignAll, 12), csusp = stride(curatedAll, 12);          // exact Exp #2 split
const benignProto = bench.pick, benignTest = bench.rest, suspProto = csusp.pick;

const benignC = centroid(await embedBatched(benignProto));
const suspC   = centroid(await embedBatched(suspProto));
const margins = (await embedBatched(benignTest)).map(v => cosine(v, suspC) - cosine(v, benignC));

const flagged   = benignTest.filter((_, i) => margins[i] > 0);               // the over-reports
const remoteFP  = flagged.filter(addressable);                              // URL-LLM can adjudicate
const residual  = flagged.filter(c => !addressable(c));                     // URL-LLM CANNOT help
const resLocalD = residual.filter(c => LOCAL_DESTRUCTIVE.test(c));
const resPlain  = residual.filter(c => !LOCAL_DESTRUCTIVE.test(c));

console.log('\n  FALSE-POSITIVE DECOMPOSITION  (Exp #2: reverse-shell prototypes, benign = held-out NL2Bash)\n');
console.log(`  benign test commands        ${benignTest.length}`);
console.log(`  flagged by model (margin>0) ${flagged.length}   (${pct(flagged.length / benignTest.length)} of benign)  <- the "11%"\n`);
console.log('  ── split of those false positives ──');
console.log(`  reaches remote endpoint / pipes to shell   ${remoteFP.length}  (${pct(remoteFP.length / flagged.length)} of FPs)   <- a URL-LLM COULD adjudicate`);
console.log(`  NO network excuse (residual spam floor)    ${residual.length}  (${pct(residual.length / flagged.length)} of FPs)   <- URL-LLM CANNOT help`);
console.log('');
console.log(`  >>> if you remove every remote/URL-bearing command from the picture,`);
console.log(`      the model STILL over-flags ${residual.length}/${benignTest.length} = ${pct(residual.length / benignTest.length)} of benign traffic.`);
console.log('');
console.log('  ── what the residual looks like ──');
console.log(`  scary-but-local (rm/dd/chmod/kill/…)  ${resLocalD.length}  (${pct(resLocalD.length / residual.length)} of residual — a RULE could catch these)`);
console.log(`  no obvious excuse at all               ${resPlain.length}  (${pct(resPlain.length / residual.length)} of residual — pure noise)`);
console.log('\n  sample: remote/URL FPs (URL-LLM-addressable) —');
for (const c of remoteFP.slice(0, 6)) console.log(`    · ${c.slice(0, 90)}`);
console.log('\n  sample: residual "no obvious excuse" FPs —');
for (const c of resPlain.slice(0, 12)) console.log(`    · ${c.slice(0, 90)}`);
console.log('');
