// POC: entity resolution ("same real-world thing?"), ZERO training.
// Embed both records, take cosine similarity, threshold. That's it.
import { embed } from '../../shared/embed.js';
import { cosine } from '../../shared/vec.js';

const THRESHOLD = 0.72; // tune per domain; above = same

const PAIRS = [
  ['John Smith, 12 Oak Street, Springfield', 'J. Smith, 12 Oak St, Springfield', 'same'],
  ['Acme Corp Ltd', 'ACME Corporation Limited', 'same'],
  ['iPhone 14 Pro 128GB', 'Apple iPhone 14 Pro (128 GB)', 'same'],
  ['Robert Brown, London', 'Bob Brown, London', 'same'],
  ['Jane Doe, New York', 'John Doe, New York', 'different'],
  ['support@acme.com', 'sales@acme.com', 'different'],
  ['Springfield, IL', 'Springfield, MA', 'different'],
];

console.log('\n  Entity resolution — embedding cosine + threshold, no training\n');
console.log(`  threshold = ${THRESHOLD}  (above ⇒ same)\n`);
console.log(`  ${'record A'.padEnd(40)} ${'record B'.padEnd(34)} cos   verdict   truth`);
console.log('  ' + '─'.repeat(96));
let correct = 0;
for (const [a, b, truth] of PAIRS) {
  const [va, vb] = await embed([a, b]);
  const s = cosine(va, vb);
  const verdict = s >= THRESHOLD ? 'same' : 'different';
  const ok = verdict === truth;
  correct += ok;
  const mark = ok ? '✓' : '✗';
  console.log(`  ${a.padEnd(40)} ${b.padEnd(34)} ${s.toFixed(2)}  ${verdict.padEnd(9)} ${truth} ${mark}`);
}
console.log(`\n  ${correct}/${PAIRS.length} correct with a single threshold — messy matching, free from a text embedder.\n`);
