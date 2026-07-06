// POC: local-vs-cloud router, ZERO training.
// SAME mechanism as command-anomaly — only the prototypes change. That reuse
// IS the lesson: one frozen embedder, swapped labels, entirely new job.
import { buildPrototypes, classify } from '../../shared/classify.js';

const PROTOTYPES = {
  local: [ // narrow, bounded tasks a tiny local model handles fine
    'what is 15% of 240',
    'translate "good morning" to spanish',
    'summarize this paragraph in one line',
    'is this email spam or not',
    'extract the date from: meeting on Friday March 3',
    'classify the sentiment of this review',
    'convert this JSON to CSV',
  ],
  cloud: [ // open-ended reasoning worth paying a frontier API for
    'design a distributed rate limiter and explain the tradeoffs',
    'write and prove correct a concurrent lock-free queue',
    'plan a three-quarter product strategy for a new market',
    'debug this race condition spanning three microservices',
    'draft a legal argument for fair-use of scraped data',
    'architect a migration from monolith to event-driven services',
  ],
};

const TESTS = [
  'translate "thank you" to french',
  'what is the capital of France',
  'design a fault-tolerant multi-region database and justify it',
  'summarize this support ticket',
  'prove the halting problem is undecidable',
  'is this message toxic',
];

const protos = await buildPrototypes(PROTOTYPES);

console.log('\n  Router — local vs cloud triage, no training\n');
console.log(`  ${'request'.padEnd(56)} route        conf`);
console.log('  ' + '─'.repeat(78));
for (const q of TESTS) {
  const r = await classify(q, protos);
  const route = r.label === 'cloud' ? '☁  cloud   ' : '🖥  local   ';
  console.log(`  ${q.padEnd(56)} ${route}  ${r.confidence.toFixed(2)}`);
}
console.log('\n  Every "local" route is a frontier-API call you didn\'t pay for.\n');
