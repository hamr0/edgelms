// One frozen embedder, loaded once, shared by every POC.
// This is the whole thesis: we never train — we reuse a pretrained model.
import { pipeline } from '@huggingface/transformers';

// Default frozen embedder. Override for A/B experiments via EDGELMS_MODEL —
// this keeps every POC on MiniLM while letting one experiment swap the model
// as a single controlled variable (see PRD §4.1 "only swap worth doing").
const MODEL = process.env.EDGELMS_MODEL || 'Xenova/all-MiniLM-L6-v2'; // ~22M params, ~90MB, CPU-friendly
let _extractor = null;

export async function getEmbedder() {
  if (!_extractor) {
    process.stderr.write(`[edgelms] loading ${MODEL} (first run downloads ~90MB)…\n`);
    _extractor = await pipeline('feature-extraction', MODEL);
  }
  return _extractor;
}

// embed("text") -> vector; embed(["a","b"]) -> [vector, vector]
// Vectors are mean-pooled and L2-normalized, so cosine == dot product.
export async function embed(texts) {
  const extractor = await getEmbedder();
  const single = typeof texts === 'string';
  const out = await extractor(single ? [texts] : texts, { pooling: 'mean', normalize: true });
  const vectors = out.tolist();
  return single ? vectors[0] : vectors;
}
