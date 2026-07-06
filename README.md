# edgeLMs

Zero-training proof-of-concepts for small **local** models on endpoint data.
**One frozen embedder, four jobs, nothing trained.** A hands-on feel for how far
Rung 0 (no training) goes before fine-tuning is worth the labels.

See [`docs/PRD.md`](docs/PRD.md) for the why, the ladder, and the architecture.

## The idea in one picture

```
one pretrained embedder (all-MiniLM-L6-v2, frozen)
        │  embed(text) → vector
  ┌─────┼───────────┬────────────┐
  ▼     ▼           ▼            ▼
log   command     router      entity
anomaly anomaly               resolution
```

The model is shared and frozen; each job's "knowledge" is cheap **data**
(a per-system baseline, a dozen labeled examples, a threshold) — not weights.

## Run it

```bash
npm install          # first run also downloads the ~90MB model, once
npm run log-anomaly
npm run command-anomaly
npm run router
npm run entity-resolution
# or:
npm run all
```

## The four POCs

| POC | What it shows | Rung-0 method |
|-----|---------------|---------------|
| **log-anomaly** | Same line, different verdict per system | embed + distance to each system's own baseline (adaptive band) |
| **command-anomaly** | Benign vs suspicious commands | nearest labeled prototype |
| **router** | Local vs cloud triage | nearest labeled prototype (same code, swapped labels) |
| **entity-resolution** | "Same real-world thing?" | cosine similarity + threshold |

`command-anomaly` and `router` share `shared/classify.js` verbatim — swapping the
prototypes is the entire difference. That reuse is the point.

## Next rung

When a POC proves its worth, graduate it to **Rung 1 (fine-tune)** on real
labels — cheap, a Colab hour. See `docs/PRD.md` §8 for candidate datasets.
Companion concepts: `../hamr0/LOCAL_INTELLIGENCE.md`.
