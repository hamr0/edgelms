# edgeLMs — PRD

**One-liner:** A set of throwaway-quality proof-of-concepts that validate what
small, local models can do on endpoint data **without training a thing** — so I
build an intuition for where local-first intelligence earns its keep before
committing to any one bet.

| | |
|---|---|
| **Status** | Draft — exploration / learning exercise |
| **Date** | 2026-07-06 |
| **Owner** | hamr |
| **Companion** | `hamr0/LOCAL_INTELLIGENCE.md` (the concepts reference this repo exercises) |

---

## 1. Why

Two beliefs, established before writing a line of code:

1. **Compute is not the moat.** Fine-tuning a small model is cheap (a free Colab
   T4, an hour). Pretraining from scratch is the expensive thing you *download*,
   never do. So "can I build my own model?" is rarely the real question.
2. **The moat is data + "local has to win."** The interesting endpoint tasks are
   the ones where a general cloud API is a *bad* fit — too high-volume, too
   latency-bound, or too sensitive to leave the device. This is the
   "capability without custody" through-line.

Before investing in *any* fine-tune, the cheapest experiment is to see how far
**zero training** goes — one pretrained embedder, used four different ways. This
repo is that experiment.

## 2. Goals & non-goals

**Goals**
- Get a hands-on feel for local model behavior with **quick, runnable POCs**.
- Prove the core architectural idea: **one shared, frozen model → many jobs**,
  with per-task logic as cheap *data*, not trained weights.
- Demonstrate **per-system adaptation** (anomaly "normal" differs per system)
  without retraining — the hard part of anomaly detection.
- Produce a portfolio-legible artifact of local-first product thinking.

**Non-goals (for this repo)**
- No production hardening, no serving, no UI.
- **No fine-tuning yet** — this is deliberately Rung 0 (see §3). Fine-tuning is
  the *next* repo, once a POC proves it's worth the labels.
- No proprietary/signaling data — everything runs on synthetic or public inputs.

## 3. The "how much training" ladder

Every POC here sits on **Rung 0**. Naming the ladder is half the point:

- **Rung 0 — no training.** Use a pretrained model exactly as it ships (or no
  model — regex/rules). Build the plumbing, not the model. *This repo.*
- **Rung 1 — fine-tune.** Show a pretrained model your labeled examples so it
  specializes. Cheap (Colab-hour). The *next* step, only where Rung 0 falls short.
- **Rung 2 — from scratch.** Thousands of GPU-hours. Never needed here.

## 4. The POCs

All four share **one frozen embedder** (`all-MiniLM-L6-v2` via transformers.js).
No task trains anything.

### 4.1 Log / telemetry anomaly — *the flagship*
- **What:** Flag log lines that depart from **this system's own normal**.
- **Rung-0 method:** Embed a system's baseline lines → for a new line, measure
  distance to its *k* nearest baseline vectors → flag if beyond an
  **adaptive band** (mean + 2σ of the baseline's own self-distances).
- **The hard part it proves:** *per-system variation.* The same line
  ("nightly batch started") reads **normal on System A, anomalous on System B**,
  purely from each system's baseline — no rules, no retraining. Shared method,
  per-system baseline (data, not a model).
- **Learn:** Does an off-the-shelf embedder separate "normal" from "novel" well
  enough to be useful with zero labels?

- **RESULT — measured 2026-07-06 (Experiment #1, real Loghub data). BANKED — do not re-run.**
  - **Structured logs (BGL, 143 anomalies/2000, labeled): the dumb rule wins.**
    A "unseen-template" regex rule hits F1 **0.71** (100% recall); the embedder
    only F1 **0.36** (ROC-AUC 0.94 but PR-AUC 0.51; 14.4% false positives @ 90%
    recall). For structured logs the model is the **wrong, costlier tool** —
    rules-first, per the escalation ladder. Cost ~18ms/line.
  - **Messy free-text logs (Mac, 354 shapes/2000, NO labels): the rule collapses,
    the model stays calm.** The template rule cries wolf on **23%** of *normal*
    lines (vs 8% on structured) → unusable. The embedder false-alarms on only
    **2.3%** — ~10× calmer. This proves **calm, not catching** (no labels to score
    catches against).
  - **Semantic grouping was weak (1.7%)** and mostly near-duplicates differing by a
    number (`DND Enabled: YES ↔ NO`). The model tolerates value-variation; it did
    **not** surface rich "different words, same meaning" clusters.
  - **Verdict:** logs are **rules-first**. The model's log niche is **real but
    narrow** (messy/free-text where rules collapse) and **still unproven on
    catching** — needs one *labeled messy-anomaly* test before betting on it.

- **DO NOT REPEAT — settled dead-ends (so a future session doesn't burn time):**
  - ✅ **The same-size model swap was TESTED (2026-07-06) — data ceiling CONFIRMED.**
    Swapped MiniLM → `bge-small-en-v1.5` (strictly stronger, same ~30M size) on the
    *same* Mac log, same metric. Grouping moved only **1.7% → 3.3%** (a +1.6pt bump,
    under the pre-registered **>5%** bar) and the new pairs were *noisier*, not richer
    (e.g. it matched a calendar-sync line to a software-update line at 0.90 — spurious).
    Decisive tell: **median nearest-neighbor similarity = 1.00 for BOTH models** — for
    ≥half the lines a near-identical twin already exists in the corpus, so there is
    little true synonymy for *any* model to cluster. **Conclusion: the weak grouping
    was the DATA, not the model.** Reproduce via `EDGELMS_MODEL=Xenova/bge-small-en-v1.5
    node experiments/01-log-anomaly/run-messy.js`.
  - ❌ **Do NOT try yet another same-size model** (`gte-small`, `e5-small-v2`, …) on
    this corpus expecting richer grouping — the ceiling is the data, not the weights.
    (Aside: bge was even *calmer* — 0.2% vs 2.3% FP — but "calm" still isn't "catching".)
  - ❌ **Don't pay to download a ~1GB labeled messy-log set now** to measure catching —
    premature for a tier we've already shown is rules-first. Revisit only if logs
    become the chosen wedge.

### 4.2 Command anomaly
- **What:** Score a process/command-line as **benign vs suspicious**.
- **Rung-0 method:** A handful of labeled example commands per class → centroid
  each → classify a new command by nearest centroid + margin (confidence). No
  training; the "labels" are just a dozen strings.
- **Learn:** How far does nearest-prototype classification get before real
  fine-tuning (Rung 1) is warranted?

### 4.3 The router
- **What:** Triage a request: **handle locally (cheap) vs escalate to a frontier
  API (expensive)**.
- **Rung-0 method:** Same nearest-prototype mechanism as 4.2, relabeled
  `local` vs `cloud`. Reusing the exact code is the point — *one embedder,
  swapped prototypes, new job.*
- **Learn:** Can a tiny local classifier be the cost-control linchpin of a
  local-first stack?

### 4.4 Structured-data entity resolution
- **What:** "Are these two records the **same real-world thing**?"
- **Rung-0 method:** Embed both records → cosine similarity → threshold.
- **Learn:** How much messy-tabular matching comes free from a text embedder?

## 5. Architecture

```
             ┌─────────────────────────────┐
             │  one frozen embedder         │   ← trained once (downloaded),
             │  all-MiniLM-L6-v2            │     never trained by us
             └──────────────┬──────────────┘
                            │ embed(text) → vector
   ┌───────────┬───────────┼───────────┬────────────────┐
   ▼           ▼           ▼           ▼                 ▼
 log         command      router     entity-res     (future jobs)
 anomaly     anomaly
 per-system  labeled      labeled    cosine
 baseline    prototypes   prototypes threshold
 (data)      (data)       (data)     (data)
```

The intelligence is **shared and frozen**; each job's "knowledge" is cheap
per-task **data** (a baseline, a dozen examples, a threshold) that costs nothing
to create or change. This is the property that makes N systems / N jobs scale
without N trained models.

## 6. Stack

- **Node + transformers.js** (`@huggingface/transformers`), in-process, `npm
  install` and done. Chosen to match the `LOCAL_INTELLIGENCE.md` local-first JS
  thesis and the eventual shippable target.
- Model runs on CPU, milliseconds per line after a one-time model download.
- *Alternative considered:* Python (sklearn IsolationForest, GLiNER) is lower
  friction for ML tinkering, but diverges from the Node-first target. Revisit
  only if a POC needs a tool Node lacks.

## 7. Success = what I learn (not KPIs)

This is a learning exercise; "done" means each POC answers its question:

- [x] **Log anomaly: DONE (2026-07-06).** Rules win on structured logs; model's
      only niche is messy free-text, where it's *calm but not yet proven to catch*.
      Rules-first verdict banked. (See §4.1 RESULT.)
- [ ] Command anomaly: sensible benign/suspicious split with a dozen examples.
- [ ] Router: clean local/cloud triage on held-out queries.
- [ ] Entity resolution: same/different pairs separate above a stable threshold.
- [ ] Overall: a defensible feel for **where Rung 0 is enough vs where Rung 1
      (fine-tune) is worth the labels.**

## 8. Open questions / next

- Which POC most *wants* to graduate to Rung 1? (Command anomaly is the likely
  candidate — "suspicious" is subtle and label-driven.)
- ~~Log anomaly: templating before embeddings — does the cheap layer cover most
  of the value?~~ **ANSWERED (§4.1):** yes on structured logs (rule beats model);
  the cheap layer is enough there. Model only earns its place on messy free-text.
- Router: collect real "which model handled this well" labels from usage to fuel
  a Rung-1 fine-tune.
- Datasets for the eventual fine-tune: `ai4privacy` (PII), public
  malicious-command corpora, public log-anomaly sets (HDFS, BGL).
