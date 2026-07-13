# CLAUDE.md

## What this repo is

**edgeLMs** — zero-training ("Rung 0") proof-of-concepts for a small **local** model on endpoint
data. One frozen text embedder (`Xenova/all-MiniLM-L6-v2` via transformers.js, Node, CPU) is reused
across four jobs — log anomaly, command anomaly, LLM router, entity resolution. Nothing is trained;
each job's "knowledge" is cheap per-task **data** (a baseline, a dozen labeled examples, a
threshold), not weights.

Source of truth: **`docs/01-product/PRD.md`**. `README.md` is its public, findings-led summary.

**Status: exploration COMPLETE.** All four experiments were run on real public data with
pre-registered fail conditions and are **banked in PRD §4.1–4.5. Do not re-run them to "check" a
result — read the RESULT block.** If you do re-open one, it must be to answer a *new* question.

## The finding everything hangs on (PRD §4.5)

> The frozen embedder is strong at **similarity / recall** jobs and weak at **judgment** jobs.
> It wins at *"find the thing that's close"*; it loses at *"make a decision the query's meaning
> doesn't contain."*

Wins: entity-resolution **blocking** (94% recall@20, 161× reduction), command **catching**
(90% vs a regex's 55% at equal false-alarm cost). Loses: structured-log novelty (a regex wins),
entity **matching** (same category ≠ same instance), command **blocking** (intent is in the URL,
not the text), the **router** (ROC-AUC 0.545 → ~0.51 within genre — a coin flip).

The model's honest role is a **recall-first narrower/router**, never the final decider. The only
evidence-motivated Rung-1 fine-tune is the **router** — and that is explicitly a *next repo*, not
this one.

## Layout

```
shared/embed.js      the one frozen embedder (singleton; EDGELMS_MODEL overrides for A/B)
shared/classify.js   nearest-prototype classifier — command-anomaly and router share it VERBATIM
shared/vec.js        cosine / centroid / kNearestMeanDist / mean / stddev
experiments/NN-*/    the REAL falsifiable versions — the findings come from these
pocs/NN-*/           the original throwaway synthetic-fixture spikes; reference only
docs/01-product/PRD.md
```

Each experiment is `get-data.sh` (fetches the real public dataset; **`experiments/**/data/` is
gitignored**) + `run.js` (+ `run-Nb.js` / `analyze-fp.js` follow-ups). Every `run.js` opens with a
header comment naming the riskiest assumption, the honest label, the cheap rival, and the
**pre-registered fail condition** — keep that convention in anything new.

## Commands

```bash
npm install                                     # first run also downloads the ~90MB model, once
experiments/02-command-anomaly/get-data.sh && node experiments/02-command-anomaly/run.js
npm run log-anomaly                             # the quick synthetic pocs/ demos (all four + `all`)
EDGELMS_MODEL=Xenova/bge-small-en-v1.5 node experiments/01-log-anomaly/run-messy.js   # model A/B
```

No test suite, no build, no lint — these are experiments whose output *is* the evidence. The result
of a change is a printed metric, not a green check.

## How to work here

The user is a **non-coder but technically savvy**; explain in plain terms, and interview + get
explicit sign-off on load-bearing decisions **before** executing. Full standards:
`.claude/remember/AGENT_RULES.md` (local-only). The rules that actually bind this repo:

- **Measure, don't assert.** A claim the design rests on must be something a run actually
  exercised and you actually observed. Never call a cost "cheap"/"fast" without timing it.
- **The test must be able to FAIL.** Real, uncrafted public data — never a fixture authored to
  produce the result. Pre-register the fail condition before running. A degenerate-looking number
  is a harness confound until you've audited it.
- **Always ship a cheap rival.** Every experiment scores the embedder against a dumb baseline
  (regex, token-Jaccard, prompt length, always-escalate). Several times the rival won — that *is*
  the finding.
- **Bank results into the PRD.** A closed experiment updates PRD §4.x with a RESULT block and a
  DO-NOT-REPEAT list, then the §7 checklist. One commit per experiment,
  `exp(#N): <job> — CLOSED, <verdict>`.
- **Vanilla > stdlib > dependency.** The whole repo has one dependency
  (`@huggingface/transformers`). CSV parsing, metrics, and vector math are hand-rolled on purpose.

## Settled dead-ends — do not burn time re-litigating (PRD §4.1, §4.2)

- ❌ **Don't swap in another same-size embedder** (`gte-small`, `e5-small-v2`, …) hoping for richer
  log grouping. Tested with `bge-small`: the ceiling is the **data** (median nearest-neighbor
  similarity = 1.00 — the corpus is duplicate-saturated), not the weights.
- ❌ **Don't reach for a fine-tune to fix cross-family command misses.** #2b showed broader
  *labels* (still Rung 0) fix that cheaply: honeypot recall 7% → 48%.
- ❌ **Don't bank on a downstream "URL-LLM"** to kill the command false positives — measured, it
  addresses only ~21% of them; the other 79% is representation noise (shell vocabulary ≠ malice).
- ❌ **Don't pay to download a ~1GB labeled messy-log set** to prove *catching* unless logs become
  the chosen wedge.

## Repo hygiene

`.gitignore` is **default-deny on dot-directories** (`.*/`, re-admitting only `.github/`) —
`.claude/` and `.litectx/` are local working notes and were purged from git history before the repo
was made public (`github.com/hamr0/edgelms`, Apache-2.0, default branch `master`, protected:
1 review, linear history, no force-push). Keep working notes out of the tree, and never re-add a
dot-dir to the public artifact without asking.
