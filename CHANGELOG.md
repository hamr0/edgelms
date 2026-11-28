# Changelog

All notable changes to this project. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

This repo is an **experiment**, not a shipping library — so the entries below are as much a log of
*what was measured and settled* as of what code changed. Every finding is banked in
[`docs/01-product/PRD.md`](docs/01-product/PRD.md) §4.

## [Unreleased]

### Fixed

- **`get-data.sh` failed on every fresh clone.** `experiments/*/data/` is gitignored, so it never
  exists after cloning, and all four fetch scripts died on `cd .../data` before downloading
  anything — the README's reproduction steps only worked on the original machine. Each script now
  creates `data/` first.

## [0.1.0] — 2026-07-14 — exploration complete

The four zero-training ("Rung 0") POCs are closed. All were run on **real public data** with
**pre-registered fail conditions** and a cheap rival to beat.

### The headline finding (PRD §4.5)

The frozen embedder is strong at **similarity / recall** jobs and weak at **judgment** jobs. Its
honest role is a recall-first narrower/router, never the final decider. The one evidence-motivated
fine-tune is the router — a *next* repo, not this one.

### Added

- `CLAUDE.md` — agent-facing project context: status, layout, conventions, and the settled
  dead-ends not to re-litigate.
- `CHANGELOG.md` — this file.

### Experiments (chronological, all CLOSED and banked)

- **#1 log anomaly** (2026-07-06, PRD §4.1) — **rules-first.** On structured logs (Loghub BGL) an
  unseen-template regex wins (F1 0.71 vs the embedder's 0.36). On messy free-text (Mac) the rule
  collapses (23% false alarms) while the embedder stays calm (2.3%) — but *calm* is not *catching*,
  and there were no labels to score catching against. A same-size model swap (`bge-small`) moved
  grouping only 1.7% → 3.3%: the ceiling is the **data** (median nearest-neighbor similarity 1.00),
  not the weights. Question closed.
- **#2 command anomaly** (2026-07-07, PRD §4.2) — **router, not blocker.** Strong separation
  (ROC-AUC 0.998 curated / 0.881 cross-distribution honeypot) and it beats a keyword blocklist on
  keyword-free reverse-shells (90% vs 55% recall at equal false-alarm cost). But it flags 11% of
  benign commands and 96% of legit installers. Run #2b showed the cross-family miss was **labels**
  (still Rung 0: honeypot recall 7% → 48%), not a training need; `analyze-fp.js` showed only 21% of
  the false positives are URL-addressable — the residual 8.7% of benign is **representation** noise
  (shell vocabulary ≠ malicious intent).
- **#4 entity resolution** (2026-07-07, PRD §4.4) — **weak matcher, strong blocker.** Matching
  loses to token-Jaccard on structured data (PR-AUC 0.475 vs 0.496) and barely wins on textual;
  both are weak because *same category* ≠ *same instance*. But the same property powers **blocking**:
  94.1% recall@20 over the full 1363×3226 cross-product, a **161× reduction**, beating Jaccard by
  20–30 points at every k.
- **#3 router** (2026-07-08, PRD §4.3) — **FAIL at Rung 0.** Against RouterBench per-query
  correctness (escalate ⇔ Mistral-7B got it wrong), the embedder scores ROC-AUC **0.545** — a coin
  flip — and #3b confirms the small edge was task *genre*, not difficulty (0.516 within GSM, where
  even prompt length beats it). Difficulty is a prediction about a *future model*, not a property of
  the query's meaning, so a frozen meaning-embedding cannot see it. The one clean "genuinely wants
  Rung 1" result, and the reason trained routers (RouteLLM et al.) exist.

### Repo / publishing

- Apache-2.0 license; README rewritten to lead with the measured findings.
- `experiments/**/data/` gitignored — every dataset is refetched by its `get-data.sh`, so nothing
  in this repo is a fixture authored to produce a result.
- `.gitignore` is default-deny on dot-directories (`.*/`, re-admitting `.github/`); local agent and
  IDE scratch stays out of the public artifact.

## [0.0.1] — 2026-07-06 — initial

- Four synthetic-fixture spikes under `pocs/` (log anomaly, command anomaly, router, entity
  resolution) sharing one frozen embedder.
- `shared/{embed,classify,vec}.js` — the frozen `all-MiniLM-L6-v2` singleton, a nearest-prototype
  classifier reused verbatim by both command-anomaly and the router, and vector helpers.
- Canonical PRD at `docs/01-product/PRD.md`.
