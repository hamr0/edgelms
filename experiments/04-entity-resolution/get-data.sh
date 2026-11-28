#!/usr/bin/env bash
# Fetch REAL labeled entity-resolution benchmarks (ER-Magellan, via the ditto mirror).
# Each line is a pre-blocked candidate pair:  <left> \t <right> \t <label 0|1>
# where each record is serialized as "COL <field> VAL <value> ...".
# Non-matches are HARD (blocked to be plausible), so string-similarity alone struggles —
# a fair test of whether a text embedder adds value over cheap fuzzy matching.
#
#   Amazon-Google  — "Structured" (short product titles, shared tokens)
#   Abt-Buy        — "Textual"    (long descriptions, paraphrase)
# valid split is used ONLY to pick the operating threshold (no test leakage).
set -euo pipefail
mkdir -p "$(dirname "$0")/data" && cd "$(dirname "$0")/data"
base="https://raw.githubusercontent.com/megagonlabs/ditto/master/data/er_magellan"

curl -fsSL -o amazon-google.test.txt  "$base/Structured/Amazon-Google/test.txt"
curl -fsSL -o amazon-google.valid.txt "$base/Structured/Amazon-Google/valid.txt"
curl -fsSL -o abt-buy.test.txt        "$base/Textual/Abt-Buy/test.txt"
curl -fsSL -o abt-buy.valid.txt       "$base/Textual/Abt-Buy/valid.txt"

for f in *.txt; do
  printf '%-28s %5s pairs · %4s matches\n' "$f" "$(wc -l < "$f")" "$(awk -F'\t' '$NF==1' "$f" | wc -l)"
done
