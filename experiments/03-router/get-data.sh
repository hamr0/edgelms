#!/usr/bin/env bash
# Fetch RouterBench (real per-query correctness for 11 LLMs) and extract a clean CSV:
# each row = a prompt + whether the SMALL model (Mistral-7B) and the LARGE model (GPT-4)
# got it right. The honest difficulty label writes itself — "escalate-worthy" = the small
# model failed. No fixtures, no hand-labeling: the labels are real model outcomes.
set -euo pipefail
mkdir -p "$(dirname "$0")/data" && cd "$(dirname "$0")/data"

curl -fsSL -o routerbench_0shot.pkl \
  "https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl"

python3 - <<'PY'
import pandas as pd, csv, re, ast
df = pd.read_pickle("routerbench_0shot.pkl")
SMALL, LARGE = "mistralai/mistral-7b-chat", "gpt-4-1106-preview"
sc = pd.to_numeric(df[SMALL], errors="coerce")
lc = pd.to_numeric(df[LARGE], errors="coerce")

def text(p):
    if isinstance(p, (list, tuple)):
        p = " ".join(map(str, p))
    else:
        s = str(p)
        if s.startswith("["):                       # stringified python list -> real text
            try:
                v = ast.literal_eval(s)
                if isinstance(v, (list, tuple)): s = " ".join(map(str, v))
            except Exception: pass
        p = s
    return re.sub(r"\s+", " ", p).strip()

with open("router.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_id", "eval_name", "small_correct", "large_correct", "prompt"])
    n = 0
    for i in range(len(df)):
        if pd.isna(sc.iloc[i]) or pd.isna(lc.iloc[i]): continue
        w.writerow([df.iloc[i]["sample_id"], df.iloc[i]["eval_name"],
                    int(sc.iloc[i] >= 0.5), int(lc.iloc[i] >= 0.5), text(df.iloc[i]["prompt"])])
        n += 1
print(f"wrote router.csv: {n} rows")
print(f"escalate-worthy (small wrong) base rate: {(sc<0.5).mean():.3f}")
PY
wc -l router.csv
