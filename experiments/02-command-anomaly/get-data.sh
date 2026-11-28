#!/usr/bin/env bash
# Fetch the REAL command corpora for Experiment #2 (command anomaly) and rebuild
# the three cleaned class files. Nothing here is authored to pass — all three are
# public, pre-existing datasets. hard_negatives.txt is a committed control (lives
# one level up, not fetched here).
#
#   benign.txt   — NL2Bash: 12k real developer one-liners (StackOverflow/man pages)
#   honeypot.txt — real attacker commands parsed from public Cowrie SSH-honeypot logs
#   curated.txt  — real published reverse-shell payloads (InternalAllTheThings)
set -euo pipefail
mkdir -p "$(dirname "$0")/data" && cd "$(dirname "$0")/data"

command -v jq >/dev/null || { echo "need jq (honeypot parse)"; exit 1; }

# 1) BENIGN — NL2Bash all.cm
curl -fsSL -o nl2bash.cm \
  "https://raw.githubusercontent.com/TellinaTool/nl2bash/master/data/bash/all.cm"
sort -u nl2bash.cm | sed '/^[[:space:]]*$/d' > benign.txt

# 2) HONEYPOT — real Cowrie attacker commands (freq-aggregated across sensors)
curl -fsSL -o cowrie_reduced.json \
  "https://raw.githubusercontent.com/deroux/longitudinal-analysis-cowrie/HEAD/cowralyze/reduced.json"
jq -r '.[] | objects | .commands[]? | "\(.count)\t\(.input)"' cowrie_reduced.json \
  | awk -F'\t' '{c[$2]+=$1} END{for(k in c) print c[k]"\t"k}' \
  | sort -rn | cut -f2- > honeypot.txt

# 3) CURATED EXPLOIT — real published reverse-shell one-liners
curl -fsSL -o revshell_src.md \
  "https://raw.githubusercontent.com/swisskyrepo/InternalAllTheThings/main/docs/cheatsheets/shell-reverse-cheatsheet.md"
awk '/^```/{f=!f;next} f' revshell_src.md \
  | grep -E '/dev/tcp|mkfifo|socket|pty\.spawn|os\.execute|-e /bin/|exec [0-9]|socat|nc -|ncat |telnet .*\|' \
  | grep -vE '^#|#include|int |char |execve\(|Command::new|msfvenom|\.listen|package main' \
  | sed -E 's/^(user@[a-z]+\$|\S+@\S+\$) //' \
  | grep -vE '^\s*(socket\.destroy|Socket\.connect|lua: os\.execute|-x\(|Process p =|\.listen)' \
  | grep -vE '\{\s*$' \
  | sed 's/^[[:space:]]*//' | sort -u > curated.txt

wc -l benign.txt honeypot.txt curated.txt
