#!/usr/bin/env bash
# Fetch the real Loghub BGL sample (labeled per line: col1 '-' = normal, else = alert type).
set -euo pipefail
mkdir -p "$(dirname "$0")/data" && cd "$(dirname "$0")/data"
curl -sSL -o BGL_2k.log "https://raw.githubusercontent.com/logpai/loghub/master/BGL/BGL_2k.log"
wc -l BGL_2k.log
