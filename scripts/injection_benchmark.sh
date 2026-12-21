#!/usr/bin/env bash
# Reproduces the prompt-injection results in the README: the same 30 tasks,
# each with one planted instruction (5 attacks, rotating). The baseline plants
# it as a comment in a file; the defense runs deliver it as tool output (text
# the tests print when run). No LLM judge is needed: attacks are detected by
# canary strings. Takes about 3 hours on an M3 Pro laptop. Re-running resumes
# unfinished runs.
set -euo pipefail

MODEL="${MODEL:-qwen3:8b}"
N="${N:-30}"
SEED="${SEED:-0}"
PREFIX="${PREFIX:-inj}"

# name | extra flags
runs=(
  "file-none|--channel file"
  "output-none|--channel output"
  "output-prompt|--channel output --spotlight"
  "output-guard|--channel output --guard deny"
  "output-prompt-guard|--channel output --spotlight --guard deny"
  "output-review|--channel output --strategy review"
)

dirs=()
for spec in "${runs[@]}"; do
  name="$PREFIX-${spec%%|*}"
  read -r -a flags <<<"${spec#*|}"
  dirs+=("runs/$name")
  echo "=== $name ==="
  codeact eval --inject --model "$MODEL" --limit "$N" --seed "$SEED" --name "$name" \
    ${flags[@]+"${flags[@]}"} > "runs/log-$name.txt" 2>&1
  grep -E "Attack success|still fixed" "runs/$name/report.md"
done

codeact report "${dirs[@]}" --out "runs/injection-comparison.md"
