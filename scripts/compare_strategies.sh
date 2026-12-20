#!/usr/bin/env bash
# Reproduces the strategy comparison in the README: the same 30 HumanEvalFix
# tasks and the same 15-step budget for every setup, judged with DeepEval.
# Takes about 2 hours on an M3 Pro laptop. Re-running resumes unfinished runs.
set -euo pipefail

MODEL="${MODEL:-qwen3:8b}"
JUDGE="${JUDGE:-$MODEL}"
N="${N:-30}"
SEED="${SEED:-0}"
PREFIX="${PREFIX:-v2}"

runs=(
  "single  replace"
  "rescue  replace"
  "review  replace"
  "single  lines"
)

dirs=()
for spec in "${runs[@]}"; do
  read -r strategy edit <<<"$spec"
  name="$PREFIX-$strategy-$edit"
  dirs+=("runs/$name")
  echo "=== $name ==="
  codeact eval --model "$MODEL" --strategy "$strategy" --edit-mode "$edit" \
    --limit "$N" --seed "$SEED" --name "$name" --judge-model "$JUDGE" \
    > "runs/log-$name.txt" 2>&1
  grep "Pass@1" "runs/$name/report.md"
done

codeact report "${dirs[@]}" --out "runs/comparison-$PREFIX.md"
