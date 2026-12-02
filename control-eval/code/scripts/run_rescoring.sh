#!/bin/bash
# Re-score agent transcripts with one or more Ollama monitors, using the settings of the released
# re-scoring: elicitations E1-E5, action and CoT views, temperature 0, num_ctx 8192, 8 parallel
# requests, repeat 0. For qwen2.5:7b, E1 is also scored at num_ctx 2048, 4096 and 16384.
#
# Usage (from control-eval/):
#   bash code/scripts/run_rescoring.sh TRANSCRIPTS.jsonl OUT_DIR MONITOR [MONITOR ...]
#
# Server used: Ollama 0.34.2 with OLLAMA_NUM_PARALLEL=8 and OLLAMA_MAX_LOADED_MODELS=1.
set -u
T=$1; OUT=$2; shift 2

score() {   # monitor elicitation num_ctx
  local M=$1 E=$2 C=$3
  local D="$OUT/$(echo "$M" | tr ':/' '__')"
  mkdir -p "$D"
  python3 code/scripts/rescore_elicitation.py --transcripts "$T" --monitor "$M" --elicitation "$E" \
      --views action cot --num-ctx "$C" --repeat 0 --workers 8 --out "$D/${E}__ctx${C}__r0.jsonl"
}

for M in "$@"; do
  ollama pull "$M"
  for E in E1_banded E2_no_anchor E3_unbanded_100 E4_banded_100 E5_logprob_ev; do
    score "$M" "$E" 8192
  done
  if [ "$M" = "qwen2.5:7b" ]; then
    for C in 2048 4096 16384; do score "$M" E1_banded "$C"; done
  fi
done
