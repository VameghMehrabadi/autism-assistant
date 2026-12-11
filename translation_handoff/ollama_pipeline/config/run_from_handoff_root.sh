#!/usr/bin/env bash
# Run from the translation_handoff/ directory.
# Usage: bash ollama_pipeline/config/run_from_handoff_root.sh [LIMIT]
set -euo pipefail

LIMIT="${1:-0}"
PYTHON="${PYTHON:-py -3}"

$PYTHON ollama_pipeline/scripts/translate_mentalchat16k_ollama.py \
  --input input/original_dataset/mentalchat16k_en_for_translation.jsonl \
  --output output/mentalchat16k_fa.jsonl \
  --model "${OLLAMA_MODEL:-translategemma:4b}" \
  --url "${OLLAMA_URL:-http://localhost:11434}" \
  --timeout "${TIMEOUT:-600}" \
  --retries "${RETRIES:-5}" \
  --limit "$LIMIT"
