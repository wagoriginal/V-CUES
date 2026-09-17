#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

STAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -f .env ]]; then set -a; source .env; set +a; fi
if [[ -f ../.env ]]; then set -a; source ../.env; set +a; fi

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PYTHONPATH:-$PWD}:${PWD}/eval"
BENCH="${BENCH:-mmsp}"
TRAIN_JSON="${TRAIN_JSON:-benchmark/MMSearchPlus/train.json}"
IMAGE_FOLDER="${IMAGE_FOLDER:-benchmark/MMSearchPlus/images}"
S0_SKILL="${S0_SKILL:-memory_bank/default_skill/SKILL.md}"
RUN_NAME="${RUN_NAME:-experience_${BENCH}_${STAMP}}"
RUN_DIR="${RUN_DIR:-output/${RUN_NAME}}"
MEMORY_BANK_OUT="${MEMORY_BANK_OUT:-memory_bank/experience_${BENCH}_${STAMP}/SKILL.md}"
REFRESH_EVERY="${REFRESH_EVERY:-25}"
ROLLOUTS_PER_SAMPLE="${ROLLOUTS_PER_SAMPLE:-2}"
TOP_K="${TOP_K:-3}"
MAX_SAMPLES="${MAX_SAMPLES:-100}"
SEED_BASE="${SEED_BASE:-42}"
MODEL_NAME="${MODEL_NAME:-${REASONING_MODEL_NAME:-}}"
MINE_MODEL="${MINE_MODEL:-${E_MINE_MODEL:-gemini-3.1-pro-preview}}"
REVISE_MODEL="${REVISE_MODEL:-${E_REVISE_MODEL:-gemini-3.1-pro-preview}}"
TOOL_CONFIG_PATH="${TOOL_CONFIG_PATH:-}"
EXPERIENCE_MAX_ITEMS="${EXPERIENCE_MAX_ITEMS:-}"
ATTACH_E_IMAGES="${ATTACH_E_IMAGES:-0}"
ENABLED_TOOLS="${ENABLED_TOOLS:-web_search, image_search, visit, code_interpreter}"

export ENABLED_TOOLS

if [[ -z "${REASONING_MODEL_NAME:-}" && -z "$MODEL_NAME" ]]; then
  echo "ERROR: set REASONING_MODEL_NAME or MODEL_NAME" >&2
  exit 1
fi

CMD=(
  "$PYTHON_BIN" -u -m eval.v_cues.experience_v1.online_loop
  --bench "$BENCH"
  --train-json "$TRAIN_JSON"
  --image-folder "$IMAGE_FOLDER"
  --s0-skill "$S0_SKILL"
  --run-dir "$RUN_DIR"
  --memory-bank-out "$MEMORY_BANK_OUT"
  --refresh-every "$REFRESH_EVERY"
  --rollouts-per-sample "$ROLLOUTS_PER_SAMPLE"
  --top-k "$TOP_K"
  --max-samples "$MAX_SAMPLES"
  --seed-base "$SEED_BASE"
  --mine-model "$MINE_MODEL"
  --revise-model "$REVISE_MODEL"
)

if [[ -n "$MODEL_NAME" ]]; then
  CMD+=(--model-name "$MODEL_NAME")
fi

if [[ -n "$TOOL_CONFIG_PATH" ]]; then
  CMD+=(--tool-config-path "$TOOL_CONFIG_PATH")
fi

if [[ -n "$EXPERIENCE_MAX_ITEMS" ]]; then
  CMD+=(--experience-max-items "$EXPERIENCE_MAX_ITEMS")
fi

if [[ "$ATTACH_E_IMAGES" == "1" || "$ATTACH_E_IMAGES" == "true" || "$ATTACH_E_IMAGES" == "TRUE" ]]; then
  CMD+=(--attach-e-images)
fi

echo "[run] BENCH=$BENCH"
echo "[run] TRAIN_JSON=$TRAIN_JSON"
echo "[run] IMAGE_FOLDER=$IMAGE_FOLDER"
echo "[run] S0_SKILL=$S0_SKILL"
echo "[run] RUN_DIR=$RUN_DIR"
echo "[run] MEMORY_BANK_OUT=$MEMORY_BANK_OUT"
echo "[run] MODEL_NAME=${MODEL_NAME:-${REASONING_MODEL_NAME:-}}"
echo "[run] MINE_MODEL=$MINE_MODEL"
echo "[run] REVISE_MODEL=$REVISE_MODEL"
echo "[run] ENABLED_TOOLS=$ENABLED_TOOLS"
echo "[run] REFRESH_EVERY=$REFRESH_EVERY ROLLOUTS_PER_SAMPLE=$ROLLOUTS_PER_SAMPLE TOP_K=$TOP_K MAX_SAMPLES=$MAX_SAMPLES"

"${CMD[@]}"