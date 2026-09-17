#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

STAMP="$(date +%Y%m%d_%H%M%S)"

if [[ -f .env ]]; then set -a; source .env; set +a; fi
if [[ -f ../.env ]]; then set -a; source ../.env; set +a; fi

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PYTHONPATH:-$PWD}:${PWD}/eval"
DATA_PATH="${DATA_PATH:-benchmark/MMSearchPlus/train.json}"
SKILL_MD="${SKILL_MD:-memory_bank/default_skill/SKILL.md}"
IMAGE_FOLDER="${IMAGE_FOLDER:-benchmark/MMSearchPlus/images}"
ARMS="${ARMS:-mentor_e}"
ROLLOUTS="${ROLLOUTS:-2}"
WORKERS="${WORKERS:-4}"
SEED_BASE="${SEED_BASE:-42}"
RUN_NAME="${RUN_NAME:-eval_${STAMP}}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-1.0}"
MAX_TOKENS="${MAX_TOKENS:-8192}"
IMAGE_SEARCH_MAX_CALLS="${IMAGE_SEARCH_MAX_CALLS:-5}"
WEB_SEARCH_MAX_CALLS="${WEB_SEARCH_MAX_CALLS:-7}"
E_LIBRARY_DIR="${E_LIBRARY_DIR:-memory_bank/default_experience}"
E_TOP_K="${E_TOP_K:-3}"
E_ATTACH_IMAGES="${E_ATTACH_IMAGES:-0}"
ENABLED_TOOLS="${ENABLED_TOOLS:-web_search, image_search, visit, code_interpreter}"

export ENABLED_TOOLS
export JUDGE_PROTOCOL="${JUDGE_PROTOCOL:-vdr}"

if [[ -z "${REASONING_MODEL_NAME:-}" ]]; then
  echo "ERROR: set REASONING_MODEL_NAME" >&2
  exit 1
fi


CMD=(
  "$PYTHON_BIN" -u -m eval.v_cues.run_eval
  --data-path "$DATA_PATH"
  --skill-md "$SKILL_MD"
  --image-folder "$IMAGE_FOLDER"
  --arms "$ARMS"
  --rollouts "$ROLLOUTS"
  --workers "$WORKERS"
  --seed-base "$SEED_BASE"
  --run-name "$RUN_NAME"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --max-tokens "$MAX_TOKENS"
  --image-search-max-calls "$IMAGE_SEARCH_MAX_CALLS"
  --web-search-max-calls "$WEB_SEARCH_MAX_CALLS"
)

if [[ -n "$E_LIBRARY_DIR" ]]; then
  CMD+=(--e-library-dir "$E_LIBRARY_DIR")
  CMD+=(--e-top-k "$E_TOP_K")
fi

if [[ "$E_ATTACH_IMAGES" == "1" || "$E_ATTACH_IMAGES" == "true" || "$E_ATTACH_IMAGES" == "TRUE" ]]; then
  CMD+=(--e-attach-images)
fi

echo "[run] DATA_PATH=$DATA_PATH"
echo "[run] SKILL_MD=$SKILL_MD"
echo "[run] IMAGE_FOLDER=$IMAGE_FOLDER"
echo "[run] ARMS=$ARMS"
echo "[run] ROLLOUTS=$ROLLOUTS WORKERS=$WORKERS SEED_BASE=$SEED_BASE"
echo "[run] REASONING_MODEL_NAME=$REASONING_MODEL_NAME"
echo "[run] RUN_NAME=$RUN_NAME"
echo "[run] JUDGE_PROTOCOL=$JUDGE_PROTOCOL"
echo "[run] ENABLED_TOOLS=$ENABLED_TOOLS"
if [[ -n "$E_LIBRARY_DIR" ]]; then
  echo "[run] E_LIBRARY_DIR=$E_LIBRARY_DIR E_TOP_K=$E_TOP_K E_ATTACH_IMAGES=$E_ATTACH_IMAGES"
fi

"${CMD[@]}"