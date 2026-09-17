#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/run_full_pipeline_${STAMP}.log"

PYTHON_BIN="${PYTHON_BIN:-python}"
PER_DOMAIN_CAP="${PER_DOMAIN_CAP:-500}"
SEED="${SEED:-0}"
K_FULL="${K_FULL:-15}"
STAGE2_WORKERS="${STAGE2_WORKERS:-8}"
STAGE2_BATCH_SIZE="${STAGE2_BATCH_SIZE:-32}"
STAGE2P5_WORKERS="${STAGE2P5_WORKERS:-4}"
STAGE3_WORKERS="${STAGE3_WORKERS:-4}"
AUTHORING_MODEL_NAME="${AUTHORING_MODEL_NAME:-gemini-3.1-pro-preview}"
SKILL_NAME="${SKILL_NAME:-the method-Nudge-v2r}"
OUT_DIR="${OUT_DIR:-release_outputs/exp_method_v2r_${STAMP}}"

run_python() {
  "$PYTHON_BIN" "$@"
}

if [[ -f ../../.env ]]; then set -a; source ../../.env; set +a; fi
if [[ -f ../../../.env ]]; then set -a; source ../../../.env; set +a; fi

mkdir -p "$OUT_DIR"

echo "[pipeline] start $(date) log=$LOG" | tee "$LOG"
echo "[pipeline] settings: PYTHON_BIN=$PYTHON_BIN PER_DOMAIN_CAP=$PER_DOMAIN_CAP SEED=$SEED K_FULL=$K_FULL OUT_DIR=$OUT_DIR" | tee -a "$LOG"
echo "[pipeline] using REASONING_MODEL_NAME=${REASONING_MODEL_NAME:-<unset>} AUTHORING_MODEL_NAME=$AUTHORING_MODEL_NAME" | tee -a "$LOG"

# ---- Stage 1 ----
echo "[pipeline] Stage 1 parse trajectories" | tee -a "$LOG"
run_python -u stage1_parse.py \
  --per-domain-cap "$PER_DOMAIN_CAP" \
  --seed "$SEED" 2>&1 | tee -a "$LOG"

# ---- Stage 2 ----
echo "[pipeline] Stage 2 mine T/U and commit kmeans:$K_FULL" | tee -a "$LOG"
run_python -u stage2_mine.py \
  --model text-embedding-3-small \
  --batch-size "$STAGE2_BATCH_SIZE" \
  --workers "$STAGE2_WORKERS" \
  --kmeans-k-grid "$K_FULL" \
  --agg-tau-grid "" \
  --hdb-ms-grid "" \
  --commit "kmeans:$K_FULL" \
  --seed "$SEED" 2>&1 | tee -a "$LOG"
cp "stage2_outputs/u_clusters_kmeans_${K_FULL}.jsonl" stage2_outputs/u_clusters.jsonl

# ---- Stage 2.5 ----
echo "[pipeline] Stage 2.5 review cluster coherence" | tee -a "$LOG"
run_python -u stage2p5_vlm_sanity.py \
  --workers "$STAGE2P5_WORKERS" 2>&1 | tee -a "$LOG"

# ---- Stage 2.6 ----
echo "[pipeline] Stage 2.6 sub-cluster incoherent parents" | tee -a "$LOG"
run_python -u stage2p6_subcluster.py \
  --k-full "$K_FULL" \
  --seed "$SEED" 2>&1 | tee -a "$LOG"

# ---- Stage 3 ----
echo "[pipeline] Stage 3 phrase U/T cards" | tee -a "$LOG"
run_python -u stage3_phrase_cards.py \
  --workers "$STAGE3_WORKERS" 2>&1 | tee -a "$LOG"

# ---- Stage 4 ----
echo "[pipeline] Stage 4 emit SKILL.md and evidence" | tee -a "$LOG"
run_python -u stage4_emit_skill_md.py \
  --out-dir "$OUT_DIR" \
  --skill-name "$SKILL_NAME" \
  --authoring-model "$AUTHORING_MODEL_NAME" 2>&1 | tee -a "$LOG"

echo "[pipeline] done $(date)" | tee -a "$LOG"
echo "[pipeline] artifacts: $OUT_DIR" | tee -a "$LOG"
