#!/usr/bin/env bash
# CPU-only refresh of Capped Noisy-OR fusion, 5% clean-human FPR threshold calibration
# (Dugan et al., ACL 2024 / RAID; Hans et al., ICML 2024 / Binoculars), and report tables
# over cached base-detector scores (no LLM generation or scoring re-run needed).
#
# Usage: bash scripts/rerun_fusion_eval.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
export USE_TF=0 USE_FLAX=0 TF_CPP_MIN_LOG_LEVEL=3
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 TQDM_DISABLE=${TQDM_DISABLE:-1}
export LM25_ZS_PRIMARY=${LM25_ZS_PRIMARY:-gemma-2-2b}

OUT_DIR=$($PY -c "from src.utils import OUTPUTS; print(OUTPUTS)")
GENS=(
  Qwen/Qwen2.5-0.5B-Instruct
  Qwen/Qwen2.5-1.5B-Instruct
  Qwen/Qwen2.5-3B-Instruct
  Qwen/Qwen2.5-7B-Instruct
)

for GEN in "${GENS[@]}"; do
  TAG=${GEN##*/}
  echo "=== [$(date '+%m-%d %H:%M')] Fusion + 5% human-FPR eval: $TAG"
  for DEF in none normguard; do
    "$PY" -m src.detectors.fusion --gen_model "$GEN" --defense "$DEF"
    "$PY" -m src.detectors.fusion --gen_model "$GEN" --defense "$DEF" --no_wm --name fusion_nowm
    "$PY" -m src.detectors.fusion --gen_model "$GEN" --defense "$DEF" --holdout_attack \
      --sup sup_xlm-roberta-base_clean --sup_vi sup_phobert-base-v2_clean --name fusion_loao
  done
  "$PY" -m src.evaluation.evaluate --gen_model "$GEN" --thr_mode fpr5
  "$PY" -m src.evaluation.make_tables --gen_model "$GEN" --out "$OUT_DIR/report_tables/$TAG"
done

"$PY" -m src.evaluation.size_axis --gen_models "${GENS[@]}"
echo "ALL_DONE rerun_fusion_eval"
