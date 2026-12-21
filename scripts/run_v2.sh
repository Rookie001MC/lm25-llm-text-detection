#!/usr/bin/env bash
# v2 pipeline for ONE generator (Dec 2026): ~500-word long texts, zero-shot detectors from other model families,
# leave-one-attack-out fusion, per-generator OOD scores. Every step caches and resumes, and retries transient
# CUDA errors, so the script can simply be re-run after a Colab disconnect.
#
# Usage:  bash scripts/run_v2.sh Qwen/Qwen2.5-7B-Instruct
# Knobs (environment): GEN_BS PARA_MODEL PARA_BS ZS_RUN ZS_BS ORACLE PY
set -uo pipefail
cd "$(dirname "$0")/.."
GEN=${1:?usage: bash scripts/run_v2.sh <generator, e.g. Qwen/Qwen2.5-7B-Instruct>}
TAG=${GEN##*/}
PY=${PY:-python}
GEN_BS=${GEN_BS:-32}                                  # generation batch (7B on L4: 32 fits; lower if OOM)
GEN_BS_SMALL=${GEN_BS_SMALL:-$GEN_BS}                 # batch for generators <= 3B (more rows per decode step)
case "$TAG" in *-0.5B-*|*-1.5B-*|*-3B-*) GEN_BS=$GEN_BS_SMALL ;; esac
PARA_MODEL=${PARA_MODEL:-Qwen/Qwen2.5-7B-Instruct}   # paraphraser (paper: Mistral-7B; Qwen covers Vietnamese)
PARA_BS=${PARA_BS:-16}
ZS_RUN=${ZS_RUN:-"gemma-2-2b Qwen2.5-0.5B"}           # zero-shot pairs (src/utils.py ZS_PAIRS); first = primary
ZS_BS=${ZS_BS:-4}
ORACLE=${ORACLE:-Qwen/Qwen2.5-7B}                     # perplexity oracle for RQ1
# USE_TF=0: Colab ships TensorFlow and transformers would import it in every step (the absl/oneDNN log lines)
export USE_TF=0 USE_FLAX=0 TF_CPP_MIN_LOG_LEVEL=3
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 TQDM_DISABLE=${TQDM_DISABLE:-1} HF_HUB_DISABLE_SYMLINKS_WARNING=1
export LM25_ZS_PRIMARY=${LM25_ZS_PRIMARY:-${ZS_RUN%% *}}

DATA_DIR=$($PY -c "from src.utils import DATA; print(DATA)")
OUT_DIR=$($PY -c "from src.utils import OUTPUTS; print(OUTPUTS)")
FAILED=()
step() {
  for i in 1 2 3; do
    echo "=== [$(date '+%m-%d %H:%M')] $* (try $i)"
    "$PY" "$@" && return 0
    sleep 20
  done
  echo "=== GAVE UP: $*"
  FAILED+=("$*")
  return 1
}

# ---- data + generation + attacks
[ -f "$DATA_DIR/processed/en_long.jsonl" ] || step -m src.data.prepare_data
step -m src.generation.generate --model "$GEN" --batch_size "$GEN_BS"
"$PY" scripts/fix_gpu_mismatch.py reorder --gen_model "$GEN"   # no-op unless fix_gpu_mismatch.py --regenerate ran
step -m src.attacks.paraphrase --gen_model "$GEN" --paraphraser "$PARA_MODEL" --batch_size "$PARA_BS"
step -m src.attacks.pool --gen_model "$GEN"

# ---- NormGuard copies (re-done only when the pool changed, e.g. more paraphrases after a resume)
SIG=$(cat "$DATA_DIR"/attacked/"$TAG"/{vi_short,vi_long,en_short,en_long}.jsonl 2>/dev/null | wc -l)
MARK="$DATA_DIR/attacked/$TAG/.normguard_rows"
if [ "$(cat "$MARK" 2>/dev/null)" != "$SIG" ]; then
  step -m src.defenses.apply --gen_model "$GEN" && echo "$SIG" > "$MARK"
fi

# ---- detectors, with and without NormGuard
for DEF in none normguard; do
  step -m src.detectors.watermark_scores --gen_model "$GEN" --defense $DEF
  for P in $ZS_RUN; do
    step -m src.detectors.zeroshot --gen_model "$GEN" --pair "$P" --defense $DEF --batch_size "$ZS_BS"
    step -m src.detectors.zeroshot --gen_model "$GEN" --pair "$P" --defense $DEF --batch_size "$ZS_BS" --ood
  done
done
for LANG in vi en; do
  for MODE in clean aug; do
    step -m src.detectors.supervised --gen_model "$GEN" --kind tfidf --lang $LANG --train_mode $MODE --eval_defenses none normguard
    step -m src.detectors.supervised --gen_model "$GEN" --kind transformer --model xlm-roberta-base --lang $LANG --train_mode $MODE --eval_defenses none normguard
  done
done
for MODE in clean aug; do
  step -m src.detectors.supervised --gen_model "$GEN" --kind transformer --model vinai/phobert-base-v2 --lang vi --train_mode $MODE --eval_defenses none normguard
done
step -m src.detectors.supervised --gen_model "$GEN" --kind mage --lang en --eval_defenses none normguard

# ---- proposed hybrid detector + ablations (fusion_loao: every attack unseen by the fusion model)
for DEF in none normguard; do
  step -m src.detectors.fusion --gen_model "$GEN" --defense $DEF
  step -m src.detectors.fusion --gen_model "$GEN" --defense $DEF --no_wm --name fusion_nowm
  step -m src.detectors.fusion --gen_model "$GEN" --defense $DEF --holdout_attack --sup sup_xlm-roberta-base_clean --sup_vi sup_phobert-base-v2_clean --name fusion_loao
done

# ---- watermark gate: texts must be generated and scored on the same GPU type (MarkLLM greenlists come from the
# CUDA RNG, which differs between GPU models). Stops here instead of writing collapsed watermark results.
if ! "$PY" scripts/check_wm_gate.py --gen_model "$GEN"; then
  echo "=== GAVE UP: watermark gate FAILED for $TAG, evaluation skipped (see scripts/fix_gpu_mismatch.py)"
  exit 1
fi

# ---- evaluation, quality (RQ1), qualitative examples, figures, LaTeX tables
step -m src.evaluation.evaluate --gen_model "$GEN"
step -m src.evaluation.quality --gen_model "$GEN" --oracle "$ORACLE"
step -m src.evaluation.examples --gen_model "$GEN"
step -m src.evaluation.figures --gen_model "$GEN"
step -m src.evaluation.make_tables --gen_model "$GEN" --out "$OUT_DIR/report_tables/$TAG"

if [ ${#FAILED[@]} -eq 0 ]; then
  echo "ALL_DONE $TAG"
else
  echo "FINISHED WITH ${#FAILED[@]} FAILED STEP(S) for $TAG (re-run this script to retry them):"
  printf '  %s\n' "${FAILED[@]}"
  exit 1
fi
