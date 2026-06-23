#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/wildfire_refactor

export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1
export WILDFIRE_BLOCK_BURN_CACHE=/home/ubuntu/model_outputs/block4_monthly_burn_cache_v1

BASE=/home/ubuntu/model_outputs/model_rd/octnov/O5_october_all_regions_deep_candidates
LOG_DIR="${BASE}/logs"
mkdir -p "${LOG_DIR}"

RUN_TS="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="${LOG_DIR}/o5_remaining_regions_train_${RUN_TS}.log"

echo "O5 October remaining-region specialist training"
echo "started_at=$(date -Is)"
echo "base=${BASE}"
echo "log_path=${LOG_PATH}"
echo "regions=2 3 4 5 6 7"
echo "gpu_status_before:"
nvidia-smi || true

POLICY_TOPKS=(0 2 5 10 20 50 100 150 250 500 750 1000 1500 2000 5000 10000 20000 50000)

run_step() {
  local step_name="$1"
  shift
  echo
  echo "===== ${step_name} ====="
  echo "started_at=$(date -Is)"
  "$@"
  echo "finished_at=$(date -Is)"
}

run_step "O5/O1A 12m BCE-Dice ConvGRU-U-Net for R2-R7" \
  python3 scripts/run_o1_october_r1_region_convgru_unet.py \
    --pair octnov \
    --target-month 10 \
    --regions 2 3 4 5 6 7 \
    --loss-mode bce_dice \
    --output-root "${BASE}/O1A_remaining_regions_bce_dice" \
    --sequence-length 12 \
    --anchor-lag-months 3 \
    --history-ingest-lag-months 2 \
    --base-channels 96 \
    --max-epochs-region 36 \
    --patience-region 8 \
    --batch-size 56 \
    --num-workers 10 \
    --seed 1042 \
    --policy-mode topk_only \
    --policy-topks "${POLICY_TOPKS[@]}" \
    --resume-existing \
    --print-summary

run_step "O5/O1B 12m precision focal/Tversky ConvGRU-U-Net for R2-R7" \
  python3 scripts/run_o1_october_r1_region_convgru_unet.py \
    --pair octnov \
    --target-month 10 \
    --regions 2 3 4 5 6 7 \
    --loss-mode precision_focal \
    --focal-alpha 0.85 \
    --focal-gamma 2.5 \
    --tversky-fp-weight 0.80 \
    --tversky-fn-weight 0.20 \
    --output-root "${BASE}/O1B_remaining_regions_precision_focal" \
    --sequence-length 12 \
    --anchor-lag-months 3 \
    --history-ingest-lag-months 2 \
    --base-channels 96 \
    --max-epochs-region 36 \
    --patience-region 8 \
    --batch-size 56 \
    --num-workers 10 \
    --seed 2042 \
    --policy-mode topk_only \
    --policy-topks "${POLICY_TOPKS[@]}" \
    --reuse-tile-index \
    --tile-index-source-root "${BASE}/O1A_remaining_regions_bce_dice" \
    --resume-existing \
    --print-summary

run_step "O5/O2B 24m precision focal/Tversky ConvGRU-U-Net for R2-R7" \
  python3 scripts/run_o1_october_r1_region_convgru_unet.py \
    --pair octnov \
    --target-month 10 \
    --regions 2 3 4 5 6 7 \
    --loss-mode precision_focal \
    --focal-alpha 0.85 \
    --focal-gamma 2.5 \
    --tversky-fp-weight 0.80 \
    --tversky-fn-weight 0.20 \
    --output-root "${BASE}/O2B_remaining_regions_long_context_precision_focal" \
    --sequence-length 24 \
    --anchor-lag-months 3 \
    --history-ingest-lag-months 2 \
    --base-channels 128 \
    --max-epochs-region 32 \
    --patience-region 7 \
    --batch-size 20 \
    --num-workers 4 \
    --seed 3042 \
    --policy-mode topk_only \
    --policy-topks "${POLICY_TOPKS[@]}" \
    --reuse-tile-index \
    --tile-index-source-root "${BASE}/O1A_remaining_regions_bce_dice" \
    --resume-existing \
    --print-summary

echo
echo "finished_at=$(date -Is)"
echo "gpu_status_after:"
nvidia-smi || true
echo "O5 remaining-region training complete"
