#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONPATH=/home/ubuntu/wildfire_refactor:/home/ubuntu/wildfire_refactor/src:/home/ubuntu/wildfire_refactor/scripts
export PYTHONUNBUFFERED=1

MASK=/home/ubuntu/model_outputs/model_rd/augsep/F8D_R5_R6_R7_split_strict_region_experiment/maps/f8d_aug_region_id_r5_r6_r7_split_block4_uint8.npy
SOURCE_F4B=/home/ubuntu/model_outputs/model_rd/augsep/F4B_build_missing_heavy_artifacts_and_recreate_b4
SOURCE_F7A=/home/ubuntu/model_outputs/model_rd/augsep/F7A_august_four_region_expert_models_and_policies
TS=$(date -u +%Y%m%dT%H%M%SZ)

for RID in 5 6 7; do
  ROOT=/home/ubuntu/model_outputs/model_rd/augsep/F8D_R${RID}_split_strict_region_only_spatiotemporal_expert
  mkdir -p "${ROOT}/logs"
  LOG="${ROOT}/logs/f8d_r${RID}_split_strict_full_run_${TS}.log"
  nohup python3 scripts/run_f8b_r2_strict_region_only_spatiotemporal_expert.py \
    --pair augsep \
    --region-id "${RID}" \
    --region-mask-path "${MASK}" \
    --source-f4b-root "${SOURCE_F4B}" \
    --source-f7a-root "${SOURCE_F7A}" \
    --output-root "${ROOT}" \
    --tile-size 128 \
    --stride 64 \
    --sequence-length 6 \
    --model-family convgru_unet_attention_strict_region_only_f8d_r5_r6_r7_split \
    --max-epochs 30 \
    --batch-size 2 \
    --patience 6 \
    --plot-years 2019 2020 2021 2022 \
    --focus-years 2021 2022 \
    --write-summary \
    --print-summary > "${LOG}" 2>&1 &
  PID=$!
  echo "${PID}" > "${ROOT}/logs/current_pid.txt"
  echo "F8D R${RID} PID ${PID} LOG ${LOG}"
done
