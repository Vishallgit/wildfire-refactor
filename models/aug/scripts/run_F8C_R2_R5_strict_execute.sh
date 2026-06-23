#!/usr/bin/env bash
set -euo pipefail

cd /home/ubuntu/wildfire_refactor
export WILDFIRE_OUTPUT_ROOT=/home/ubuntu/model_outputs
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONPATH=/home/ubuntu/wildfire_refactor:/home/ubuntu/wildfire_refactor/src:/home/ubuntu/wildfire_refactor/scripts

MASK=/home/ubuntu/model_outputs/model_rd/augsep/F8C_R2_R5_split_strict_region_experiment/maps/f8c_aug_region_id_r2_r5_split_block4_uint8.npy

launch_region() {
  local rid="$1"
  local root="/home/ubuntu/model_outputs/model_rd/augsep/F8C_R${rid}_split_strict_region_only_spatiotemporal_expert"
  mkdir -p "$root/logs"
  local ts
  ts="$(date -u +%Y%m%dT%H%M%SZ)"
  local log="$root/logs/f8c_r${rid}_split_strict_full_run_${ts}.log"

  nohup python3 scripts/run_f8b_r2_strict_region_only_spatiotemporal_expert.py \
    --pair augsep \
    --region-id "$rid" \
    --region-mask-path "$MASK" \
    --source-f4b-root /home/ubuntu/model_outputs/model_rd/augsep/F4B_build_missing_heavy_artifacts_and_recreate_b4 \
    --source-f7a-root /home/ubuntu/model_outputs/model_rd/augsep/F7A_august_four_region_expert_models_and_policies \
    --output-root "$root" \
    --tile-size 128 \
    --stride 64 \
    --sequence-length 6 \
    --model-family convgru_unet_attention_strict_region_only_f8c_r2_r5_split \
    --max-epochs 30 \
    --batch-size 2 \
    --patience 6 \
    --plot-years 2019 2020 2021 2022 \
    --focus-years 2021 2022 \
    --write-summary \
    --print-summary > "$log" 2>&1 &

  local pid="$!"
  printf '%s\n' "$pid" > "$root/logs/current_pid.txt"
  printf 'F8C R%s PID %s LOG %s\n' "$rid" "$pid" "$log"
}

launch_region 2
launch_region 5
