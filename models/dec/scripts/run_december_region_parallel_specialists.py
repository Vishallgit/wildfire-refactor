#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_ROOT / "scripts" / "run_d1_december_region_convgru_unet.py"

REGION_NAMES = {
    1: "R1_north_top",
    2: "R2_east_northeast",
    3: "R3_central_south",
    4: "R4_west_southwest",
    5: "R5_lower_southeast_mainland",
    6: "R6_upper_southeast_transition",
    7: "R7_tasmania",
}


@dataclass
class RunningJob:
    region_id: int
    process: subprocess.Popen
    log_file: object
    log_path: Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run December regional ConvGRU/U-Net specialists with controlled "
            "two-at-a-time parallelism, then assemble a combined all-region output."
        )
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/home/ubuntu/model_outputs/model_rd/octdec/"
            "D6_stage5_compact_december_region_specialists/"
            "D6B_stage5_compact_precision_focal_parallel"
        ),
    )
    parser.add_argument("--regions", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7])
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--source-f4b-root",
        type=Path,
        default=Path("/home/ubuntu/model_outputs/model_rd/octdec/D1_inputs_no_b4_d2h_priors"),
    )
    parser.add_argument(
        "--region-mask-path",
        type=Path,
        default=Path(
            "/home/ubuntu/model_outputs/model_rd/augsep/"
            "F8D_R5_R6_R7_split_strict_region_experiment/maps/"
            "f8d_aug_region_id_r5_r6_r7_split_block4_uint8.npy"
        ),
    )
    parser.add_argument(
        "--stage5-root",
        type=Path,
        default=Path("/home/ubuntu/model_outputs/block4_shared_feature_store_fireseason_v1"),
    )
    parser.add_argument(
        "--tile-index-source-root",
        type=Path,
        default=Path(
            "/home/ubuntu/model_outputs/model_rd/octdec/"
            "D6_stage5_compact_december_region_specialists/"
            "D6A_stage5_compact_bce_dice_safe"
        ),
    )
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument("--stage5-anchor-month", type=int, default=9)
    parser.add_argument("--base-channels", type=int, default=80)
    parser.add_argument("--max-epochs-region", type=int, default=28)
    parser.add_argument("--patience-region", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=5042)
    parser.add_argument("--loss-mode", choices=["bce_dice", "precision_focal"], default="precision_focal")
    parser.add_argument("--focal-alpha", type=float, default=0.85)
    parser.add_argument("--focal-gamma", type=float, default=2.5)
    parser.add_argument("--tversky-fp-weight", type=float, default=0.80)
    parser.add_argument("--tversky-fn-weight", type=float, default=0.20)
    parser.add_argument("--policy-mode", choices=["mixed", "topk_only"], default="topk_only")
    parser.add_argument(
        "--policy-topks",
        type=int,
        nargs="+",
        default=[0, 2, 5, 10, 20, 50, 100, 150, 250, 500, 750, 1000, 1500, 2000, 5000, 10000, 20000, 50000],
    )
    parser.add_argument("--omp-threads", type=int, default=8)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--torch-interop-threads", type=int, default=2)
    parser.add_argument("--resume-existing", action="store_true", default=True)
    parser.add_argument("--no-merge-after", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    invalid = [r for r in args.regions if r not in REGION_NAMES]
    if invalid:
        raise ValueError(f"Invalid region IDs: {invalid}")
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be >= 1")
    if args.max_parallel > 2:
        print(
            f"[parallel] Requested max_parallel={args.max_parallel}; clamping to 2 to avoid RAM oversubscription.",
            flush=True,
        )
        args.max_parallel = 2
    if not TRAIN_SCRIPT.exists():
        raise FileNotFoundError(str(TRAIN_SCRIPT))
    for path in [args.region_mask_path, args.stage5_root, args.tile_index_source_root]:
        if not path.exists():
            raise FileNotFoundError(str(path))
    if not args.source_f4b_root.exists():
        print(
            f"[parallel] Optional source-f4b-root is absent; B4/D2H prior channels will be zero-filled: {args.source_f4b_root}",
            flush=True,
        )


def base_env(args: argparse.Namespace) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("WILDFIRE_OUTPUT_ROOT", "/home/ubuntu/model_outputs")
    env["HDF5_USE_FILE_LOCKING"] = "FALSE"
    env["OMP_NUM_THREADS"] = str(args.omp_threads)
    env["MKL_NUM_THREADS"] = str(args.omp_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.omp_threads)
    env["NUMEXPR_NUM_THREADS"] = str(args.omp_threads)
    env["WILDFIRE_TORCH_THREADS"] = str(args.torch_threads)
    env["WILDFIRE_TORCH_INTEROP_THREADS"] = str(args.torch_interop_threads)
    return env


def region_root(args: argparse.Namespace, region_id: int) -> Path:
    return args.output_root / "region_runs" / f"region_{region_id}_{REGION_NAMES[region_id]}"


def model_checkpoint(root: Path, region_id: int) -> Path:
    return root / "models" / f"region_{region_id}_{REGION_NAMES[region_id]}" / "best_model.pt"


def region_command(args: argparse.Namespace, region_id: int, out_root: Path) -> list[str]:
    cmd = [
        args.python,
        str(TRAIN_SCRIPT),
        "--target-month",
        "12",
        "--regions",
        str(region_id),
        "--output-root",
        str(out_root),
        "--source-f4b-root",
        str(args.source_f4b_root),
        "--region-mask-path",
        str(args.region_mask_path),
        "--stage5-feature-mode",
        "compact",
        "--stage5-root",
        str(args.stage5_root),
        "--stage5-anchor-month",
        str(args.stage5_anchor_month),
        "--allow-missing-b4-d2h-priors",
        "--sequence-length",
        str(args.sequence_length),
        "--base-channels",
        str(args.base_channels),
        "--max-epochs-region",
        str(args.max_epochs_region),
        "--patience-region",
        str(args.patience_region),
        "--batch-size",
        str(args.batch_size),
        "--num-workers",
        str(args.num_workers),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--loss-mode",
        str(args.loss_mode),
        "--focal-alpha",
        str(args.focal_alpha),
        "--focal-gamma",
        str(args.focal_gamma),
        "--tversky-fp-weight",
        str(args.tversky_fp_weight),
        "--tversky-fn-weight",
        str(args.tversky_fn_weight),
        "--policy-mode",
        str(args.policy_mode),
        "--policy-topks",
        *[str(k) for k in args.policy_topks],
        "--reuse-tile-index",
        "--tile-index-source-root",
        str(args.tile_index_source_root),
        "--plot-years",
        "2019",
        "2020",
        "2021",
        "2022",
        "--focus-years",
        "2021",
        "2022",
        "--print-summary",
    ]
    if args.resume_existing:
        cmd.append("--resume-existing")
    cmd.extend(["--seed", str(args.seed + region_id)])
    return cmd


def launch_region(args: argparse.Namespace, region_id: int, env: dict[str, str]) -> RunningJob:
    out_root = region_root(args, region_id)
    log_dir = args.output_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"region_{region_id}_{REGION_NAMES[region_id]}.log"
    log_file = log_path.open("ab")
    cmd = region_command(args, region_id, out_root)
    header = (
        f"\n\n===== REGION {region_id} {REGION_NAMES[region_id]} START {utc_now()} =====\n"
        + " ".join(cmd)
        + "\n"
    )
    log_file.write(header.encode("utf-8"))
    log_file.flush()
    print(f"[parallel] Launching R{region_id}; log={log_path}", flush=True)
    process = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env, stdout=log_file, stderr=subprocess.STDOUT)
    return RunningJob(region_id=region_id, process=process, log_file=log_file, log_path=log_path)


def wait_for_regions(args: argparse.Namespace) -> None:
    env = base_env(args)
    pending = list(args.regions)
    running: list[RunningJob] = []
    failures: list[tuple[int, int, Path]] = []
    start = time.time()
    while pending or running:
        while pending and len(running) < args.max_parallel and not failures:
            running.append(launch_region(args, pending.pop(0), env))
        time.sleep(20)
        still_running: list[RunningJob] = []
        for job in running:
            rc = job.process.poll()
            if rc is None:
                still_running.append(job)
                continue
            job.log_file.write(f"\n===== REGION {job.region_id} END {utc_now()} RC={rc} =====\n".encode("utf-8"))
            job.log_file.close()
            if rc == 0:
                print(f"[parallel] Finished R{job.region_id} successfully.", flush=True)
            else:
                failures.append((job.region_id, rc, job.log_path))
                print(f"[parallel] R{job.region_id} failed with rc={rc}; log={job.log_path}", flush=True)
        running = still_running
        if failures and pending:
            print("[parallel] Failure detected; not launching additional regions.", flush=True)
            pending.clear()
    if failures:
        raise RuntimeError(f"Region jobs failed: {failures}")
    print(f"[parallel] All region jobs completed in {(time.time() - start) / 60.0:.1f} minutes.", flush=True)


def assemble_combined(args: argparse.Namespace) -> None:
    combined_root = args.output_root / "combined_all_regions"
    logs_dir = args.output_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    combined_root.mkdir(parents=True, exist_ok=True)
    for rid in args.regions:
        src = model_checkpoint(region_root(args, rid), rid)
        if not src.exists():
            raise FileNotFoundError(f"Missing trained checkpoint for R{rid}: {src}")
        dst = model_checkpoint(combined_root, rid)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    cmd = region_command(args, 1, combined_root)
    idx = cmd.index("--regions")
    cmd = cmd[: idx + 1] + [str(r) for r in args.regions] + cmd[idx + 2 :]
    if "--resume-existing" not in cmd:
        cmd.append("--resume-existing")
    log_path = logs_dir / "combined_all_regions_merge.log"
    print(f"[parallel] Assembling combined output; log={log_path}", flush=True)
    with log_path.open("ab") as log_file:
        log_file.write(("\n\n===== COMBINED MERGE START " + utc_now() + " =====\n").encode("utf-8"))
        log_file.write((" ".join(cmd) + "\n").encode("utf-8"))
        log_file.flush()
        rc = subprocess.call(cmd, cwd=str(PROJECT_ROOT), env=base_env(args), stdout=log_file, stderr=subprocess.STDOUT)
        log_file.write((f"\n===== COMBINED MERGE END {utc_now()} RC={rc} =====\n").encode("utf-8"))
    if rc != 0:
        raise RuntimeError(f"Combined merge failed with rc={rc}; log={log_path}")
    print(f"[parallel] Combined output root: {combined_root}", flush=True)
    print(f"[parallel] Combined contact sheet: {combined_root / 'contact_sheets' / 'd1_dec_2019_2022_region_deep_specialist_review.png'}", flush=True)


def main() -> int:
    args = parse_args()
    validate_args(args)
    args.output_root.mkdir(parents=True, exist_ok=True)
    print(f"[parallel] Output root: {args.output_root}", flush=True)
    print(f"[parallel] Regions: {args.regions}", flush=True)
    print(f"[parallel] Max parallel: {args.max_parallel}", flush=True)
    print("[parallel] Heavy feature rebuild: not used; this only reads existing Stage5 compact arrays.", flush=True)
    wait_for_regions(args)
    if not args.no_merge_after:
        assemble_combined(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
