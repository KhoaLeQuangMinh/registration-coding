"""Stage 2 deformation decoder trainer (MODEL_PLAN.md §6, §8, §9).

Supports:
  1. Overfit sanity check (§8 #5):
       python -m model.train_stage2 --data <compact_dir> --out <run_dir> --mode overfit --overfit-n 16 --epochs 150
  2. Patient-split pilot training (§9 #3) with noisy true poses (5 deg, 5 mm, 5% sigma):
       python -m model.train_stage2 --data <compact_dir> --out <run_dir> --mode train --val-cases 2 --epochs 80
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from model.data.compact_dataset import CompactDeformDataset, PoseScaleNoise, split_cases
from model.losses.deform_losses import Stage2DeformLoss, Stage2LossWeights
from model.nets.pivots_decoder import PivotsSurfaceDecoder


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


def run_epoch(
    model: PivotsSurfaceDecoder,
    criterion: Stage2DeformLoss,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
    grad_clip: float = 5.0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    sums: dict[str, float] = {}
    count = 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for batch in loader:
            preop_xyz = batch["preop_xyz"].to(device, non_blocking=True)
            preop_xyz_clean = batch["preop_xyz_clean"].to(device, non_blocking=True)
            preop_normals = batch["preop_normals"].to(device, non_blocking=True)
            cloud_ct = batch["cloud_ct"].to(device, non_blocking=True)
            d_target = batch["d_target"].to(device, non_blocking=True)
            visible = batch["visible"].to(device, non_blocking=True)

            out = model(preop_xyz, preop_normals, cloud_ct)
            losses = criterion(out, preop_xyz_clean, cloud_ct, d_target, visible)

            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            bs = int(preop_xyz.shape[0])
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach().item()) * bs
            count += bs
    return {k: v / max(count, 1) for k, v in sums.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=("overfit", "train"), default="train")
    ap.add_argument("--overfit-n", type=int, default=16)
    ap.add_argument("--val-cases", type=int, default=2)
    ap.add_argument("--n-preop", type=int, default=2500)
    ap.add_argument("--n-cloud", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--rot-deg", type=float, default=5.0)
    ap.add_argument("--trans-mm", type=float, default=5.0)
    ap.add_argument("--sigma-frac", type=float, default=0.05)
    ap.add_argument("--cached-stage1", type=Path, default=None, help="Path to stage1_synth_preds.npz")
    ap.add_argument("--no-reg", action="store_true", help="Disable Chamfer + regularisers (supervised only)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.mode == "overfit":
        train_cases, val_cases = ["overfit"], []
        # Deterministic subset of first `overfit_n` samples spread across cases
        all_ds = CompactDeformDataset(args.data, n_preop=args.n_preop, n_cloud=args.n_cloud, seed=args.seed)
        step = max(1, len(all_ds) // args.overfit_n)
        chosen = [int(all_ds.samples[i].stem) for i in range(0, len(all_ds), step)][:args.overfit_n]
        train_ds = CompactDeformDataset(
            args.data, sample_indices=chosen, n_preop=args.n_preop, n_cloud=args.n_cloud,
            augment=False, pose_noise=None, seed=args.seed,
        )
        val_ds = train_ds
        # For pure overfitting sanity check, use supervised deformation loss so target = 0 is reachable
        weights = Stage2LossWeights(
            deform_finest=5.0, deform_coarse=1.0,
            chamfer_oneway=0.0, chamfer_visible=0.0,
            reg_disp_mag=0.0, reg_smooth=0.0, reg_edge=0.0,
        )
    else:
        train_cases, val_cases = split_cases(args.data, val_count=args.val_cases, seed=args.seed)
        cached_map = None
        if args.cached_stage1 is not None:
            s1 = np.load(args.cached_stage1, allow_pickle=False)
            cached_map = {
                int(i): {"sigma_hat": float(sig), "R_hat": R, "t_hat": t}
                for i, sig, R, t in zip(s1["indices"], s1["sigma_hat"], s1["R_hat"], s1["t_hat"])
            }
        noise = None if cached_map is not None else PoseScaleNoise(
            rot_deg=args.rot_deg, trans_mm=args.trans_mm, sigma_frac=args.sigma_frac
        )
        train_ds = CompactDeformDataset(
            args.data, cases=train_cases, n_preop=args.n_preop, n_cloud=args.n_cloud,
            augment=True, pose_noise=noise, cached_stage1=cached_map, seed=args.seed,
        )
        val_ds = CompactDeformDataset(
            args.data, cases=val_cases, n_preop=args.n_preop, n_cloud=args.n_cloud,
            augment=False, pose_noise=noise, cached_stage1=cached_map, seed=args.seed + 1,
        )
        if args.no_reg:
            weights = Stage2LossWeights(
                deform_finest=5.0, deform_coarse=1.0,
                chamfer_oneway=0.0, chamfer_visible=0.0,
                reg_disp_mag=0.0, reg_smooth=0.0, reg_edge=0.0,
            )
        else:
            weights = Stage2LossWeights()

    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)),
                              shuffle=True, num_workers=args.workers, persistent_workers=(args.workers > 0),
                              pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=min(args.batch_size, len(val_ds)),
                            shuffle=False, num_workers=args.workers, persistent_workers=(args.workers > 0),
                            pin_memory=(device.type == "cuda"))

    model = PivotsSurfaceDecoder().to(device)
    criterion = Stage2DeformLoss(weights).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.1,
    )

    config_record = {
        "mode": args.mode,
        "commit": git_commit(Path(__file__).resolve().parents[1]),
        "data": str(args.data),
        "train_cases": train_cases,
        "val_cases": val_cases,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_params_m": round(n_params, 3),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "weights": weights.__dict__,
    }
    (args.out / "config.json").write_text(json.dumps(config_record, indent=2))
    print(f"Stage 2 [{args.mode}] | params={n_params:.2f}M | train={len(train_ds)} ({train_cases}) | "
          f"val={len(val_ds)} ({val_cases}) | device={device}", flush=True)

    best_val = float("inf")
    best_metrics: dict[str, float] = {}
    history_path = args.out / "history.jsonl"
    history_path.write_text("")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, criterion, train_loader, device, optimizer=optimizer, scheduler=scheduler)
        va = run_epoch(model, criterion, val_loader, device, optimizer=None)
        rec = {"epoch": epoch, "elapsed_s": round(time.time() - t0, 1), "train": tr, "val": va}
        with history_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

        if va["err_all_mm"] < best_val:
            best_val = va["err_all_mm"]
            best_metrics = {"epoch": epoch, **va}
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "val": va, "config": config_record},
                       args.out / "best.pt")

        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(
                f"ep {epoch:3d}/{args.epochs} ({time.time() - t0:5.1f}s) | "
                f"tr_loss={tr['total']:6.2f} tr_all={tr['err_all_mm']:5.2f}mm | "
                f"val_all={va['err_all_mm']:5.2f}mm (vis={va['err_vis_mm']:5.2f}, hid={va['err_hid_mm']:5.2f}, "
                f"p95={va['err_p95_mm']:5.2f}) vs rigid={va['rigid_all_mm']:5.2f}mm "
                f"(vis={va['rigid_vis_mm']:5.2f}, hid={va['rigid_hid_mm']:5.2f})",
                flush=True,
            )

    summary = {"config": config_record, "best_val": best_metrics, "elapsed_s": round(time.time() - t0, 1)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nBEST VAL SUMMARY:", json.dumps(best_metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
