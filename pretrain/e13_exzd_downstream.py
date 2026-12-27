#!/usr/bin/env python
"""
E13: ex-zd (LSB-elim) → basecall + 5mC probe
============================================
Closes R1.Q2 downstream axis using the **same lossy mechanism as slow5tools
`degrade -b N`** (eliminate N LSBs on ADC), not just generic bit-truncation.

A) Basecall fidelity (same Bonito-val chunks + independently trained CRF Bonito
   as E2): clean vs ex-zd −b1…4 vs (optional) WaveSem from existing E2 npz.
B) 5mC information retention: frozen WaveSem probe (paper Table-4 head) on
   clean vs LSB-degraded E. coli val segments (seed-matched split).

Usage:
  # basecall only (needs ont3.10 / GPU for Stage B)
  python e13_exzd_downstream.py --stages basecall --num_samples 2000

  # 5mC only
  python e13_exzd_downstream.py --stages 5mc

  # both
  python e13_exzd_downstream.py --stages both
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from e1_real_exzd import adc_to_float, eliminate_lsbs  # noqa: E402

ADC_BITS = 11


def float_to_adc(signals: np.ndarray, adc_bits: int = ADC_BITS):
    """Per-segment min-max → int16 ADC (same as E1 H5 path)."""
    lo = signals.min(axis=1, keepdims=True)
    hi = signals.max(axis=1, keepdims=True)
    rng = np.clip(hi - lo, 1e-12, None)
    levels = (1 << adc_bits) - 1
    q = np.round((signals - lo) / rng * levels).astype(np.int32)
    q = np.clip(q, 0, levels).astype(np.int16)
    return q, lo.astype(np.float32), hi.astype(np.float32)


def exzd_degrade_float(signals: np.ndarray, bits_elim: int, adc_bits: int = ADC_BITS) -> np.ndarray:
    """Float → synthetic ADC → eliminate LSBs → float (matches slow5tools degrade)."""
    if bits_elim <= 0:
        return signals.astype(np.float32)
    adc, lo, hi = float_to_adc(signals, adc_bits=adc_bits)
    deg = eliminate_lsbs(adc, bits_elim)
    return adc_to_float(deg, lo, hi, adc_bits).astype(np.float32)


# ─── A) Basecall ─────────────────────────────────────────────────────────────

def stage_basecall(args) -> Dict:
    import subprocess

    data_dir = args.data_dir
    chunks = np.load(os.path.join(data_dir, "chunks.npy"), mmap_mode="r")
    n = min(args.num_samples, chunks.shape[0])
    x_clean = np.asarray(chunks[:n], dtype=np.float32)

    conditions: Dict[str, np.ndarray] = {"x_clean": x_clean}
    bits_list = [int(b) for b in args.exzd_bits.split(",") if b.strip()]
    for b in bits_list:
        t0 = time.time()
        xd = exzd_degrade_float(x_clean, b)
        conditions[f"x_exzd_b{b}"] = xd
        print(f"[ex-zd -b{b}] MSE={np.mean((x_clean - xd) ** 2):.6e}  ({time.time() - t0:.1f}s)")

    if args.wavesem_npz and os.path.isfile(args.wavesem_npz):
        prev = np.load(args.wavesem_npz)
        if "x_wavesem" in prev and prev["x_wavesem"].shape[0] >= n and prev["x_wavesem"].shape[1] == x_clean.shape[1]:
            conditions["x_wavesem"] = np.asarray(prev["x_wavesem"][:n], dtype=np.float32)
            print(f"[WaveSem] reused from {args.wavesem_npz}")
        else:
            print(f"[warn] cannot reuse WaveSem from {args.wavesem_npz}")

    cond_path = os.path.join(args.out_dir, "e13_exzd_conditions.npz")
    np.savez_compressed(cond_path, **conditions, index=np.arange(n))
    print(f"[Saved] {cond_path}")

    out_json = os.path.join(args.out_dir, "e13_exzd_basecall.json")
    # Delegate Stage B to e2_basecall_eval with a koi-capable interpreter (ont3.10).
    # Default `python` / llm3.10 lack koi → CTC_CRF is never defined → ImportError.
    bc_python = args.basecall_python or sys.executable
    cmd = [
        bc_python, os.path.join(PROJECT_ROOT, "e2_basecall_eval.py"),
        "--data_dir", data_dir,
        "--conditions_npz", cond_path,
        "--basecalling_checkpoint", args.basecalling_checkpoint,
        "--num_samples", str(n),
        "--batch_size", str(args.batch_size),
        "--output_json", out_json,
    ]
    print("[basecall] running:", " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"[warn] e2_basecall_eval exited {rc}")
        return {"conditions_npz": cond_path, "basecall_json": out_json, "exit_code": rc}

    # Annotate with MSE / claim note
    if os.path.isfile(out_json):
        with open(out_json) as f:
            bc = json.load(f)
        for r in bc.get("results", []):
            key = f"x_{r['condition']}"
            if key in conditions:
                r["mse_vs_clean"] = float(np.mean((x_clean - conditions[key]) ** 2))
        bc["experiment"] = "E13 ex-zd LSB-elim → independently trained CRF Bonito"
        bc["protocol"] = (
            "float→11-bit ADC→eliminate_lsbs(b)→float; same Bonito-val + BasecallingModel as E2; "
            "mechanism matches slow5tools degrade -b"
        )
        bc["exzd_bits"] = bits_list
        with open(out_json, "w") as f:
            json.dump(bc, f, indent=2)
        print(f"[Saved] {out_json}")
        return bc
    return {"conditions_npz": cond_path, "basecall_json": out_json}

# ─── B) 5mC ──────────────────────────────────────────────────────────────────

def stage_5mc(args) -> Dict:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, random_split

    # Import detector builders from the 5mC comparison script
    import run_5mC_baseline_comparison as m5

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    head_ckpt = args.m5c_head_ckpt
    enc_ckpt = args.wavesem_encoder_ckpt

    print(f"[5mC] building WaveSem detector  head={head_ckpt}")
    detector = m5.build_wavesem_detector(enc_ckpt, str(device))
    state = torch.load(head_ckpt, map_location=device, weights_only=False)
    # best_model.pth stores full detector; use shape-robust loader (handles
    # _codebook.initted [] vs [1] across vector_quantize_pytorch versions)
    if isinstance(state, dict) and "model_state_dict" in state:
        sd = state["model_state_dict"]
    elif isinstance(state, dict) and "state_dict" in state:
        sd = state["state_dict"]
    else:
        sd = state
    cur = detector.state_dict()
    filtered = {}
    skipped = []
    for k, v in sd.items():
        if k not in cur:
            skipped.append(k)
            continue
        if cur[k].shape != v.shape:
            if cur[k].numel() == v.numel():
                filtered[k] = v.reshape(cur[k].shape)
            else:
                skipped.append(k)
            continue
        filtered[k] = v
    missing, unexpected = detector.load_state_dict(filtered, strict=False)
    print(f"[5mC] loaded {len(filtered)}/{len(sd)} keys "
          f"(skipped_shape={len(skipped)}, missing={len(missing)})")
    detector.eval().to(device)

    dataset = m5.MethylationDataset(args.m5c_train_h5)
    n_total = len(dataset)
    n_val = int(n_total * args.val_ratio)
    n_train = n_total - n_val
    _, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )
    # Optionally subsample val for speed
    if args.m5c_max_val > 0 and len(val_ds) > args.m5c_max_val:
        idx = list(range(args.m5c_max_val))
        val_ds = torch.utils.data.Subset(val_ds, idx)

    bits_list = [0] + [int(b) for b in args.exzd_bits.split(",") if b.strip()]
    rows = []

    for b in bits_list:
        all_probs, all_labels = [], []
        loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        with torch.no_grad():
            for signals, labels in loader:
                # MethylationDataset → [B,1,10240]
                if signals.dim() == 3:
                    x2 = signals[:, 0, :].cpu().numpy()
                else:
                    x2 = signals.cpu().numpy()
                if b > 0:
                    x2 = exzd_degrade_float(x2, b)
                t = torch.from_numpy(x2).float().unsqueeze(1).to(device)
                logits = detector(t)
                probs = F.softmax(logits, dim=-1)[:, 1]
                all_probs.append(probs.cpu().numpy())
                all_labels.append(labels.numpy() if hasattr(labels, "numpy") else np.asarray(labels))
        probs = np.concatenate(all_probs)
        labels = np.concatenate(all_labels).astype(np.int64)
        # AUROC
        pos, neg = probs[labels == 1], probs[labels == 0]
        order = np.argsort(probs)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(probs) + 1, dtype=np.float64)
        u = ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
        auroc = float(u / (len(pos) * len(neg))) if len(pos) and len(neg) else float("nan")
        acc = float(((probs >= 0.5).astype(int) == labels).mean())
        name = "clean" if b == 0 else f"exzd_b{b}"
        row = {
            "condition": name,
            "bits_eliminate": b,
            "n": int(len(labels)),
            "auroc": auroc,
            "accuracy": acc,
            "pos_mean": float(pos.mean()) if len(pos) else None,
            "neg_mean": float(neg.mean()) if len(neg) else None,
        }
        rows.append(row)
        print(f"[5mC] {name:10s}  AUROC={auroc:.4f}  Acc={acc:.4f}  n={len(labels)}")

    out = {
        "experiment": "E13 ex-zd LSB-elim → frozen WaveSem 5mC probe",
        "protocol": (
            "Same val split (seed=42, 15%) as Table-4; apply eliminate_lsbs on "
            "input windows; encoder+head frozen — information retention under ex-zd loss"
        ),
        "head_ckpt": head_ckpt,
        "encoder_ckpt": enc_ckpt,
        "results": rows,
    }
    out_json = os.path.join(args.out_dir, "e13_exzd_5mc.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {out_json}")
    return out


def main():
    ap = argparse.ArgumentParser(description="E13 ex-zd → basecall / 5mC")
    ap.add_argument("--stages", default="both", choices=["basecall", "5mc", "both"])
    ap.add_argument("--out_dir", default="outputs/e13_exzd_downstream")
    ap.add_argument("--exzd_bits", default="1,2,3,4")
    ap.add_argument("--num_samples", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--data_dir",
        default="./data/"
                "example_data_dna_r10.4.1_v0/validation",
    )
    ap.add_argument(
        "--basecalling_checkpoint",
        default="../basecalling/"
                "results/basecalling/checkpoints/checkpoint_234421.pt",
    )
    ap.add_argument(
        "--wavesem_npz",
        default="outputs/e2_recon_basecall_aligned/e2_conditions.npz",
        help="Optional prior E2 npz to include WaveSem condition side-by-side",
    )
    ap.add_argument(
        "--m5c_head_ckpt",
        default="outputs/methylation_5mC_comparison/wavesem/best_model.pth",
    )
    ap.add_argument(
        "--wavesem_encoder_ckpt",
        default="outputs/wave_vqmodel/checkpoints/best_model.pth",
    )
    ap.add_argument(
        "--m5c_train_h5",
        default="methylation_data/ecoli_5mC_train.h5",
    )
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--m5c_max_val", type=int, default=0, help="0=full val (~15k)")
    ap.add_argument(
        "--basecall_python",
        default="",
        help="Interpreter for e2_basecall_eval.py (needs koi+parasail+CUDA). "
             "Empty → use this process's sys.executable (current conda env).",
    )
    args = ap.parse_args()
    if not args.basecall_python:
        args.basecall_python = sys.executable

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"experiment": "E13", "stages": args.stages}
    if args.stages in ("basecall", "both"):
        summary["basecall"] = stage_basecall(args)
    if args.stages in ("5mc", "both"):
        summary["m5c"] = stage_5mc(args)
    with open(os.path.join(args.out_dir, "e13_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nDone → {args.out_dir}")


if __name__ == "__main__":
    main()
