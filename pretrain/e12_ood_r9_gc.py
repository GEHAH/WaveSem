#!/usr/bin/env python
"""
E12: R9→R10 zero-shot reconstruction + GC-stratified OOD
========================================================
Frozen WaveSem (trained on HG002 R10.4.1-style 10240 segments) evaluated on
Bonito example chunks:

  A) Chemistry OOD: R10.4.1 vs R9.4.1 validation chunks (zero-shot, no fine-tune)
  B) GC OOD: same R10 (and optionally R9) chunks binned by reference GC content

Protocol matches E2 domain/length alignment (per-chunk median/MAD → train stats,
reflect-pad to 10240, reconstruct, crop, inverse transform). Metrics reported on
the original chunk length (MSE / SNR / Pearson).

Usage:
  python e12_ood_r9_gc.py --num_samples 2000 --out_dir outputs/e12_ood_r9_gc
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from e2_prepare_recon import (  # noqa: E402
    TRAIN_LEN,
    TRAIN_MAD,
    TRAIN_MEDIAN,
    wavesem_reconstruct,
)

# Bonito integer encoding: 1=A, 2=C, 3=G, 4=T
BASE_C, BASE_G = 2, 3


def load_bonito_dir(
    data_dir: str, num_samples: int, seed: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    chunks = np.load(os.path.join(data_dir, "chunks.npy"), mmap_mode="r")
    refs = np.load(os.path.join(data_dir, "references.npy"), mmap_mode="r")
    lens = np.load(os.path.join(data_dir, "reference_lengths.npy"), mmap_mode="r")
    n = int(chunks.shape[0])
    k = min(num_samples, n)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(n, size=k, replace=False)) if k < n else np.arange(n)
    return (
        np.asarray(chunks[idx], dtype=np.float32),
        np.asarray(refs[idx]),
        np.asarray(lens[idx]).astype(np.int64),
        idx,
    )


def gc_fraction(refs: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """Per-chunk GC content from Bonito integer references."""
    out = np.empty(refs.shape[0], dtype=np.float64)
    for i in range(refs.shape[0]):
        L = int(lens[i])
        seq = refs[i, :L]
        if L <= 0:
            out[i] = np.nan
            continue
        out[i] = float(np.count_nonzero((seq == BASE_C) | (seq == BASE_G))) / L
    return out


def per_sample_metrics(clean: np.ndarray, recon: np.ndarray) -> Dict[str, np.ndarray]:
    """clean/recon: [N, L] → per-sample mse / snr_db / pearson."""
    err = clean - recon
    mse = np.mean(err ** 2, axis=1)
    sig = np.mean(clean ** 2, axis=1)
    snr = 10.0 * np.log10(np.clip(sig, 1e-12, None) / np.clip(mse, 1e-12, None))
    c = clean - clean.mean(axis=1, keepdims=True)
    r = recon - recon.mean(axis=1, keepdims=True)
    num = np.sum(c * r, axis=1)
    den = np.sqrt(np.sum(c ** 2, axis=1) * np.sum(r ** 2, axis=1)) + 1e-12
    pearson = num / den
    return {"mse": mse, "snr_db": snr, "pearson": pearson}


def summarize(m: Dict[str, np.ndarray], mask: Optional[np.ndarray] = None) -> Dict:
    if mask is not None:
        m = {k: v[mask] for k, v in m.items()}
    n = int(len(next(iter(m.values()))))
    if n == 0:
        return {"n": 0}
    out = {"n": n}
    for k, v in m.items():
        out[f"{k}_mean"] = float(np.mean(v))
        out[f"{k}_std"] = float(np.std(v))
        out[f"{k}_median"] = float(np.median(v))
    return out


def assign_gc_bins(
    gc: np.ndarray,
    edges: Optional[List[float]] = None,
    n_bins: int = 3,
) -> Tuple[np.ndarray, List[Tuple[float, float]], List[str]]:
    """Return bin_id (-1 if nan), list of (lo,hi), labels.

    Default: tertiles on finite GC (data-driven). If edges given (len = n_bins+1),
    use fixed edges instead.
    """
    valid = np.isfinite(gc)
    if edges is None:
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = [float(np.quantile(gc[valid], q)) for q in qs]
        # ensure strictly increasing edges for unique labels
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1e-6
    edges = list(edges)
    labels = []
    bin_id = np.full(gc.shape[0], -1, dtype=np.int32)
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        if b < len(edges) - 2:
            m = valid & (gc >= lo) & (gc < hi)
        else:
            m = valid & (gc >= lo) & (gc <= hi)
        bin_id[m] = b
        labels.append(f"GC[{lo:.3f},{hi:.3f}]")
    return bin_id, [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)], labels


def eval_domain(
    name: str,
    data_dir: str,
    num_samples: int,
    checkpoint: str,
    batch_size: int,
    device: str,
    seed: int,
    gc_edges: Optional[List[float]],
    n_gc_bins: int,
) -> Dict:
    print(f"\n══════ {name}: {data_dir} ══════")
    chunks, refs, lens, idx = load_bonito_dir(data_dir, num_samples, seed=seed)
    print(f"[data] n={chunks.shape[0]} L={chunks.shape[1]} "
          f"median={np.median(chunks):.4f} mad≈{np.median(np.abs(chunks-np.median(chunks)))*1.4826:.4f}")

    recon = wavesem_reconstruct(
        chunks, checkpoint, batch_size, device,
        train_median=TRAIN_MEDIAN, train_mad=TRAIN_MAD, target_len=TRAIN_LEN,
    )
    metrics = per_sample_metrics(chunks, recon)
    overall = summarize(metrics)
    print(f"[overall] n={overall['n']}  MSE={overall['mse_mean']:.4f}  "
          f"SNR={overall['snr_db_mean']:.2f}dB  Pearson={overall['pearson_mean']:.4f}")

    gc = gc_fraction(refs, lens)
    bin_id, edges, labels = assign_gc_bins(gc, edges=gc_edges, n_bins=n_gc_bins)
    gc_bins = []
    for b, lab in enumerate(labels):
        s = summarize(metrics, mask=(bin_id == b))
        s["bin"] = b
        s["label"] = lab
        s["gc_lo"], s["gc_hi"] = edges[b]
        s["gc_mean"] = float(np.mean(gc[bin_id == b])) if s["n"] else None
        gc_bins.append(s)
        if s["n"]:
            print(f"  {lab:22s} n={s['n']:4d}  MSE={s['mse_mean']:.4f}  "
                  f"SNR={s['snr_db_mean']:.2f}  Pearson={s['pearson_mean']:.4f}  "
                  f"GC̄={s['gc_mean']:.3f}")

    return {
        "name": name,
        "data_dir": data_dir,
        "chunk_length": int(chunks.shape[1]),
        "num_requested": num_samples,
        "indices_seed": seed,
        "protocol": {
            "tokenizer": "WaveSem frozen (HG002 pretrain)",
            "domain_align": "per-chunk median/MAD → train stats (reversible)",
            "length_align": f"reflect-pad to {TRAIN_LEN}, crop back",
            "claim_scope": "zero-shot reconstruction OOD; not basecalling/5mC",
        },
        "overall": overall,
        "gc": {
            "mean": float(np.nanmean(gc)),
            "std": float(np.nanstd(gc)),
            "min": float(np.nanmin(gc)),
            "max": float(np.nanmax(gc)),
            "edges": [list(e) for e in edges],
            "bins": gc_bins,
        },
        "per_sample": {
            "mse": metrics["mse"].tolist(),
            "snr_db": metrics["snr_db"].tolist(),
            "pearson": metrics["pearson"].tolist(),
            "gc": gc.tolist(),
            "gc_bin": bin_id.tolist(),
        },
    }


def main():
    ap = argparse.ArgumentParser(description="E12 R9/R10 + GC-bin OOD reconstruction")
    ap.add_argument("--r10_dir", type=str,
                    default="./data/"
                            "example_data_dna_r10.4.1_v0/validation")
    ap.add_argument("--r9_dir", type=str,
                    default="./data/"
                            "example_data_dna_r9.4.1_v0/validation")
    ap.add_argument("--checkpoint", type=str,
                    default="outputs/wave_vqmodel/checkpoints/best_model.pth")
    ap.add_argument("--num_samples", type=int, default=2000,
                    help="Per domain (R9 capped by val size ~978)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_gc_bins", type=int, default=3,
                    help="Tertiles by default (data-driven on each domain)")
    ap.add_argument("--shared_gc_edges", action="store_true",
                    help="Fit GC edges on R10, reuse on R9 for matched bins")
    ap.add_argument("--out_dir", type=str, default="outputs/e12_ood_r9_gc")
    ap.add_argument("--skip_r9", action="store_true")
    ap.add_argument("--skip_r10", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt = args.checkpoint
    if not os.path.isabs(ckpt):
        ckpt = os.path.join(PROJECT_ROOT, ckpt)
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(ckpt)

    results = {
        "experiment": "E12 R9→R10 zero-shot recon + GC-stratified OOD",
        "checkpoint": ckpt,
        "train_domain_stats": {"median": TRAIN_MEDIAN, "mad": TRAIN_MAD, "len": TRAIN_LEN},
    }

    r10_edges = None
    if not args.skip_r10:
        # optionally precompute shared edges from R10 GC without full recon yet
        if args.shared_gc_edges:
            _, refs, lens, _ = load_bonito_dir(args.r10_dir, args.num_samples, seed=args.seed)
            gc = gc_fraction(refs, lens)
            _, edges, _ = assign_gc_bins(gc, n_bins=args.n_gc_bins)
            r10_edges = [edges[0][0]] + [e[1] for e in edges]
            print(f"[shared GC edges from R10] {r10_edges}")

        r10 = eval_domain(
            "r10_iid", args.r10_dir, args.num_samples, ckpt,
            args.batch_size, args.device, args.seed,
            gc_edges=r10_edges, n_gc_bins=args.n_gc_bins,
        )
        # drop heavy per_sample from nested copy for summary json? keep for analysis
        results["r10_iid"] = r10
        if args.shared_gc_edges and r10_edges is None:
            r10_edges = [r10["gc"]["edges"][0][0]] + [e[1] for e in r10["gc"]["edges"]]

    if not args.skip_r9:
        edges = r10_edges if args.shared_gc_edges else None
        r9 = eval_domain(
            "r9_ood", args.r9_dir, args.num_samples, ckpt,
            args.batch_size, args.device, args.seed,
            gc_edges=edges, n_gc_bins=args.n_gc_bins,
        )
        results["r9_ood"] = r9

    # compact summary (no per-sample lists)
    summary = {
        k: {kk: vv for kk, vv in v.items() if kk != "per_sample"}
        if isinstance(v, dict) and "overall" in v else v
        for k, v in results.items()
    }
    if "r10_iid" in results and "r9_ood" in results:
        a, b = results["r10_iid"]["overall"], results["r9_ood"]["overall"]
        summary["delta_r9_minus_r10"] = {
            "mse_mean": b["mse_mean"] - a["mse_mean"],
            "snr_db_mean": b["snr_db_mean"] - a["snr_db_mean"],
            "pearson_mean": b["pearson_mean"] - a["pearson_mean"],
            "mse_rel_pct": 100.0 * (b["mse_mean"] - a["mse_mean"]) / max(a["mse_mean"], 1e-12),
        }
        print("\n══════ R9 − R10 delta ══════")
        d = summary["delta_r9_minus_r10"]
        print(f"ΔMSE={d['mse_mean']:+.4f} ({d['mse_rel_pct']:+.1f}%)  "
              f"ΔSNR={d['snr_db_mean']:+.2f}dB  ΔPearson={d['pearson_mean']:+.4f}")

    out_full = os.path.join(args.out_dir, "e12_ood_r9_gc.json")
    out_sum = os.path.join(args.out_dir, "e12_ood_r9_gc_summary.json")
    with open(out_full, "w") as f:
        json.dump(results, f)
    with open(out_sum, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_sum}\nFull (w/ per-sample): {out_full}")


if __name__ == "__main__":
    main()
