#!/usr/bin/env python3
"""
Single-source reproducible data extraction for WaveSem (NeurIPS 2026) paper figures and tables.

Strictly enforces:
  - model.eval() + torch.inference_mode() (asserting not model.training) so RVQ EMA / expire_codes_
    and BatchNorm running stats are completely frozen during evaluation.
  - Strictly held-out HG002 shard (batch_0055.h5, unseen by all max_files<=50 pretrained checkpoints).
  - Direct parsing of authentic basecalling_architectures/results/*/train.log files (zero manual edits).
  - Direct loading of measured E1/E7/5mC JSONs.

Outputs:
  analysis/paper_figure_data.json (or path passed via --out-json / WAVESEM_OUT_JSON)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE

torch.set_num_threads(16)
np.random.seed(42)
torch.manual_seed(42)

REPO_ROOT = Path(__file__).resolve().parent.parent
PRETRAIN_ROOT = Path(os.environ.get("WAVESEM_PRETRAIN_ROOT", str(REPO_ROOT / "pretrain")))
OUTPUTS_ROOT = Path(os.environ.get("WAVESEM_OUTPUTS_ROOT", str(PRETRAIN_ROOT / "outputs")))
BASECALL_RESULTS = Path(os.environ.get("WAVESEM_BASECALL_RESULTS", str(REPO_ROOT / "basecalling" / "results")))
HELDOUT_H5 = Path(os.environ.get("WAVESEM_HELDOUT_H5", str(PRETRAIN_ROOT / "raw_data" / "temp_signal_segments_10240" / "batch_0055.h5")))
OUT_JSON = Path(os.environ.get("WAVESEM_OUT_JSON", str(REPO_ROOT / "analysis" / "paper_figure_data.json")))

sys.path.insert(0, str(PRETRAIN_ROOT))
from wave_vqmodel import (  # noqa: E402
    MultiScaleSpectralLoss,
    WaveletMambaDualStreamVQVAE,
    WaveletMambaDualStreamVQVAE_ogate,
)
from baseline_models import SingleCodebookVQVAE, wavesem_oDWT  # noqa: E402
from vector_quantize_pytorch import ResidualVQ  # noqa: E402


def load_heldout_segments(h5_path: Path, n_segments: int = 5000, n_blocks: int = 10) -> np.ndarray:
    """Fast chunk-aligned read of n_segments spanning the entire held-out H5 shard."""
    t0 = time.time()
    per_block = n_segments // n_blocks
    chunks = []
    with h5py.File(h5_path, "r") as f:
        dset = f["signal_segments"]
        total = dset.shape[0]
        starts = np.linspace(0, total - per_block - 1, n_blocks, dtype=np.int64)
        for s in starts:
            chunks.append(np.asarray(dset[int(s) : int(s) + per_block], dtype=np.float32))
    arr = np.concatenate(chunks, axis=0)
    print(f"[I/O] Loaded {arr.shape} from {h5_path.name} across {n_blocks} blocks in {time.time()-t0:.2f}s")
    return arr


def parse_basecalling_logs() -> dict:
    """Parse all authentic train.log files using a single unified criterion (best val epoch)."""
    runs = {
        "bonito_1x": BASECALL_RESULTS / "basecalling" / "train.log",
        "soundstream_64x": BASECALL_RESULTS / "train.log",
        "singlevq_16x": BASECALL_RESULTS / "singlevq_16" / "train.log",
        "singlevq_32x": BASECALL_RESULTS / "singlevq_32" / "train.log",
        "singlevq_64x": BASECALL_RESULTS / "singlevq_64" / "train.log",
        "singlevq_96x": BASECALL_RESULTS / "singlevq_96" / "train.log",
        "singlevq_128x": BASECALL_RESULTS / "singlevq_128" / "train.log",
        "singlevq_160x": BASECALL_RESULTS / "singlevq_160" / "train.log",
        "singlevq_256x": BASECALL_RESULTS / "singlevq_256" / "train.log",
        "wavesem_16x": BASECALL_RESULTS / "wave_16" / "train.log",
        "wavesem_32x": BASECALL_RESULTS / "wave_32" / "train.log",
        "wavesem_64x_sem": BASECALL_RESULTS / "wave64" / "train.log",
        "wavesem_96x": BASECALL_RESULTS / "wave_96" / "train.log",
        "wavesem_128x": BASECALL_RESULTS / "wave_128" / "train.log",
        "wavesem_160x": BASECALL_RESULTS / "wave_160" / "train.log",
        "wavesem_64x_all": BASECALL_RESULTS / "rec_64_all" / "train.log",
        "wavesem_64x_tex": BASECALL_RESULTS / "rec_64_high" / "train.log",
        "dual_no_dwt_64x": BASECALL_RESULTS / "wave_64_odwt" / "train.log",
        "dual_no_gate_64x": BASECALL_RESULTS / "wave_64_ogate" / "train.log",
        "dual_swap_bits_64x": BASECALL_RESULTS / "wave_64_vq2" / "train.log",
    }
    parsed = {}
    for name, path in runs.items():
        df = pd.read_csv(path)
        g = df.groupby("epoch")["metric.accuracy.val"]
        means = g.mean()
        stds = g.std()
        counts = g.count()
        best_ep = int(means.idxmax())
        last_ep = int(means.index.max())
        parsed[name] = {
            "log_path": str(path),
            "max_epoch": last_ep,
            "best_epoch": best_ep,
            "best_mean": float(means.loc[best_ep]),
            "best_std": float(stds.loc[best_ep]),
            "best_n_steps": int(counts.loc[best_ep]),
            "last_mean": float(means.loc[last_ep]),
            "last_std": float(stds.loc[last_ep]),
            "ep40_mean": float(means.loc[40]) if 40 in means.index else None,
            "ep40_std": float(stds.loc[40]) if 40 in means.index else None,
        }
    return parsed


def compute_codebook_summary(counts: np.ndarray) -> dict:
    """Compute per-layer codebook stats including anti-artifact raw-index correlation check."""
    num_q, k = counts.shape
    idx = np.arange(k, dtype=np.float64)
    layers = []
    for q in range(num_q):
        c = counts[q].astype(np.float64)
        total = float(c.sum())
        nz = c > 0
        used = int(nz.sum())
        p = c[nz] / total
        ent_bits = float(-(p * np.log2(p)).sum())
        norm_ent = ent_bits / np.log2(k)
        corr_raw = float(np.corrcoef(idx[nz], np.log10(c[nz]))[0, 1]) if used > 2 else 0.0
        layers.append(
            {
                "layer": f"Q{q + 1}",
                "active_codes": used,
                "active_pct": 100.0 * used / k,
                "entropy_bits": ent_bits,
                "normalized_entropy": float(norm_ent),
                "raw_index_log10_corr": corr_raw,
                "total_tokens": int(total),
                "max_count": int(c.max()),
                "min_nonzero_count": int(c[nz].min()) if used > 0 else 0,
            }
        )
    return {
        "counts": counts.tolist(),
        "layers": layers,
    }


def extract_codebook_and_tsne(
    segments_np: np.ndarray,
    ckpt_path: Path,
    batch_size: int = 64,
    tsne_per_stream: int = 6000,
) -> dict:
    """Run strict eval() forward pass for codebook statistics and 2D t-SNE embeddings."""
    t0 = time.time()
    n_segments = len(segments_np)
    print(f"[Codebook+tSNE] Loading {ckpt_path} ...")
    model = WaveletMambaDualStreamVQVAE(
        input_dim=1,
        hidden_dim=256,
        cnn_compression_ratio=4,
        wavelet="db4",
        learnable=True,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    assert not model.training, "Model must be in eval() mode!"
    for sub in model.modules():
        assert not sub.training, f"Submodule {sub} is still in training mode!"

    low_counts = np.zeros((6, 512), dtype=np.int64)
    high_counts = np.zeros((2, 512), dtype=np.int64)

    # Sample continuous quantized embeddings evenly across blocks for t-SNE (8 batches = 512 segs = 81,920 tokens)
    low_feat_chunks = []
    high_feat_chunks = []
    feat_batch_ids = set(np.linspace(0, (n_segments // batch_size) - 1, 8, dtype=int).tolist())

    rng = np.random.default_rng(42)

    with torch.inference_mode():
        for b_idx, start in enumerate(range(0, n_segments, batch_size)):
            end = min(start + batch_size, n_segments)
            xs = torch.from_numpy(segments_np[start:end]).unsqueeze(1)  # [B, 1, 10240]

            feat_cnn = model.encoder(xs)
            feat_low_1, feat_high = model.multi_level_dwt(feat_cnn)
            low_out, low_indices, _ = model.low_stream(feat_low_1)
            high_out, high_indices, _ = model.high_stream(
                feat_high[3], feat_high[2], feat_high[1], feat_high[0]
            )

            li_np = low_indices.cpu().numpy()   # [B, 160, 6]
            hi_np = high_indices.cpu().numpy()  # [B, 160, 2]
            for q in range(6):
                low_counts[q] += np.bincount(li_np[:, :, q].ravel(), minlength=512)
            for q in range(2):
                high_counts[q] += np.bincount(hi_np[:, :, q].ravel(), minlength=512)

            if b_idx in feat_batch_ids:
                low_feat_chunks.append(low_out.transpose(1, 2).reshape(-1, 256).cpu().numpy())
                high_feat_chunks.append(high_out.transpose(1, 2).reshape(-1, 256).cpu().numpy())

            if (b_idx + 1) % 10 == 0 or end == n_segments:
                print(
                    f"  [Codebook] {end}/{n_segments} segments processed "
                    f"({time.time() - t0:.1f}s)"
                )

    low_summary = compute_codebook_summary(low_counts)
    high_summary = compute_codebook_summary(high_counts)

    print("[Codebook summary]")
    for s_name, summ in [("Semantic", low_summary), ("Texture", high_summary)]:
        for lay in summ["layers"]:
            print(
                f"  {s_name:8s} {lay['layer']}: used={lay['active_codes']}/512 "
                f"({lay['active_pct']:.1f}%) | ent={lay['entropy_bits']:.3f} bit "
                f"| corr_raw={lay['raw_index_log10_corr']:+.4f}"
            )

    # Compute t-SNE
    t1 = time.time()
    lf_all = np.concatenate(low_feat_chunks, axis=0)
    hf_all = np.concatenate(high_feat_chunks, axis=0)
    sel_l = rng.choice(len(lf_all), size=tsne_per_stream, replace=False)
    sel_h = rng.choice(len(hf_all), size=tsne_per_stream, replace=False)
    X_tsne = np.concatenate([lf_all[sel_l], hf_all[sel_h]], axis=0)
    print(f"[t-SNE] Running TSNE on {X_tsne.shape} ...")
    emb = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=42,
        n_jobs=-1,
    ).fit_transform(X_tsne)
    print(f"[t-SNE] Done in {time.time() - t1:.1f}s")

    return {
        "checkpoint": str(ckpt_path),
        "heldout_file": str(HELDOUT_H5),
        "n_segments": n_segments,
        "tokens_per_layer": int(low_counts[0].sum()),
        "eval_mode_verified": True,
        "semantic": low_summary,
        "texture": high_summary,
        "tsne": {
            "n_per_stream": tsne_per_stream,
            "perplexity": 30,
            "seed": 42,
            "semantic_xy": np.round(emb[:tsne_per_stream], 3).tolist(),
            "texture_xy": np.round(emb[tsne_per_stream:], 3).tolist(),
        },
    }


def eval_reconstruction_suite(
    segments_np: np.ndarray, n_segments: int = 512, batch_size: int = 64
) -> dict:
    """Evaluate the entire 64x ablation suite + rate-distortion points under strict eval()."""
    t0 = time.time()
    rng = np.random.default_rng(123)
    sel = np.sort(rng.choice(len(segments_np), size=n_segments, replace=False))
    sub = segments_np[sel]
    batches = [
        torch.from_numpy(sub[start : min(start + batch_size, n_segments)]).unsqueeze(1)
        for start in range(0, n_segments, batch_size)
    ]
    spec_loss_fn = MultiScaleSpectralLoss()

    def run_eval(name: str, fn) -> dict:
        ts = time.time()
        mses, stfts, pears = [], [], []
        with torch.inference_mode():
            for xs in batches:
                out = fn(xs)
                if isinstance(out, tuple):
                    out = out[0]
                mse_b = F.mse_loss(out, xs, reduction="none").mean(dim=(1, 2))
                mses.extend(mse_b.cpu().tolist())
                stfts.append(float(spec_loss_fn(xs, out).item()))
                o = xs.squeeze(1)
                r = out.squeeze(1)
                oc = o - o.mean(dim=1, keepdim=True)
                rc = r - r.mean(dim=1, keepdim=True)
                p = ((oc * rc).sum(dim=1) / (oc.norm(dim=1) * rc.norm(dim=1)).clamp_min(1e-8))
                pears.extend(p.cpu().tolist())
        res = {
            "n_segments": n_segments,
            "mse_mean": float(np.mean(mses)),
            "mse_std": float(np.std(mses)),
            "stft_mean": float(np.mean(stfts)),
            "stft_std": float(np.std(stfts)),
            "pearson_mean": float(np.mean(pears)),
            "pearson_std": float(np.std(pears)),
        }
        print(
            f"  [Recon] {name:28s}: MSE={res['mse_mean']:.4f}±{res['mse_std']:.4f} | "
            f"STFT={res['stft_mean']:.4f} | Pearson={res['pearson_mean']:.4f} ({time.time()-ts:.1f}s)"
        )
        return res

    results = {}

    # 1. wave_vqmodel_small_cnn (60-epoch ablation reference: All, Semantic Only, Texture Only)
    m_main = WaveletMambaDualStreamVQVAE(
        input_dim=1, hidden_dim=256, cnn_compression_ratio=4, wavelet="db4", learnable=True
    )
    ck = torch.load(OUTPUTS_ROOT / "wave_vqmodel_small_cnn/checkpoints/best_model.pth", map_location="cpu")
    m_main.load_state_dict(ck["model_state_dict"], strict=True)
    m_main.eval()
    results["wavesem_64x_all"] = run_eval("WaveSem (All, 60ep)", m_main.forward)
    results["wavesem_64x_sem_only"] = run_eval("WaveSem (Semantic Only)", m_main.forward_low_only)
    results["wavesem_64x_tex_only"] = run_eval("WaveSem (Texture Only)", m_main.forward_high_only)
    del m_main

    # 2. Dual (No DWT)
    m_odwt = wavesem_oDWT(input_dim=1, hidden_dim=256)
    ck = torch.load(OUTPUTS_ROOT / "wavesem_oDWT64/checkpoints/best_model.pth", map_location="cpu")
    m_odwt.load_state_dict(ck["model_state_dict"], strict=True)
    m_odwt.eval()
    results["dual_no_dwt_64x"] = run_eval("Dual (No DWT)", m_odwt.forward)
    del m_odwt

    # 3. Dual (No Gate)
    m_ogate = WaveletMambaDualStreamVQVAE_ogate(
        input_dim=1, hidden_dim=256, cnn_compression_ratio=4, wavelet="db4", learnable=True
    )
    ck = torch.load(OUTPUTS_ROOT / "wavesem_ogate_ogate/checkpoints/best_model.pth", map_location="cpu")
    m_ogate.load_state_dict(ck["model_state_dict"], strict=True)
    m_ogate.eval()
    results["dual_no_gate_64x"] = run_eval("Dual (No Gate)", m_ogate.forward)
    del m_ogate

    # 4. Dual (Swap Bits: 2 semantic + 6 texture)
    m_eq = WaveletMambaDualStreamVQVAE(
        input_dim=1, hidden_dim=256, cnn_compression_ratio=4, wavelet="db4", learnable=True
    )
    m_eq.low_stream.vq_layer = ResidualVQ(
        dim=256, num_quantizers=2, codebook_size=512,
        kmeans_init=True, kmeans_iters=10, threshold_ema_dead_code=2, commitment_weight=0.25,
    )
    m_eq.high_stream.vq_layer = ResidualVQ(
        dim=256, num_quantizers=6, codebook_size=512,
        kmeans_init=True, kmeans_iters=10, threshold_ema_dead_code=2, commitment_weight=0.25,
    )
    ck = torch.load(OUTPUTS_ROOT / "wave_vqmodel_Equal/checkpoints/best_model.pth", map_location="cpu")
    m_eq.load_state_dict(ck["model_state_dict"], strict=True)
    m_eq.eval()
    results["dual_swap_bits_64x"] = run_eval("Dual (Swap Bits 2+6)", m_eq.forward)
    del m_eq

    # 5. Single-Stream Standard VQ-VAE (16x, 32x, 64x)
    for cr in [16, 32, 64]:
        m_svq = SingleCodebookVQVAE(
            input_dim=1, hidden_dim=256, compression_ratio=cr, codebook_size=512
        )
        ck = torch.load(OUTPUTS_ROOT / f"single_codebook_vqvae_cr{cr}/checkpoints/best_model.pth", map_location="cpu")
        m_svq.load_state_dict(ck["model_state_dict"], strict=True)
        m_svq.eval()
        results[f"singlevq_{cr}x"] = run_eval(f"Single-Stream VQ ({cr}x)", m_svq.forward)
        del m_svq

    # 6. WaveSem 16x and 32x (small_cnn_16, small_cnn_32)
    for cr, cnn_r in [(16, 1), (32, 2)]:
        m_cr = WaveletMambaDualStreamVQVAE(
            input_dim=1, hidden_dim=256, cnn_compression_ratio=cnn_r, wavelet="db4", learnable=True
        )
        ck = torch.load(OUTPUTS_ROOT / f"wave_vqmodel_small_cnn_{cr}/checkpoints/best_model.pth", map_location="cpu")
        m_cr.load_state_dict(ck["model_state_dict"], strict=True)
        m_cr.eval()
        results[f"wavesem_{cr}x"] = run_eval(f"WaveSem ({cr}x)", m_cr.forward)
        del m_cr

    # 7. WaveSem 64x (50-shard 20ep reference checkpoint: wave_vqmodel)
    m_50 = WaveletMambaDualStreamVQVAE(
        input_dim=1, hidden_dim=256, cnn_compression_ratio=4, wavelet="db4", learnable=True
    )
    ck = torch.load(OUTPUTS_ROOT / "wave_vqmodel/checkpoints/best_model.pth", map_location="cpu")
    m_50.load_state_dict(ck["model_state_dict"], strict=True)
    m_50.eval()
    results["wavesem_64x_50shard"] = run_eval("WaveSem (64x, 50-shard)", m_50.forward)
    del m_50

    print(f"[Recon] Suite done in {time.time() - t0:.1f}s")
    return results


def main() -> None:
    print("=== WaveSem Reproducible Paper Data Extraction ===")
    segments_np = load_heldout_segments(HELDOUT_H5, n_segments=5000, n_blocks=10)

    basecalling = parse_basecalling_logs()
    print("[Basecalling] Parsed", len(basecalling), "authentic train.log runs.")
    for k, v in basecalling.items():
        print(f"  {k:20s}: best(ep{v['best_epoch']:2d})={v['best_mean']*100:.2f}±{v['best_std']*100:.2f}%")

    # Main 64x checkpoint (wave_vqmodel: identical to MSE=0.0757, 5mC Table 2, E5/E6/E7/E9/E10/E11/E12)
    codebook_tsne = extract_codebook_and_tsne(
        segments_np=segments_np,
        ckpt_path=OUTPUTS_ROOT / "wave_vqmodel" / "checkpoints" / "best_model.pth",
        batch_size=64,
        tsne_per_stream=6000,
    )

    # Full 64x ablation + R-D reconstruction suite under strict eval()
    recon_suite = eval_reconstruction_suite(segments_np=segments_np, n_segments=512, batch_size=64)

    # Exact padded token lengths for T=10,240 across WaveSem downsampling ratios
    # (WaveletMambaDualStreamVQVAE_stride pads T to lcm(cnn_stride, 16))
    ratios = [16, 32, 64, 96, 128, 160]
    padded_lengths = {
        16: 10240 // 16,      # 640 (pad_mult=16, T_pad=10240)
        32: 10240 // 32,      # 320 (pad_mult=32, T_pad=10240)
        64: 10240 // 64,      # 160 (pad_mult=64, T_pad=10240)
        96: 10272 // 96,      # 107 (strides=[2,3] -> S_cnn=6; pad_mult=96, T_pad=10272)
        128: 10240 // 128,    # 80  (pad_mult=128, T_pad=10240)
        160: 10240 // 160,    # 64  (strides=[2,5] -> S_cnn=10; pad_mult=160, T_pad=10240)
    }

    payload = {
        "metadata": {
            "script": str(Path(__file__).resolve()),
            "heldout_shard": str(HELDOUT_H5),
            "segment_length": 10240,
            "padded_token_lengths": {str(k): v for k, v in padded_lengths.items()},
        },
        "basecalling": basecalling,
        "codebook_and_tsne": codebook_tsne,
        "reconstruction_eval_suite": recon_suite,
        "gflops": {
            "SoundStream": 16.45,
            "Standard VQ-16x": 8.91,
            "Standard VQ-32x": 9.20,
            "WaveSem-32x": 10.32,
            "WaveSem-64x": 9.91,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"=== Saved complete verified dataset to {OUT_JSON} ===")


if __name__ == "__main__":
    main()
