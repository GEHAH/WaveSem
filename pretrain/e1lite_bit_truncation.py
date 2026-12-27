#!/usr/bin/env python
"""
e1lite_bit_truncation.py  (Experiment E1-lite)
==============================================
自实现 **ex-zd 式有损 bit-truncation** 压缩的 rate-distortion 评测，
在与 WaveSem 完全相同的 held-out 片段上给出「重建误差 vs 码率」曲线，
用于回应 Reviewer 1 Q2 —— "compare WaveSem and ex-zd, including reconstruction
error and downstream task performance"。

为什么用 bit-truncation 近似 ex-zd:
  真正的 ex-zd (Jayasooriya et al., Genome Research 2025) 对原始 int16 ADC 值做
  有损位截断 + SVB-zd 无损后端。其**失真完全来自位截断**（后端无损）。因此在
  「重建误差 vs 有效码率」这一维度上，均匀位截断是 ex-zd 失真行为的忠实代理，
  且不依赖安装 ex-zd/slow5tools 二进制。我们在结果中如实标注 `proxy`。

指标（在**归一化信号**上计算，与 WaveSem 报告的 MSE 同一量纲，可直接同图对比）:
  - 每个 bit 档: MSE / MAE / SNR(dB) / 有效码率 (bits/sample) / CR(vs int16) / CR(vs fp32)
  - 可选 (--with_wavesem): 叠加 WaveSem 实测工作点 (MSE + 有效码率) 作为 R-D 曲线上的单点

输出:
  - JSON:  bit_truncation_rd.json
  - LaTeX: 控制台打印 R-D 表
  - PNG:   rate_distortion_curve.png (bitrate vs MSE, log-y)
  - 可选:  --dump_recon 把某个 bit 档的重建信号存成 npz, 供 E2 (recon->basecall) 使用

用法:
  # 纯 bit-truncation (无需 GPU/模型):
  python e1lite_bit_truncation.py \
      --data_path raw_data/temp_signal_segments_10240 \
      --max_files 2 --num_samples 5000 \
      --bits 12,10,8,6,4,2 \
      --output_dir outputs/e1lite_bit_truncation

  # 叠加 WaveSem 工作点:
  python e1lite_bit_truncation.py ... --with_wavesem \
      --checkpoint outputs/wave_vqmodel/checkpoints/best_model.pth
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
#  Data loading (与 eval_texture_stream_ablation.py 相同的 held-out val 划分)
# ═══════════════════════════════════════════════════════════════════════════════

def load_val_signals(
    data_path: str,
    max_files: int = 2,
    num_samples: int = 5000,
    segment_length: int = 10240,
    seed: int = 42,
) -> np.ndarray:
    """返回 held-out 验证片段 numpy 数组 [N, L] (float32, 与训练同 seed 的 0.9/0.1 划分)。"""
    import torch
    from torch.utils.data import Subset
    from h5_data_process import HDF5SignalDataset

    h5_files = sorted(glob.glob(os.path.join(data_path, "*.h5")))
    if max_files > 0:
        h5_files = h5_files[:max_files]
    if not h5_files:
        raise ValueError(f"No *.h5 files found in {data_path}")

    dataset = HDF5SignalDataset(h5_files, target_length=segment_length, lazy_load=True)
    total = len(dataset)
    train_size = int(0.9 * total)
    val_size = total - train_size
    gen = torch.Generator().manual_seed(seed)
    _, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size], generator=gen)
    if 0 < num_samples < len(val_dataset):
        val_dataset = Subset(val_dataset, list(range(num_samples)))

    print(f"[Data] total={total} val={val_size} used={len(val_dataset)}")
    out = np.empty((len(val_dataset), segment_length), dtype=np.float32)
    for i in range(len(val_dataset)):
        out[i] = val_dataset[i].squeeze(0).numpy()
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Bit-truncation lossy codec (per-segment uniform quantization to b bits)
# ═══════════════════════════════════════════════════════════════════════════════

def bit_truncate(signals: np.ndarray, bits: int) -> np.ndarray:
    """对每个片段做 b-bit 均匀量化再反量化 (per-segment min-max 范围)。

    等价于把每个样本量化到 2^b 个电平——ex-zd 位截断失真的忠实代理。
    在归一化信号量纲上返回重建，便于与 WaveSem MSE 直接对比。
    """
    x = signals.astype(np.float64)
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    rng = np.clip(hi - lo, 1e-12, None)
    levels = (1 << bits) - 1  # 2^b - 1
    q = np.round((x - lo) / rng * levels)
    recon = q / levels * rng + lo
    return recon.astype(np.float32)


def rd_metrics(orig: np.ndarray, recon: np.ndarray) -> Dict[str, float]:
    diff = orig - recon
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    sig_p = np.mean(orig ** 2, axis=1)
    noi_p = np.clip(np.mean(diff ** 2, axis=1), 1e-12, None)
    snr = float(np.mean(10.0 * np.log10(np.clip(sig_p, 1e-12, None) / noi_p)))
    return {"mse": mse, "mae": mae, "snr_db": snr}


# ═══════════════════════════════════════════════════════════════════════════════
#  Optional: WaveSem operating point
# ═══════════════════════════════════════════════════════════════════════════════

def wavesem_operating_point(
    signals: np.ndarray,
    checkpoint: str,
    codebook_bits: float,
    batch_size: int = 64,
    device_str: str = "cuda",
) -> Optional[Dict[str, float]]:
    """跑 WaveSem 前向, 返回其在同一 held-out 集上的 (MSE, 有效码率 bits/sample)。"""
    try:
        import torch
        from wave_vqmodel import WaveletMambaDualStreamVQVAE

        device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        model = WaveletMambaDualStreamVQVAE(
            input_dim=1, hidden_dim=256, cnn_compression_ratio=4, wavelet="db4", learnable=True
        ).to(device)
        ckpt = torch.load(checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        L = signals.shape[1]
        mses, tok_per_seg = [], None
        with torch.no_grad():
            for i in range(0, len(signals), batch_size):
                xb = torch.from_numpy(signals[i:i + batch_size]).unsqueeze(1).to(device)  # [B,1,L]
                out = model(xb)
                recon = out[0]
                idx_low, idx_high = out[1], out[2]
                mses.append(float(((xb - recon) ** 2).mean().item()) * xb.size(0))
                if tok_per_seg is None:
                    n = 0
                    for idx in (idx_low, idx_high):
                        if idx is not None:
                            n += int(idx[0].numel()) if idx.dim() > 1 else int(idx.numel())
                    tok_per_seg = n
        mse = float(np.sum(mses) / len(signals))
        bitrate = tok_per_seg * codebook_bits / L  # bits/sample
        return {"mse": mse, "bitrate_bits_per_sample": bitrate,
                "tokens_per_segment": tok_per_seg, "codebook_bits_per_token": codebook_bits,
                "cr_vs_int16": 16.0 / bitrate, "cr_vs_fp32": 32.0 / bitrate}
    except Exception as e:
        print(f"[WaveSem] operating point failed: {e}")
        import traceback; traceback.print_exc()
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="E1-lite: bit-truncation rate-distortion (ex-zd proxy)")
    ap.add_argument("--data_path", type=str, required=True)
    ap.add_argument("--max_files", type=int, default=2)
    ap.add_argument("--num_samples", type=int, default=5000)
    ap.add_argument("--segment_length", type=int, default=10240)
    ap.add_argument("--bits", type=str, default="12,10,8,6,4,2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", type=str, default="outputs/e1lite_bit_truncation")
    # WaveSem reference point
    ap.add_argument("--with_wavesem", action="store_true")
    ap.add_argument("--checkpoint", type=str, default="outputs/wave_vqmodel/checkpoints/best_model.pth")
    ap.add_argument("--wavesem_codebook_bits", type=float, default=10.0,
                    help="每个 RVQ token 的比特数 (log2 codebook_size * n_quantizers 的等效); 默认 10")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda")
    # extras
    ap.add_argument("--no_plot", action="store_true")
    ap.add_argument("--dump_recon_bits", type=int, default=0,
                    help=">0 时把该 bit 档的重建信号存 npz, 供 E2 使用 (0=不存)")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    bit_list = [int(b) for b in args.bits.split(",") if b.strip()]

    print(f"\n{'#'*70}\n  E1-lite: bit-truncation rate-distortion (ex-zd proxy)\n{'#'*70}")
    signals = load_val_signals(args.data_path, args.max_files, args.num_samples,
                               args.segment_length, args.seed)

    rows: List[Dict] = []
    for b in bit_list:
        t0 = time.time()
        recon = bit_truncate(signals, b)
        m = rd_metrics(signals, recon)
        m.update({
            "method": f"bit-trunc-{b}bit",
            "bits": b,
            "bitrate_bits_per_sample": float(b),
            "cr_vs_int16": 16.0 / b,
            "cr_vs_fp32": 32.0 / b,
            "source": "proxy",
        })
        rows.append(m)
        print(f"  [{b:>2d}-bit] MSE={m['mse']:.6f} SNR={m['snr_db']:.2f}dB "
              f"bitrate={b}b/sample CR(int16)={16.0/b:.1f}x  ({time.time()-t0:.1f}s)")
        if args.dump_recon_bits == b:
            npz = os.path.join(args.output_dir, f"recon_bit{b}.npz")
            np.savez_compressed(npz, original=signals, reconstructed=recon)
            print(f"  [dump] {npz}")

    wavesem_pt = None
    if args.with_wavesem:
        print("\n[WaveSem] computing operating point on the same held-out set ...")
        wavesem_pt = wavesem_operating_point(
            signals, args.checkpoint, args.wavesem_codebook_bits,
            args.batch_size, args.device)
        if wavesem_pt:
            print(f"  WaveSem: MSE={wavesem_pt['mse']:.6f} "
                  f"bitrate={wavesem_pt['bitrate_bits_per_sample']:.3f}b/sample "
                  f"CR(int16)={wavesem_pt['cr_vs_int16']:.1f}x "
                  f"(tokens/seg={wavesem_pt['tokens_per_segment']}, "
                  f"bits/token={wavesem_pt['codebook_bits_per_token']})")

    result = {
        "experiment": "E1-lite bit-truncation rate-distortion (ex-zd proxy)",
        "num_samples": int(len(signals)),
        "segment_length": args.segment_length,
        "bit_truncation": rows,
        "wavesem": wavesem_pt,
    }
    out_json = os.path.join(args.output_dir, "bit_truncation_rd.json")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved] {out_json}")

    # LaTeX table
    print("\n── LaTeX Table ──")
    print(r"\begin{tabular}{l c c c c}")
    print(r"\toprule")
    print(r"Method & Bitrate (b/sample) $\downarrow$ & CR (vs int16) $\uparrow$ & MSE $\downarrow$ & SNR (dB) $\uparrow$ \\")
    print(r"\midrule")
    for r in rows:
        print(f"ex-zd proxy ({r['bits']}-bit) & {r['bits']:.1f} & {r['cr_vs_int16']:.1f} & "
              f"{r['mse']:.4f} & {r['snr_db']:.2f} \\\\")
    if wavesem_pt:
        print(r"\midrule")
        print(f"WaveSem (ours) & {wavesem_pt['bitrate_bits_per_sample']:.2f} & "
              f"{wavesem_pt['cr_vs_int16']:.1f} & {wavesem_pt['mse']:.4f} & -- \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")

    # Plot R-D curve
    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            br = [r["bitrate_bits_per_sample"] for r in rows]
            mse = [r["mse"] for r in rows]
            plt.figure(figsize=(6, 4.5))
            plt.plot(br, mse, "o-", label="ex-zd proxy (bit-truncation)", color="tab:blue")
            if wavesem_pt:
                plt.scatter([wavesem_pt["bitrate_bits_per_sample"]], [wavesem_pt["mse"]],
                            color="tab:red", zorder=5, s=80, marker="*",
                            label="WaveSem (ours)")
            plt.yscale("log")
            plt.xlabel("Effective bitrate (bits/sample)")
            plt.ylabel("Reconstruction MSE (log)")
            plt.title("Rate-Distortion: WaveSem vs bit-truncation (ex-zd proxy)")
            plt.grid(True, which="both", alpha=0.3)
            plt.legend()
            png = os.path.join(args.output_dir, "rate_distortion_curve.png")
            plt.savefig(png, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"[Saved] {png}")
        except Exception as e:
            print(f"[plot skipped] {e}")

    print("\n✅ E1-lite complete!")


if __name__ == "__main__":
    main()
