#!/usr/bin/env python
"""
e2_prepare_recon.py  (Experiment E2 · Stage A —— 在 llm3.10 环境运行)
====================================================================
为「重建信号 -> 现成 Bonito basecaller」实验准备各 condition 的信号。

读取 basecalling_architectures 的验证 chunks (chunks.npy, [N, 5000] 归一化信号),
产生以下 condition 并存成一个 npz, 供 Stage B (e2_basecall_eval.py) 在含 parasail
的 basecalling 环境里用**同一** off-the-shelf Bonito 逐一 basecall + 评准确率:
  - clean       : 原始 chunk (上界参考)
  - wavesem     : WaveSem 有损重建 (encode->RVQ tokens->decode 重建信号)
  - bittrunc-8  : 8-bit 位截断 (ex-zd 代理, 近无损)
  - bittrunc-4  : 4-bit 位截断 (ex-zd 代理, 强有损)

设计原因 (双阶段): WaveSem 依赖 (pywt/local_attention) 只在 llm3.10;
parasail + basecalling 框架在 ont3.10。两环境不重叠, 故拆成两步用 npz 衔接。

WaveSem 长度对齐: chunk 长 5000 不是 64 的倍数, 而 WaveSem (CNN×4 + DWT levels=4)
下采样因子 64。右侧 pad 到 5056 (=79×64) 重建后再裁回 5000。

用法 (llm3.10):
  python e2_prepare_recon.py \
      --data_dir ./data/example_data_dna_r10.4.1_v0/validation \
      --num_samples 2000 \
      --checkpoint outputs/wave_vqmodel/checkpoints/best_model.pth \
      --output outputs/e2_recon_basecall/e2_conditions.npz
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import warnings
warnings.filterwarnings("ignore")

DOWNSAMPLE_FACTOR = 64  # CNN compression_ratio(4) * 2^DWT_levels(4) = 4*16

# WaveSem 预训练 (HG002, raw_data/temp_signal_segments_10240) 的分布统计量。
# 实测: per-segment median=-0.0231, MAD*1.4826=0.9190, 段长 10240。
# 对照: basecalling chunks.npy 为 +0.3143 / 1.0458, 段长 5000 —— 故必须做域/长度对齐。
TRAIN_MEDIAN = -0.0231
TRAIN_MAD = 0.9190
TRAIN_LEN = 10240


def bit_truncate(signals: np.ndarray, bits: int) -> np.ndarray:
    """per-segment 均匀 b-bit 量化再反量化 (ex-zd 位截断代理)。"""
    x = signals.astype(np.float64)
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    rng = np.clip(hi - lo, 1e-12, None)
    levels = (1 << bits) - 1
    q = np.round((x - lo) / rng * levels)
    return (q / levels * rng + lo).astype(np.float32)


def med_mad(a: np.ndarray):
    m = np.median(a, axis=1, keepdims=True)
    mad = np.median(np.abs(a - m), axis=1, keepdims=True) * 1.4826
    return m, np.clip(mad, 1e-6, None)


def wavesem_reconstruct(signals: np.ndarray, checkpoint: str, batch_size: int,
                        device_str: str, train_median: float = TRAIN_MEDIAN,
                        train_mad: float = TRAIN_MAD,
                        target_len: int = TRAIN_LEN) -> np.ndarray:
    """WaveSem 重建, 并消除两个与预训练分布的错配。

    (1) 域对齐 —— 必须在**编码之前**。basecalling chunks 的 per-segment
        median/MAD 是 +0.314 / 1.046, 而 WaveSem 预训练 (HG002) 是 -0.023 / 0.919。
        直接喂进去等于让编码器处理域外输入。这里用每个 chunk **自身**的 median/MAD
        做仿射映射到训练统计量, 解码后再用同一组常数做**精确逆变换** —— 可逆、
        不引用 clean 信号, 无泄漏。
        (旧版只在重建后做尺度对齐, 准确率仅从 0.4914 -> 0.4935, 印证损伤发生在编码器内部。)

    (2) 长度对齐。预训练长度 10240 (语义流 Transformer 看 160 个 token); chunk 长 5000
        补到 5056 只有 79 个 token, 是训练长度的一半。这里反射填充到 10240 后重建、
        再裁回中间 5000。
    """
    import torch
    from wave_vqmodel import WaveletMambaDualStreamVQVAE

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model = WaveletMambaDualStreamVQVAE(
        input_dim=1, hidden_dim=256, cnn_compression_ratio=4, wavelet="db4", learnable=True
    ).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n, L = signals.shape

    # ── (1) 域对齐: per-chunk 仿射 -> 预训练统计量 ──
    m_in, s_in = med_mad(signals)
    z = ((signals - m_in) / s_in * train_mad + train_median).astype(np.float32)
    print(f"[domain-align] 输入 per-seg median={m_in.mean():.4f} MAD={s_in.mean():.4f} "
          f"-> 训练域 median={train_median:.4f} MAD={train_mad:.4f}")

    # ── (2) 长度对齐 ──
    if target_len and target_len > L:
        pad_l = (target_len - L) // 2
        pad_r = target_len - L - pad_l
        Lpad = target_len
        pad_mode = "reflect"
    else:
        pad_l, pad_mode = 0, "edge"
        Lpad = int(np.ceil(L / DOWNSAMPLE_FACTOR) * DOWNSAMPLE_FACTOR)
        pad_r = Lpad - L
    print(f"[length-align] {L} -> {Lpad} ({pad_mode}, left={pad_l} right={pad_r}), "
          f"tokens {Lpad // DOWNSAMPLE_FACTOR} (训练 {TRAIN_LEN // DOWNSAMPLE_FACTOR})")

    zrec = np.empty_like(z)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            zb = z[i:i + batch_size]
            if pad_l or pad_r:
                zb = np.pad(zb, ((0, 0), (pad_l, pad_r)), mode=pad_mode)
            t = torch.from_numpy(zb).unsqueeze(1).to(device)   # [B,1,Lpad]
            out = model(t)[0].squeeze(1).cpu().numpy()          # [B,Lpad]
            zrec[i:i + batch_size] = out[:, pad_l:pad_l + L]

    # ── (3) 精确逆变换回输入尺度 (basecaller 期望的约定) ──
    recon = ((zrec - train_median) / train_mad * s_in + m_in).astype(np.float32)
    print(f"[WaveSem] reconstructed {n} chunks on {device.type}; "
          f"MSE(训练域内)={np.mean((z - zrec) ** 2):.6f}  "
          f"MSE(还原后 vs clean)={np.mean((signals - recon) ** 2):.6f}")
    return recon


def renorm_self(recon: np.ndarray, corpus_median: float, corpus_mad: float) -> np.ndarray:
    """诊断条件: 只用 recon **自身**的 per-chunk median/MAD, 把它映射到 basecaller
    输入格式的两个标量常数上。不引用任何 clean 信号的逐 read 信息, 因此不构成泄漏。"""
    m_r, s_r = med_mad(recon)
    return ((recon - m_r) / s_r * corpus_mad + corpus_median).astype(np.float32)


def diagnose_recon(clean: np.ndarray, recon: np.ndarray, max_lag: int = 16, subset: int = 256):
    """诊断 WaveSem 重建误差的性质: 相关性 / 尺度错位 / 时间平移。"""
    xc = clean - clean.mean(1, keepdims=True)
    yc = recon - recon.mean(1, keepdims=True)
    num = (xc * yc).sum(1)
    den = np.sqrt((xc ** 2).sum(1) * (yc ** 2).sum(1)) + 1e-12
    r = num / den
    var_clean = (xc ** 2).mean(1)
    raw_mse = np.mean((clean - recon) ** 2)
    affine_resid = np.mean(var_clean * (1.0 - r ** 2))  # 去掉最优仿射后的残差 (纯形状误差)

    # 整数时间平移诊断 (子集加速)
    k = min(subset, clean.shape[0])
    c, y = clean[:k], recon[:k]
    best_lag, best_mse, lag0_mse = 0, None, None
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = c[:, lag:], y[:, :y.shape[1] - lag] if lag > 0 else y
        else:
            a, b = c[:, :lag], y[:, -lag:]
        mse = np.mean((a - b) ** 2)
        if lag == 0:
            lag0_mse = mse
        if best_mse is None or mse < best_mse:
            best_mse, best_lag = mse, lag

    print(f"[diag] per-read Pearson r: mean={r.mean():.4f} (min={r.min():.3f}, p10={np.percentile(r,10):.3f})")
    print(f"[diag] raw MSE={raw_mse:.4f}  affine-residual MSE={affine_resid:.4f} "
          f"(scale/offset 贡献={raw_mse-affine_resid:.4f})")
    print(f"[diag] time-lag: best_lag={best_lag} samples  MSE@lag0={lag0_mse:.4f} -> MSE@best={best_mse:.4f}")
    if abs(best_lag) >= 1 and lag0_mse is not None and best_mse < 0.9 * lag0_mse:
        print(f"[diag] ⚠️ 存在 {best_lag}-sample 系统平移 (MSE 降 {100*(1-best_mse/lag0_mse):.0f}%) —— basecalling 会受害, 建议对齐后再评。")
    return best_lag


def main():
    ap = argparse.ArgumentParser(description="E2 Stage A: prepare reconstructed conditions")
    ap.add_argument("--data_dir", type=str, required=True,
                    help="含 chunks.npy 的 (validation) 目录")
    ap.add_argument("--num_samples", type=int, default=2000)
    ap.add_argument("--checkpoint", type=str,
                    default="outputs/wave_vqmodel/checkpoints/best_model.pth")
    ap.add_argument("--bits", type=str, default="8,4,2",
                    help="位截断比特数。2-bit(=2 b/sample, 8x CR) 是与 WaveSem "
                         "(1.125 b/sample, 14.2x CR) 最接近的**速率匹配**对照; "
                         "4-bit 给了代理方法 3.5 倍码率预算, 对我们不公平。")
    ap.add_argument("--train_median", type=float, default=TRAIN_MEDIAN,
                    help="WaveSem 预训练分布的 per-segment median (域对齐用)")
    ap.add_argument("--train_mad", type=float, default=TRAIN_MAD,
                    help="WaveSem 预训练分布的 per-segment MAD*1.4826 (域对齐用)")
    ap.add_argument("--target_len", type=int, default=TRAIN_LEN,
                    help="重建时对齐到的序列长度 (默认 10240 = 预训练长度; "
                         "设 0 则退回旧行为: 只补到 64 的倍数)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--skip_wavesem", action="store_true", help="仅做 bit-truncation (CPU smoke)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    chunks_path = os.path.join(args.data_dir, "chunks.npy")
    if not os.path.exists(chunks_path):
        raise FileNotFoundError(f"chunks.npy not found in {args.data_dir}")

    print(f"\n{'#'*70}\n  E2 Stage A: prepare reconstructed conditions\n{'#'*70}")
    arr = np.load(chunks_path, mmap_mode="r")
    n = min(args.num_samples, arr.shape[0]) if args.num_samples > 0 else arr.shape[0]
    x_clean = np.array(arr[:n], dtype=np.float32)
    print(f"[Data] chunks={arr.shape} -> using {x_clean.shape}")

    conditions = {"x_clean": x_clean, "index": np.arange(n)}

    bit_list = [int(b) for b in args.bits.split(",") if b.strip()]
    for b in bit_list:
        t0 = time.time()
        conditions[f"x_bittrunc{b}"] = bit_truncate(x_clean, b)
        print(f"[bit-trunc {b}] MSE={np.mean((x_clean-conditions[f'x_bittrunc{b}'])**2):.6f} "
              f"({time.time()-t0:.1f}s)")

    if not args.skip_wavesem:
        recon = wavesem_reconstruct(
            x_clean, args.checkpoint, args.batch_size, args.device,
            train_median=args.train_median, train_mad=args.train_mad,
            target_len=args.target_len)
        conditions["x_wavesem"] = recon
        # 诊断误差性质 (相关/尺度/平移)
        diagnose_recon(x_clean, recon)
        # 诊断条件: 仅用 recon 自身统计量映射到输入格式的语料级常数 (无泄漏)
        c_med = float(np.median(np.median(x_clean, axis=1)))
        c_mad = float(np.median(med_mad(x_clean)[1]))
        conditions["x_wavesem_selfnorm"] = renorm_self(recon, c_med, c_mad)
        print(f"[WaveSem-selfnorm] 语料级常数 median={c_med:.4f} MAD={c_mad:.4f}; "
              f"MSE={np.mean((x_clean - conditions['x_wavesem_selfnorm']) ** 2):.6f}")

    np.savez_compressed(args.output, **conditions)
    print(f"\n[Saved] {args.output}  (conditions: {[k for k in conditions if k.startswith('x_')]})")
    print("✅ E2 Stage A complete!")


if __name__ == "__main__":
    main()
