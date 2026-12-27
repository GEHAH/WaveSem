#!/usr/bin/env python
"""
e7_throughput_memory.py  (Experiment E7)
========================================
Wall-clock 压缩/解压吞吐与峰值内存实测，回应 Reviewer 2 Q2 —— "what are the
compression and decompression wall-clock throughputs, and how do they compare
with GZIP, SLOW5/BLOW5, and ex-zd?"

测量对象:
  - WaveSem (neural, GPU/CPU): encode = forward_compress (原始信号 -> RVQ tokens);
    round-trip = forward (encode + decode 重建)。报告 encode-only 与 round-trip 两个吞吐,
    以及峰值显存 (torch.cuda.max_memory_allocated) 或进程 RSS。
  - 通用无损: GZIP / Zstd / LZMA / BZ2, 作用在 int16 字节流上 (纳米孔信号的标准存储粒度)。
    报告 encode/decode MB/s 与压缩率 (CR vs int16)。
  - SLOW5/BLOW5 (SVB-zd) 与 ex-zd: 若 PATH 中有 slow5tools(≥1.3), **实测** CR + encode/decode
    MB/s; 否则 literature 占位。lossy 用 `slow5tools degrade -b N -s ex-zd`。

吞吐口径:
  MB/s 以 **原始 int16 数据量** (samples * 2 bytes) 为分子, 便于跨方法可比。

输出:
  - JSON: throughput_memory.json
  - LaTeX: 控制台打印表

用法:
  python e7_throughput_memory.py \
      --data_path raw_data/temp_signal_segments_10240 \
      --max_files 2 --num_samples 2000 \
      --checkpoint outputs/wave_vqmodel/checkpoints/best_model.pth \
      --output_dir outputs/e7_throughput_memory \
      --with_slow5tools   # 可选; 有 slow5tools 时实测 SLOW5/ex-zd
"""
from __future__ import annotations

import argparse
import bz2
import glob
import gzip
import json
import lzma
import os
import resource
import sys
import time
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import warnings
warnings.filterwarnings("ignore")

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False


# ═══════════════════════════════════════════════════════════════════════════════
#  Data loading (held-out val split, 与其它 E 脚本一致)
# ═══════════════════════════════════════════════════════════════════════════════

def load_val_signals(data_path, max_files, num_samples, segment_length, seed) -> np.ndarray:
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
    gen = torch.Generator().manual_seed(seed)
    _, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, total - train_size], generator=gen)
    if 0 < num_samples < len(val_dataset):
        val_dataset = Subset(val_dataset, list(range(num_samples)))
    print(f"[Data] total={total} used={len(val_dataset)}")
    out = np.empty((len(val_dataset), segment_length), dtype=np.float32)
    for i in range(len(val_dataset)):
        out[i] = val_dataset[i].squeeze(0).numpy()
    return out


def peak_rss_mb() -> float:
    """进程峰值常驻内存 (MB). Linux ru_maxrss 单位为 KB。"""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ═══════════════════════════════════════════════════════════════════════════════
#  Generic lossless codecs on int16 bytes
# ═══════════════════════════════════════════════════════════════════════════════

def to_int16_bytes(signals: np.ndarray) -> bytes:
    """把归一化 float 信号映射回 int16 量纲的字节流 (标准存储粒度)。"""
    x = signals.astype(np.float64)
    lo, hi = x.min(), x.max()
    rng = max(hi - lo, 1e-12)
    q = np.round((x - lo) / rng * 65535 - 32768).astype(np.int16)
    return q.tobytes()


def bench_generic(name: str, raw: bytes, compress_fn, decompress_fn, repeat: int = 1) -> Dict:
    raw_mb = len(raw) / 1e6
    # compress
    t0 = time.time()
    for _ in range(repeat):
        comp = compress_fn(raw)
    enc_s = (time.time() - t0) / repeat
    # decompress
    t0 = time.time()
    for _ in range(repeat):
        back = decompress_fn(comp)
    dec_s = (time.time() - t0) / repeat
    assert back == raw, f"{name}: round-trip mismatch"
    cr = len(raw) / max(len(comp), 1)
    return {
        "method": name, "type": "lossless", "source": "measured",
        "cr_vs_int16": cr,
        "encode_mb_s": raw_mb / max(enc_s, 1e-9),
        "decode_mb_s": raw_mb / max(dec_s, 1e-9),
        "compressed_size_mb": len(comp) / 1e6,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  WaveSem throughput
# ═══════════════════════════════════════════════════════════════════════════════

def bench_wavesem(signals: np.ndarray, checkpoint: str, batch_size: int,
                  device_str: str) -> Optional[Dict]:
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

        n, L = signals.shape
        raw_mb = n * L * 2 / 1e6  # int16 等价原始大小
        x_all = torch.from_numpy(signals).unsqueeze(1)  # [N,1,L]

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()

        # warmup
        with torch.no_grad():
            _ = model(x_all[:min(batch_size, n)].to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()

        # encode-only (forward_compress -> tokens)
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, n, batch_size):
                xb = x_all[i:i + batch_size].to(device)
                _ = model.forward_compress(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        enc_s = time.time() - t0

        # round-trip (forward = encode + decode)
        t0 = time.time()
        with torch.no_grad():
            for i in range(0, n, batch_size):
                xb = x_all[i:i + batch_size].to(device)
                _ = model(xb)
        if device.type == "cuda":
            torch.cuda.synchronize()
        rt_s = time.time() - t0

        peak_gpu_mb = (torch.cuda.max_memory_allocated(device) / 1e6
                       if device.type == "cuda" else None)

        return {
            "method": "WaveSem (ours)", "type": "lossy-neural", "source": "measured",
            "device": device.type,
            "encode_mb_s": raw_mb / max(enc_s, 1e-9),
            "roundtrip_mb_s": raw_mb / max(rt_s, 1e-9),
            "peak_gpu_mem_mb": peak_gpu_mb,
            "batch_size": batch_size,
            "note": "encode = forward_compress (signal->tokens); roundtrip = forward (encode+decode)",
        }
    except Exception as e:
        print(f"[WaveSem] throughput bench failed: {e}")
        import traceback; traceback.print_exc()
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  SLOW5 / ex-zd via slow5tools (P1, R2.Q2)
# ═══════════════════════════════════════════════════════════════════════════════

def float_to_adc_list(signals: np.ndarray, adc_bits: int = 11) -> List[np.ndarray]:
    lo = signals.min(axis=1, keepdims=True)
    hi = signals.max(axis=1, keepdims=True)
    rng = np.clip(hi - lo, 1e-12, None)
    levels = (1 << adc_bits) - 1
    q = np.round((signals - lo) / rng * levels).astype(np.int32)
    q = np.clip(q, 0, levels).astype(np.int16)
    return [q[i] for i in range(q.shape[0])]


def bench_slow5tools_suite(
    signals: np.ndarray,
    slow5tools: str,
    work_dir: str,
    threads: int = 8,
    record_compress: str = "zlib",
    degrade_bits: int = 3,
    pod5_path: str = "",
    pod5_max_reads: int = 300,
) -> List[Dict]:
    """Measure SLOW5(SVB-zd), ex-zd lossless, ex-zd lossy(-b N).

    Prefer real POD5 when provided — synthetic H5→ADC deltas make ex-zd assert.
    """
    from e1_real_exzd import (
        write_slow5_from_int16,
        compress_blow5,
        degrade_blow5,
        decompress_to_slow5,
        file_mb,
        load_pod5_signals,
        evaluate_codec_suite,
    )

    os.makedirs(work_dir, exist_ok=True)
    if pod5_path and os.path.isfile(pod5_path):
        print(f"  [E7] using real POD5 for slow5tools: {pod5_path}")
        ids, adc = load_pod5_signals(pod5_path, max_reads=pod5_max_reads)
        block = evaluate_codec_suite(
            slow5tools, work_dir, ids, adc, float_ref=None,
            bits_list=[degrade_bits], threads=threads,
            record_compress=record_compress, tag="e7pod5",
            enable_exzd=True,
        )
        return block["results"]

    print("  [E7] no POD5 — synthetic ADC; ex-zd may be skipped on failure")
    ids = [f"e7_{i:06d}" for i in range(len(signals))]
    adc = float_to_adc_list(signals)
    block = evaluate_codec_suite(
        slow5tools, work_dir, ids, adc, float_ref=None,
        bits_list=[degrade_bits], threads=threads,
        record_compress=record_compress, tag="e7h5",
        enable_exzd=True, lossy_sig_compress="svb-zd",
    )
    return block["results"]


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="E7: throughput & memory")
    ap.add_argument("--data_path", type=str, required=True)
    ap.add_argument("--max_files", type=int, default=2)
    ap.add_argument("--num_samples", type=int, default=2000)
    ap.add_argument("--segment_length", type=int, default=10240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint", type=str, default="outputs/wave_vqmodel/checkpoints/best_model.pth")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--zstd_level", type=int, default=19)
    ap.add_argument("--gzip_level", type=int, default=6)
    ap.add_argument("--skip_wavesem", action="store_true")
    ap.add_argument("--with_slow5tools", action="store_true",
                    help="Measure SLOW5/ex-zd via slow5tools (P1 / R2.Q2)")
    ap.add_argument("--slow5tools", default=None)
    ap.add_argument("--slow5_threads", type=int, default=8)
    ap.add_argument("--exzd_degrade_bits", type=int, default=3,
                    help="LSB bits eliminated for lossy ex-zd (default 3 ≈ paper ~4× regime)")
    ap.add_argument("--pod5_path", default="",
                    help="Real POD5 for authentic slow5tools CR/throughput (recommended)")
    ap.add_argument("--pod5_max_reads", type=int, default=300)
    ap.add_argument("--keep_slow5_workdir", action="store_true")
    ap.add_argument("--output_dir", type=str, default="outputs/e7_throughput_memory")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n{'#'*70}\n  E7: wall-clock throughput & memory\n{'#'*70}")

    signals = load_val_signals(args.data_path, args.max_files, args.num_samples,
                               args.segment_length, args.seed)
    raw = to_int16_bytes(signals)
    print(f"[Raw] int16 payload = {len(raw)/1e6:.1f} MB ({len(signals)} x {args.segment_length})")

    results: List[Dict] = []

    # ── generic lossless ──
    print("\n── generic lossless codecs (CPU) ──")
    results.append(bench_generic(
        f"GZIP (L{args.gzip_level})", raw,
        lambda b: gzip.compress(b, args.gzip_level), gzip.decompress))
    if HAS_ZSTD:
        cctx = zstd.ZstdCompressor(level=args.zstd_level)
        dctx = zstd.ZstdDecompressor()
        results.append(bench_generic(
            f"Zstd (L{args.zstd_level})", raw, cctx.compress, dctx.decompress))
    else:
        print("  [skip] zstandard not installed")
    results.append(bench_generic("LZMA", raw, lzma.compress, lzma.decompress))
    results.append(bench_generic("BZ2", raw, bz2.compress, bz2.decompress))
    for r in results:
        print(f"  {r['method']:<14s} CR={r['cr_vs_int16']:.2f}x  "
              f"enc={r['encode_mb_s']:.1f} MB/s  dec={r['decode_mb_s']:.1f} MB/s")

    # ── WaveSem ──
    if not args.skip_wavesem:
        print("\n── WaveSem (neural) ──")
        ws = bench_wavesem(signals, args.checkpoint, args.batch_size, args.device)
        if ws:
            results.append(ws)
            mem = f"{ws['peak_gpu_mem_mb']:.0f} MB GPU" if ws["peak_gpu_mem_mb"] else "n/a (CPU)"
            print(f"  WaveSem [{ws['device']}] enc={ws['encode_mb_s']:.1f} MB/s  "
                  f"roundtrip={ws['roundtrip_mb_s']:.1f} MB/s  peak={mem}")

    # ── SLOW5 / ex-zd (measured if requested + available) ──
    lit: List[Dict] = []
    if args.with_slow5tools:
        print("\n── SLOW5 / ex-zd (slow5tools measured) ──")
        try:
            from e1_real_exzd import which_slow5tools
            import shutil
            s5 = which_slow5tools(args.slow5tools)
            work = os.path.join(args.output_dir, "_slow5_work")
            rows = bench_slow5tools_suite(
                signals, s5, work,
                threads=args.slow5_threads,
                degrade_bits=args.exzd_degrade_bits,
                pod5_path=args.pod5_path,
                pod5_max_reads=args.pod5_max_reads,
            )
            results.extend(rows)
            if not args.keep_slow5_workdir:
                shutil.rmtree(work, ignore_errors=True)
        except Exception as e:
            print(f"  [fail] slow5tools bench: {e}")
            lit = [
                {"method": "SLOW5/BLOW5 (SVB-zd)", "type": "lossless", "source": "literature",
                 "note": f"measurement failed: {e}"},
                {"method": "ex-zd", "type": "lossy", "source": "literature",
                 "note": f"measurement failed: {e}"},
            ]
    else:
        lit = [
            {"method": "SLOW5/BLOW5 (SVB-zd)", "type": "lossless", "source": "literature",
             "note": "pass --with_slow5tools after install_slow5tools.sh"},
            {"method": "ex-zd", "type": "lossy", "source": "literature",
             "note": "pass --with_slow5tools after install_slow5tools.sh"},
        ]

    out = {
        "experiment": "E7 throughput & memory",
        "num_samples": int(len(signals)),
        "segment_length": args.segment_length,
        "raw_int16_mb": len(raw) / 1e6,
        "measured": results,
        "literature": lit,
        "process_peak_rss_mb": peak_rss_mb(),
    }
    out_json = os.path.join(args.output_dir, "throughput_memory.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved] {out_json}")
    print(f"[Process peak RSS] {out['process_peak_rss_mb']:.0f} MB")

    # ── LaTeX table ──
    print("\n── LaTeX Table ──")
    print(r"\begin{tabular}{l l c c c}")
    print(r"\toprule")
    print(r"Method & Type & CR (int16) & Encode (MB/s) & Decode/RT (MB/s) \\")
    print(r"\midrule")
    for r in results:
        cr = f"{r.get('cr_vs_int16'):.2f}" if r.get("cr_vs_int16") else "--"
        enc = f"{r.get('encode_mb_s'):.1f}" if r.get("encode_mb_s") else "--"
        dec = (f"{r.get('decode_mb_s'):.1f}" if r.get("decode_mb_s")
               else (f"{r.get('roundtrip_mb_s'):.1f}" if r.get("roundtrip_mb_s") else "--"))
        print(f"{r['method']} & {r['type']} & {cr} & {enc} & {dec} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")

    print("\n✅ E7 complete!")


if __name__ == "__main__":
    main()
