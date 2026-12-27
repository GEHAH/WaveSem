#!/usr/bin/env python
"""
e1_real_exzd.py  (Experiment E1 — REAL ex-zd / SLOW5)
=====================================================
用 **真实 slow5tools** 实测 SLOW5(SVB-zd) 与 ex-zd (lossless + lossy degrade)
的压缩率、吞吐、重建误差，回应 Reviewer 1 Q2 / Reviewer 2 Q2。

与 E1-lite (bit-truncation proxy) 的区别:
  - 这里调用 slow5tools 二进制: `-s svb-zd` / `-s ex-zd` / `degrade -b N`
  - CR 来自真实 BLOW5 文件体积 (含 record 压缩 zlib/zstd + signal 压缩)
  - 失真来自 slow5tools degrade 的 LSB 消除 (ex-zd lossy 的官方实现)

两条数据路径 (可同时跑):
  A) --pod5_path : 真实 POD5 reads → 写 SLOW5 → 压缩/degrade → CR + 吞吐 + ADC-MSE
  B) --data_path : 与 WaveSem 相同 held-out H5 片段 → 映射到 11-bit ADC → 同上
                  → 再在 MAD 归一化量纲上算 MSE, 与 WaveSem 同图对比

前置:
  bash install_slow5tools.sh
  export PATH=...  # 确保 `slow5tools` 在 PATH
  # 可选 GPU: --with_wavesem

用法 (推荐, GPU 节点):
  bash run_E1_real_exzd.sh
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def which_slow5tools(explicit: Optional[str] = None) -> str:
    path = explicit or shutil.which("slow5tools")
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(
            "slow5tools not found. Run: bash install_slow5tools.sh "
            "then `conda activate slow5tools` (or export PATH)."
        )
    return path


def run_cmd(cmd: List[str], cwd: Optional[str] = None) -> Tuple[float, str]:
    """Run command; return (wall_seconds, combined stdout+stderr)."""
    t0 = time.perf_counter()
    p = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(
            f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout}"
        )
    return dt, p.stdout


def file_mb(path: str) -> float:
    return os.path.getsize(path) / (1024.0 * 1024.0)


def rd_metrics(orig: np.ndarray, recon: np.ndarray) -> Dict[str, float]:
    diff = orig.astype(np.float64) - recon.astype(np.float64)
    mse = float(np.mean(diff ** 2))
    mae = float(np.mean(np.abs(diff)))
    sig_p = np.mean(orig.astype(np.float64) ** 2, axis=-1)
    err_p = np.mean(diff ** 2, axis=-1)
    snr = float(np.mean(10.0 * np.log10(np.clip(sig_p, 1e-12, None) / np.clip(err_p, 1e-12, None))))
    return {"mse": mse, "mae": mae, "snr_db": snr}


def mad_normalize(x: np.ndarray) -> np.ndarray:
    """Per-read median/MAD normalize (Bonito-style), last axis = time."""
    med = np.median(x, axis=-1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=-1, keepdims=True)
    mad = np.maximum(mad, 1e-6) * 1.4826
    return ((x - med) / mad).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
#  Write / read SLOW5 via pyslow5
# ═══════════════════════════════════════════════════════════════════════════════

def write_slow5_from_int16(
    path: str,
    signals: List[np.ndarray],
    read_ids: Optional[List[str]] = None,
    sampling_rate: float = 5000.0,
    digitisation: float = 2048.0,
    range_: float = 200.0,
    offset: float = 0.0,
) -> Dict[str, float]:
    """Write a plaintext SLOW5 from int16 ADC arrays. Returns payload stats."""
    import pyslow5

    if read_ids is None:
        read_ids = [f"read_{i:06d}" for i in range(len(signals))]
    assert len(read_ids) == len(signals)

    if os.path.exists(path):
        os.remove(path)
    s5 = pyslow5.Open(path, "w")
    # Minimal header: pyslow5 may auto-write on first record; populate what we can.
    try:
        h = s5.get_empty_header()
        h["asic_id"] = "wavesem_e1_bench"
        h["device_type"] = "promethion"
        h["exp_start_time"] = "2024-01-01T00:00:00Z"
        h["flow_cell_id"] = "E1REAL"
        h["experiment_duration_set"] = "0"
        h["sample_frequency"] = str(int(sampling_rate))
        s5.write_header(h)
    except Exception as e:
        print(f"[warn] write_header skipped ({e}); relying on first-record auto-header")

    n_samples = 0
    for rid, sig in zip(read_ids, signals):
        sig = np.asarray(sig, dtype=np.int16)
        rec = s5.get_empty_record()
        rec["read_id"] = rid
        rec["read_group"] = 0
        rec["digitisation"] = float(digitisation)
        rec["offset"] = float(offset)
        rec["range"] = float(range_)
        rec["sampling_rate"] = float(sampling_rate)
        rec["len_raw_signal"] = int(sig.shape[0])
        rec["signal"] = sig
        s5.write_record(rec)
        n_samples += int(sig.shape[0])
    s5.close()

    raw_int16_mb = n_samples * 2 / (1024.0 * 1024.0)
    return {
        "n_reads": len(signals),
        "n_samples": n_samples,
        "raw_int16_mb": raw_int16_mb,
        "slow5_mb": file_mb(path),
    }


def read_all_signals(path: str) -> Dict[str, np.ndarray]:
    import pyslow5
    s5 = pyslow5.Open(path, "r")
    out = {}
    for rec in s5.seq_reads():
        out[rec["read_id"]] = np.asarray(rec["signal"], dtype=np.int16)
    s5.close()
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Data sources
# ═══════════════════════════════════════════════════════════════════════════════

def load_pod5_signals(
    pod5_path: str, max_reads: int = 500, max_samples_per_read: int = 0
) -> Tuple[List[str], List[np.ndarray]]:
    import pod5

    ids, sigs = [], []
    with pod5.Reader(pod5_path) as reader:
        for i, read in enumerate(reader.reads()):
            if i >= max_reads:
                break
            sig = np.asarray(read.signal, dtype=np.int16)
            if max_samples_per_read > 0 and sig.shape[0] > max_samples_per_read:
                sig = sig[:max_samples_per_read]
            ids.append(str(read.read_id))
            sigs.append(sig)
    if not sigs:
        raise RuntimeError(f"No reads loaded from {pod5_path}")
    print(f"[POD5] loaded {len(sigs)} reads from {pod5_path}")
    return ids, sigs


def load_h5_val_as_adc(
    data_path: str,
    max_files: int,
    num_samples: int,
    segment_length: int,
    seed: int,
    adc_bits: int = 11,
) -> Tuple[List[str], List[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Map MAD-normalized float segments → synthetic adc_bits ADC int16.

    Returns (ids, adc_list, float_orig [N,L], lo [N,1], hi [N,1]).
    lo/hi enable exact inverse mapping for MSE_norm vs WaveSem.
    """
    import torch
    from torch.utils.data import Subset
    from h5_data_process import HDF5SignalDataset

    h5_files = sorted(glob.glob(os.path.join(data_path, "*.h5")))
    if max_files > 0:
        h5_files = h5_files[:max_files]
    dataset = HDF5SignalDataset(h5_files, target_length=segment_length, lazy_load=True)
    total = len(dataset)
    train_size = int(0.9 * total)
    gen = torch.Generator().manual_seed(seed)
    _, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, total - train_size], generator=gen
    )
    if 0 < num_samples < len(val_dataset):
        val_dataset = Subset(val_dataset, list(range(num_samples)))

    floats = np.empty((len(val_dataset), segment_length), dtype=np.float32)
    for i in range(len(val_dataset)):
        floats[i] = val_dataset[i].squeeze(0).numpy()

    lo = floats.min(axis=1, keepdims=True)
    hi = floats.max(axis=1, keepdims=True)
    rng = np.clip(hi - lo, 1e-12, None)
    levels = (1 << adc_bits) - 1
    q = np.round((floats - lo) / rng * levels).astype(np.int32)
    q = np.clip(q, 0, levels).astype(np.int16)

    ids = [f"h5seg_{i:06d}" for i in range(q.shape[0])]
    sigs = [q[i] for i in range(q.shape[0])]
    print(f"[H5→ADC] n={len(sigs)} L={segment_length} adc_bits={adc_bits}")
    return ids, sigs, floats, lo.astype(np.float32), hi.astype(np.float32)


def adc_to_float(adc: np.ndarray, lo: np.ndarray, hi: np.ndarray, adc_bits: int) -> np.ndarray:
    """Inverse of per-segment min-max ADC quantization."""
    levels = float((1 << adc_bits) - 1)
    rng = np.clip(hi - lo, 1e-12, None)
    return (adc.astype(np.float32) / levels) * rng + lo


def eliminate_lsbs(adc: np.ndarray, n_bits: int) -> np.ndarray:
    """Match slow5tools degrade: round each sample to nearest multiple of 2^n_bits."""
    if n_bits <= 0:
        return adc.astype(np.int16)
    step = 1 << n_bits
    x = adc.astype(np.int32)
    # round half-up toward nearest step (same spirit as slow5tools rounding)
    q = (x + (step // 2)) // step * step
    return np.clip(q, np.iinfo(np.int16).min, np.iinfo(np.int16).max).astype(np.int16)


def evaluate_h5_numpy_rd(
    float_ref: np.ndarray,
    adc: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    adc_bits: int,
    bits_list: List[int],
) -> Dict:
    """WaveSem-comparable R-D on held-out floats via LSB elimination (ex-zd lossy core).

    Does NOT call slow5tools ex-zd (synthetic ADC deltas trip ex-zd assertions).
    Lossy distortion of ex-zd is exactly this LSB elimination; CR for authentic
    file sizes comes from the POD5 path.
    """
    rows = []
    # lossless ADC quantization itself (float→adc→float)
    recon0 = adc_to_float(adc, lo, hi, adc_bits)
    m0 = rd_metrics(float_ref, recon0)
    rows.append({
        "method": f"ADC quant ({adc_bits}-bit) only",
        "type": "quantization",
        "source": "numpy_proxy_for_wavesem_mse",
        "bits_eliminate": 0,
        "mse_norm": m0["mse"],
        "snr_norm_db": m0["snr_db"],
        "note": "upper-bound fidelity of H5→ADC mapping before any degrade",
    })
    for b in bits_list:
        deg = eliminate_lsbs(adc, b)
        recon = adc_to_float(deg, lo, hi, adc_bits)
        m = rd_metrics(float_ref, recon)
        # effective remaining bits ≈ adc_bits - b (PromethION native ~11)
        rem = max(adc_bits - b, 1)
        rows.append({
            "method": f"ex-zd lossy core (eliminate {b} LSBs)",
            "type": "lossy",
            "source": "numpy_lsb_elim_match_slow5tools_degrade",
            "bits_eliminate": b,
            "remaining_adc_bits": rem,
            "mse_norm": m["mse"],
            "snr_norm_db": m["snr_db"],
            "note": "CR not reported here; use POD5 slow5tools for authentic CR/throughput",
        })
        print(f"  [H5 numpy -b {b}] MSE_norm={m['mse']:.6f}  SNR={m['snr_db']:.2f}dB")
    return {"results": rows, "adc_bits": adc_bits}


# ═══════════════════════════════════════════════════════════════════════════════
#  slow5tools compress / degrade / decompress
# ═══════════════════════════════════════════════════════════════════════════════

def compress_blow5(
    slow5tools: str,
    inp_slow5: str,
    out_blow5: str,
    sig_compress: str,
    record_compress: str = "zlib",
    threads: int = 8,
) -> float:
    """Return wall-clock seconds for compression."""
    if os.path.exists(out_blow5):
        os.remove(out_blow5)
    cmd = [
        slow5tools, "view", inp_slow5,
        "-o", out_blow5,
        "-c", record_compress,
        "-s", sig_compress,
        "-t", str(threads),
    ]
    dt, _ = run_cmd(cmd)
    return dt


def degrade_blow5(
    slow5tools: str,
    inp: str,
    out_blow5: str,
    bits_eliminate: int,
    sig_compress: str = "ex-zd",
    record_compress: str = "zlib",
    threads: int = 8,
) -> float:
    """slow5tools degrade -b N : eliminate N LSBs (ex-zd lossy)."""
    if os.path.exists(out_blow5):
        os.remove(out_blow5)
    cmd = [
        slow5tools, "degrade", inp,
        "-o", out_blow5,
        "-b", str(bits_eliminate),
        "-c", record_compress,
        "-s", sig_compress,
        "-t", str(threads),
    ]
    dt, _ = run_cmd(cmd)
    return dt


def decompress_to_slow5(
    slow5tools: str, inp_blow5: str, out_slow5: str, threads: int = 8
) -> float:
    if os.path.exists(out_slow5):
        os.remove(out_slow5)
    cmd = [
        slow5tools, "view", inp_blow5,
        "-o", out_slow5,
        "-t", str(threads),
    ]
    dt, _ = run_cmd(cmd)
    return dt


def evaluate_codec_suite(
    slow5tools: str,
    work_dir: str,
    ids: List[str],
    adc_sigs: List[np.ndarray],
    float_ref: Optional[np.ndarray],
    bits_list: List[int],
    threads: int,
    record_compress: str,
    tag: str,
    enable_exzd: bool = True,
    lossy_sig_compress: str = "ex-zd",
) -> Dict:
    """Write base SLOW5, run SVB-zd / ex-zd lossless / degrade@b, report CR/speed/MSE.

    Each codec is isolated: one failure does not abort the suite.
    Set enable_exzd=False for synthetic signals (ex-zd asserts on non-ONT delta stats).
    """
    os.makedirs(work_dir, exist_ok=True)
    base_slow5 = os.path.join(work_dir, f"{tag}_base.slow5")
    meta = write_slow5_from_int16(base_slow5, adc_sigs, ids)
    raw_mb = meta["raw_int16_mb"]
    print(f"[{tag}] wrote base SLOW5: {meta['n_reads']} reads, "
          f"{meta['n_samples']} samples, raw_int16={raw_mb:.2f} MB, "
          f"file={meta['slow5_mb']:.2f} MB")

    orig_map = {i: s for i, s in zip(ids, adc_sigs)}
    results = []
    failures = []

    def add_result(name: str, kind: str, blow5: str, enc_s: float, bits_elim=None):
        cr = raw_mb / max(file_mb(blow5), 1e-12)
        dec_slow5 = blow5 + ".decoded.slow5"
        dec_s = decompress_to_slow5(slow5tools, blow5, dec_slow5, threads=threads)
        recon_map = read_all_signals(dec_slow5)

        adc_orig, adc_rec = [], []
        for rid in ids:
            if rid not in recon_map:
                continue
            o, r = orig_map[rid], recon_map[rid]
            n = min(len(o), len(r))
            adc_orig.append(o[:n].astype(np.float32))
            adc_rec.append(r[:n].astype(np.float32))
        adc_o = np.concatenate(adc_orig) if adc_orig else np.zeros(1)
        adc_r = np.concatenate(adc_rec) if adc_rec else np.zeros(1)
        m_adc = rd_metrics(adc_o[None, :], adc_r[None, :])

        row = {
            "method": name,
            "type": kind,
            "source": "measured_slow5tools",
            "bits_eliminate": bits_elim,
            "compressed_mb": file_mb(blow5),
            "cr_vs_int16": float(cr),
            "encode_s": float(enc_s),
            "decode_s": float(dec_s),
            "encode_mb_s": float(raw_mb / max(enc_s, 1e-9)),
            "decode_mb_s": float(raw_mb / max(dec_s, 1e-9)),
            "mse_adc": m_adc["mse"],
            "mae_adc": m_adc["mae"],
            "snr_adc_db": m_adc["snr_db"],
            "n_reads_matched": len(adc_orig),
        }
        results.append(row)
        print(
            f"  [{name}] CR={row['cr_vs_int16']:.2f}×  "
            f"enc={row['encode_mb_s']:.1f} MB/s  dec={row['decode_mb_s']:.1f} MB/s  "
            f"MSE_adc={row['mse_adc']:.4g}"
        )
        return row

    def try_codec(label: str, fn):
        try:
            fn()
        except Exception as e:
            msg = f"{label}: {e}"
            print(f"  [SKIP/FAIL] {msg}")
            failures.append({"method": label, "error": str(e)[:500]})

    def do_svbzd():
        out = os.path.join(work_dir, f"{tag}_svbzd.blow5")
        enc = compress_blow5(
            slow5tools, base_slow5, out, sig_compress="svb-zd",
            record_compress=record_compress, threads=threads,
        )
        add_result("SLOW5 (SVB-zd)", "lossless", out, enc)

    def do_exzd_lossless():
        out = os.path.join(work_dir, f"{tag}_exzd_lossless.blow5")
        enc = compress_blow5(
            slow5tools, base_slow5, out, sig_compress="ex-zd",
            record_compress=record_compress, threads=threads,
        )
        add_result("ex-zd (lossless)", "lossless", out, enc)

    def do_lossy(b: int, sig_c: str):
        out = os.path.join(work_dir, f"{tag}_lossy_b{b}_{sig_c}.blow5")
        enc = degrade_blow5(
            slow5tools, base_slow5, out, bits_eliminate=b,
            sig_compress=sig_c, record_compress=record_compress, threads=threads,
        )
        add_result(f"ex-zd (lossy, -b {b}, -s {sig_c})", "lossy", out, enc, bits_elim=b)

    try_codec("SLOW5 (SVB-zd)", do_svbzd)

    if enable_exzd:
        try_codec("ex-zd (lossless)", do_exzd_lossless)
        for b in bits_list:
            # Prefer authentic ex-zd backend; fall back to svb-zd if ex-zd asserts
            def _lossy(b=b):
                try:
                    do_lossy(b, lossy_sig_compress)
                except Exception as e1:
                    if lossy_sig_compress != "svb-zd":
                        print(f"  [retry] -b {b} with -s svb-zd after: {e1}")
                        do_lossy(b, "svb-zd")
                    else:
                        raise
            try_codec(f"ex-zd (lossy, -b {b})", _lossy)
    else:
        print(f"  [{tag}] enable_exzd=False — skipping slow5tools ex-zd "
              f"(use POD5 for CR; H5 numpy R-D for WaveSem MSE)")

    return {"meta": meta, "results": results, "failures": failures}


# ═══════════════════════════════════════════════════════════════════════════════
#  Optional WaveSem working point
# ═══════════════════════════════════════════════════════════════════════════════

def wavesem_point(checkpoint: str, float_sigs: np.ndarray, codebook_bits: float = 9.0) -> Dict:
    """Reuse E1-lite's WaveSem operating-point helper (same model + MSE scale)."""
    from e1lite_bit_truncation import wavesem_operating_point

    pt = wavesem_operating_point(
        float_sigs, checkpoint, codebook_bits, batch_size=64, device_str="cuda"
    )
    if not pt:
        raise RuntimeError("WaveSem operating point failed; see traceback above.")
    return {
        "method": "WaveSem (ours)",
        "type": "lossy-neural",
        "source": "measured",
        "mse_norm": pt["mse"],
        "mse": pt["mse"],
        "bitrate_bits_per_sample": pt["bitrate_bits_per_sample"],
        "cr_vs_int16": pt["cr_vs_int16"],
        "tokens_per_segment": pt["tokens_per_segment"],
        "codebook_bits_per_token": pt["codebook_bits_per_token"],
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def _save_report(path: str, report: Dict):
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[checkpoint] wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slow5tools", default=None, help="Path to slow5tools binary")
    ap.add_argument("--pod5_path", default="", help="Optional real POD5 for authentic CR/throughput")
    ap.add_argument("--pod5_max_reads", type=int, default=500)
    ap.add_argument("--pod5_max_samples", type=int, default=0, help="0 = keep full reads")
    ap.add_argument("--data_path", default="", help="H5 segments dir (WaveSem held-out)")
    ap.add_argument("--max_files", type=int, default=2)
    ap.add_argument("--num_samples", type=int, default=2000)
    ap.add_argument("--segment_length", type=int, default=10240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adc_bits", type=int, default=11, help="Synthetic ADC bit-depth for H5 path")
    ap.add_argument("--bits", default="1,2,3,4", help="LSB bits to eliminate for degrade")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--record_compress", default="zlib", choices=["zlib", "zstd", "none"])
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--keep_workdir", action="store_true")
    ap.add_argument("--with_wavesem", action="store_true")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--wavesem_codebook_bits", type=float, default=9.0)
    ap.add_argument(
        "--h5_run_slow5tools",
        action="store_true",
        help="Also run slow5tools on synthetic H5 ADC (ex-zd often fails; off by default)",
    )
    args = ap.parse_args()

    slow5tools = which_slow5tools(args.slow5tools)
    ver_s, ver_out = run_cmd([slow5tools, "--version"])
    print(f"[slow5tools] {slow5tools}\n{ver_out.strip()}")

    bits_list = [int(x) for x in args.bits.split(",") if x.strip()]
    os.makedirs(args.output_dir, exist_ok=True)
    out_json = os.path.join(args.output_dir, "e1_real_exzd.json")
    work_root = tempfile.mkdtemp(prefix="e1_real_exzd_", dir=args.output_dir)

    report = {
        "experiment": "E1 real ex-zd / SLOW5 (slow5tools measured)",
        "slow5tools": slow5tools,
        "slow5tools_version": ver_out.strip(),
        "record_compress": args.record_compress,
        "bits_eliminate": bits_list,
        "protocol_note": (
            "POD5 path = authentic CR/throughput/MSE_adc via slow5tools. "
            "H5 path = numpy LSB-elim R-D in WaveSem float space (ex-zd file codec "
            "rejects synthetic ADC deltas)."
        ),
        "pod5": None,
        "h5_heldout": None,
        "wavesem": None,
    }

    try:
        if args.pod5_path:
            ids, sigs = load_pod5_signals(
                args.pod5_path, args.pod5_max_reads, args.pod5_max_samples
            )
            report["pod5"] = evaluate_codec_suite(
                slow5tools, os.path.join(work_root, "pod5"),
                ids, sigs, float_ref=None, bits_list=bits_list,
                threads=args.threads, record_compress=args.record_compress, tag="pod5",
                enable_exzd=True,
            )
            report["pod5"]["pod5_path"] = args.pod5_path
            _save_report(out_json, report)

        float_ref = None
        if args.data_path:
            ids, sigs, float_ref, lo, hi = load_h5_val_as_adc(
                args.data_path, args.max_files, args.num_samples,
                args.segment_length, args.seed, adc_bits=args.adc_bits,
            )
            adc_arr = np.stack(sigs, axis=0)
            print("\n[H5] numpy LSB-elim R-D (WaveSem-comparable MSE_norm) ...")
            h5_block = evaluate_h5_numpy_rd(
                float_ref, adc_arr, lo, hi, args.adc_bits, bits_list
            )
            h5_block["data_path"] = args.data_path
            h5_block["adc_bits"] = args.adc_bits

            if args.h5_run_slow5tools:
                print("\n[H5] optional slow5tools (ex-zd may fail on synthetic ADC) ...")
                h5_block["slow5tools"] = evaluate_codec_suite(
                    slow5tools, os.path.join(work_root, "h5"),
                    ids, sigs, float_ref=None, bits_list=bits_list,
                    threads=args.threads, record_compress=args.record_compress,
                    tag="h5", enable_exzd=True, lossy_sig_compress="svb-zd",
                )
            report["h5_heldout"] = h5_block
            _save_report(out_json, report)

        if args.with_wavesem:
            if float_ref is None:
                raise ValueError("--with_wavesem requires --data_path (H5 held-out)")
            if not args.checkpoint:
                raise ValueError("--with_wavesem requires --checkpoint")
            ws = wavesem_point(args.checkpoint, float_ref, args.wavesem_codebook_bits)
            report["wavesem"] = ws
            print(f"[WaveSem] MSE_norm={ws.get('mse_norm') or ws.get('mse')}  "
                  f"CR={ws.get('cr_vs_int16'):.2f}×")
            _save_report(out_json, report)

    finally:
        if not args.keep_workdir:
            shutil.rmtree(work_root, ignore_errors=True)
        else:
            print(f"[workdir kept] {work_root}")
        _save_report(out_json, report)

    print(f"\nWrote {out_json}")

    print("\n===== SUMMARY (fill Table / rebuttal) =====")
    if report.get("pod5"):
        print("\n-- pod5 (authoritative CR / throughput / MSE_adc) --")
        print(f"{'Method':48s} {'Type':10s} {'CR':>8s} {'EncMB/s':>10s} {'DecMB/s':>10s} {'MSE_adc':>12s}")
        for r in report["pod5"].get("results", []):
            print(
                f"{r['method']:48s} {r['type']:10s} {r['cr_vs_int16']:8.2f} "
                f"{r['encode_mb_s']:10.1f} {r['decode_mb_s']:10.1f} "
                f"{r['mse_adc']:12.4g}"
            )
        if report["pod5"].get("failures"):
            print("failures:", report["pod5"]["failures"])
    if report.get("h5_heldout"):
        print("\n-- h5 held-out (MSE_norm vs WaveSem scale) --")
        for r in report["h5_heldout"].get("results", []):
            print(
                f"  {r['method']:40s} MSE_norm={r.get('mse_norm', float('nan')):.6f}  "
                f"SNR={r.get('snr_norm_db', float('nan')):.2f}dB"
            )
    if report.get("wavesem"):
        w = report["wavesem"]
        print(f"\nWaveSem: CR={w.get('cr_vs_int16'):.2f}×  "
              f"MSE_norm={w.get('mse_norm', w.get('mse'))}")


if __name__ == "__main__":
    main()
