#!/usr/bin/env python
"""
e2_recon_basecall.py  (Experiment E2)
=====================================
"重建信号 -> 现成 Bonito basecaller" 实验，回应 Reviewer 2 Q4 与 Reviewer 3
(basecalling SOTA)：
  "Have the authors evaluated basecalling by reconstructing and running an
   existing Bonito model on the reconstructed signal? This would help separate
   compression fidelity from the capacity of a newly trained token-based decoder."

管线:
  1. 载入 held-out 原始信号片段。
  2. 用 WaveSem forward() 重建信号 (可选再加入 E1-lite 的 bit-truncation 重建做对比)。
  3. 把 原始 / 重建 信号分别写成 pod5 (每片段 = 1 read)。
  4. 调用现成 `bonito basecaller <model> <pod5_dir>` (子进程, 用含 bonito 的 conda 环境)。
  5. 解析 fastq, 计算 **无参考** 的 basecall 一致性:
       identity(orig_basecall, recon_basecall) = 1 - edit_distance / len
     衡量「压缩本身」对 basecall 造成的漂移, 与「新训 token decoder 的能力」解耦。
     若提供 --reference, 额外可对齐 (需 minimap2, 缺省跳过)。

设计要点 (鲁棒/可 CPU smoke):
  - pod5 写入与信号重建在 CPU 上即可跑通; 用 --skip_basecall 做 smoke。
  - bonito 不在当前 env, 通过 --bonito_python 指定含 bonito 的解释器 (默认 ont3.10)。
  - 本机未预下载 basecalling 模型权重; --bonito_model 指定模型名, 首次需
    `bonito download --models <name>` 或提供本地模型目录。缺失时脚本明确报错而非静默。
  - 编辑距离优先用 edlib/Levenshtein, 缺失时回退 numpy DP。

用法:
  # CPU smoke (只重建+写 pod5, 不跑 bonito):
  python e2_recon_basecall.py --data_path raw_data/temp_signal_segments_10240 \
      --max_files 2 --num_samples 8 --skip_basecall \
      --checkpoint outputs/wave_vqmodel/checkpoints/best_model.pth \
      --output_dir outputs/e2_recon_basecall

  # GPU 全流程:
  python e2_recon_basecall.py --data_path ... --num_samples 2000 \
      --checkpoint outputs/wave_vqmodel/checkpoints/best_model.pth \
      --bonito_python python3 \
      --bonito_model dna_r10.4.1_e8.2_400bps_hac@v4.2.0 \
      --output_dir outputs/e2_recon_basecall
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import subprocess
import sys
import time
import uuid
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
#  Data loading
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


# ═══════════════════════════════════════════════════════════════════════════════
#  WaveSem reconstruction
# ═══════════════════════════════════════════════════════════════════════════════

def wavesem_reconstruct(signals, checkpoint, batch_size, device_str) -> np.ndarray:
    import torch
    from wave_vqmodel import WaveletMambaDualStreamVQVAE

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    model = WaveletMambaDualStreamVQVAE(
        input_dim=1, hidden_dim=256, cnn_compression_ratio=4, wavelet="db4", learnable=True
    ).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    recon = np.empty_like(signals)
    with torch.no_grad():
        for i in range(0, len(signals), batch_size):
            xb = torch.from_numpy(signals[i:i + batch_size]).unsqueeze(1).to(device)
            out = model(xb)[0]
            recon[i:i + batch_size] = out.squeeze(1).cpu().numpy()
    print(f"[WaveSem] reconstructed {len(signals)} segments on {device.type} "
          f"(MSE={np.mean((signals-recon)**2):.6f})")
    return recon


# ═══════════════════════════════════════════════════════════════════════════════
#  pod5 writing
# ═══════════════════════════════════════════════════════════════════════════════

def write_pod5(signals: np.ndarray, path: str, read_ids: List[str], sample_rate: int = 5000):
    """把每个信号片段写成 pod5 里的一个 read (int16 raw + 单位 calibration)。

    归一化信号被线性映射到 int16 范围; calibration/内部归一化由 bonito 处理,
    因此绝对 pA 不重要。read_id 复用给 orig/recon 两个 pod5, 便于按 id 配对。
    """
    import pod5
    from pod5 import Writer, Read, Calibration, Pore, EndReason, EndReasonEnum, RunInfo

    now = datetime.datetime.now(datetime.timezone.utc)
    run_info = RunInfo(
        acquisition_id="wavesem-e2",
        acquisition_start_time=now,
        adc_max=32767, adc_min=-32768,
        context_tags={}, experiment_name="wavesem_e2",
        flow_cell_id="FC", flow_cell_product_code="FLO-PRO114M",
        protocol_name="wavesem", protocol_run_id="run", protocol_start_time=now,
        sample_id="sample", sample_rate=sample_rate,
        sequencing_kit="SQK-LSK114", sequencer_position="X",
        sequencer_position_type="promethion", software="wavesem-e2",
        system_name="sys", system_type="pc", tracking_id={},
    )
    pore = Pore(channel=1, well=1, pore_type="not_set")
    calib = Calibration(offset=0.0, scale=1.0)
    end_reason = EndReason(reason=EndReasonEnum.SIGNAL_POSITIVE, forced=False)

    # 归一化 float -> int16
    x = signals.astype(np.float64)
    scale = 2000.0  # 让 MAD 归一化信号 (~[-6,6]) 落在 int16 内且保留精度
    q = np.clip(np.round(x * scale), -32768, 32767).astype(np.int16)

    with Writer(path) as w:
        for i in range(len(signals)):
            read = Read(
                read_id=uuid.UUID(read_ids[i]),
                pore=pore, calibration=calib,
                read_number=i, start_sample=0, median_before=0.0,
                end_reason=end_reason, run_info=run_info,
                signal=q[i],
            )
            w.add_read(read)
    print(f"[pod5] wrote {len(signals)} reads -> {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Bonito basecalling (subprocess)
# ═══════════════════════════════════════════════════════════════════════════════

def run_bonito(bonito_python: str, model: str, pod5_dir: str, out_fastq: str,
               extra_args: str = "") -> bool:
    """调用 `python -m bonito basecaller <model> <pod5_dir> > out.fastq`。返回是否成功。"""
    cmd = f'"{bonito_python}" -m bonito basecaller {extra_args} "{model}" "{pod5_dir}"'
    print(f"[bonito] {cmd}  > {out_fastq}")
    try:
        with open(out_fastq, "w") as fo:
            proc = subprocess.run(cmd, shell=True, stdout=fo,
                                  stderr=subprocess.PIPE, text=True, timeout=7200)
        if proc.returncode != 0:
            print(f"[bonito] FAILED (rc={proc.returncode}). stderr tail:\n"
                  + "\n".join(proc.stderr.strip().splitlines()[-15:]))
            return False
        return True
    except Exception as e:
        print(f"[bonito] exception: {e}")
        return False


def parse_fastq(path: str) -> Dict[str, str]:
    """fastq/sam -> {read_id: sequence}. 支持 fastq 与 sam (bonito 有时输出 sam)。"""
    seqs: Dict[str, str] = {}
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return seqs
    with open(path) as f:
        head = f.read(1)
        f.seek(0)
        if head == "@":
            # 可能是 fastq 或 sam; 用逐行判定
            lines = f.readlines()
        else:
            lines = f.readlines()
    # try fastq
    i = 0
    is_sam = any(l.startswith("@HD") or l.startswith("@SQ") or l.startswith("@PG") for l in lines[:5])
    if is_sam:
        for l in lines:
            if l.startswith("@"):
                continue
            parts = l.rstrip("\n").split("\t")
            if len(parts) >= 10 and parts[9] != "*":
                seqs[parts[0]] = parts[9]
    else:
        while i + 3 < len(lines) + 1 and i + 1 <= len(lines) - 1:
            if not lines[i].startswith("@"):
                i += 1
                continue
            rid = lines[i][1:].strip().split()[0]
            seq = lines[i + 1].strip()
            seqs[rid] = seq
            i += 4
    return seqs


# ═══════════════════════════════════════════════════════════════════════════════
#  Edit distance / identity
# ═══════════════════════════════════════════════════════════════════════════════

def _edit_distance(a: str, b: str) -> int:
    try:
        import edlib
        return edlib.align(a, b, task="distance")["editDistance"]
    except Exception:
        pass
    try:
        import Levenshtein
        return Levenshtein.distance(a, b)
    except Exception:
        pass
    # numpy DP fallback (row-wise), O(len(a)*len(b))
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = np.arange(lb + 1, dtype=np.int32)
    a_arr = np.frombuffer(a.encode(), dtype=np.uint8)
    b_arr = np.frombuffer(b.encode(), dtype=np.uint8)
    for i in range(1, la + 1):
        cur = np.empty(lb + 1, dtype=np.int32)
        cur[0] = i
        cost = (b_arr != a_arr[i - 1]).astype(np.int32)
        for j in range(1, lb + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost[j - 1])
        prev = cur
    return int(prev[lb])


def pairwise_identity(orig: Dict[str, str], recon: Dict[str, str]) -> Dict:
    ids = [k for k in orig if k in recon]
    idents, dists, olens = [], [], []
    for k in ids:
        a, b = orig[k], recon[k]
        d = _edit_distance(a, b)
        denom = max(len(a), len(b), 1)
        idents.append(1.0 - d / denom)
        dists.append(d)
        olens.append(len(a))
    if not idents:
        return {"n_paired": 0}
    return {
        "n_paired": len(ids),
        "mean_identity": float(np.mean(idents)),
        "median_identity": float(np.median(idents)),
        "mean_edit_distance": float(np.mean(dists)),
        "mean_orig_len": float(np.mean(olens)),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="E2: reconstruct -> off-the-shelf Bonito basecalling")
    ap.add_argument("--data_path", type=str, required=True)
    ap.add_argument("--max_files", type=int, default=2)
    ap.add_argument("--num_samples", type=int, default=2000)
    ap.add_argument("--segment_length", type=int, default=10240)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--checkpoint", type=str, default="outputs/wave_vqmodel/checkpoints/best_model.pth")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--sample_rate", type=int, default=5000)
    # bonito
    ap.add_argument("--bonito_python", type=str,
                    default="python3")
    ap.add_argument("--bonito_model", type=str, default="dna_r10.4.1_e8.2_400bps_hac@v4.2.0")
    ap.add_argument("--bonito_extra", type=str, default="")
    ap.add_argument("--skip_basecall", action="store_true", help="只重建+写 pod5 (CPU smoke)")
    ap.add_argument("--output_dir", type=str, default="outputs/e2_recon_basecall")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\n{'#'*70}\n  E2: reconstruct -> off-the-shelf Bonito basecalling\n{'#'*70}")

    # 1. load
    signals = load_val_signals(args.data_path, args.max_files, args.num_samples,
                               args.segment_length, args.seed)
    # 2. reconstruct
    recon = wavesem_reconstruct(signals, args.checkpoint, args.batch_size, args.device)

    # 3. write pod5 (shared read_ids for pairing)
    read_ids = [str(uuid.uuid4()) for _ in range(len(signals))]
    orig_dir = os.path.join(args.output_dir, "pod5_orig")
    recon_dir = os.path.join(args.output_dir, "pod5_recon")
    os.makedirs(orig_dir, exist_ok=True)
    os.makedirs(recon_dir, exist_ok=True)
    write_pod5(signals, os.path.join(orig_dir, "reads.pod5"), read_ids, args.sample_rate)
    write_pod5(recon, os.path.join(recon_dir, "reads.pod5"), read_ids, args.sample_rate)

    result = {
        "experiment": "E2 reconstruct -> off-the-shelf Bonito",
        "num_samples": int(len(signals)),
        "recon_mse": float(np.mean((signals - recon) ** 2)),
        "bonito_model": args.bonito_model,
    }

    if args.skip_basecall:
        print("\n[skip_basecall] CPU smoke done: reconstruction + pod5 write OK.")
        # 校验 pod5 可读
        try:
            import pod5
            with pod5.Reader(os.path.join(recon_dir, "reads.pod5")) as r:
                n = sum(1 for _ in r.reads())
            print(f"[verify] recon pod5 readable, {n} reads.")
            result["pod5_verify_reads"] = n
        except Exception as e:
            print(f"[verify] pod5 read failed: {e}")
        with open(os.path.join(args.output_dir, "e2_results.json"), "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print("✅ E2 smoke complete.")
        return

    # 4. basecall both
    fq_orig = os.path.join(args.output_dir, "orig.fastq")
    fq_recon = os.path.join(args.output_dir, "recon.fastq")
    ok_o = run_bonito(args.bonito_python, args.bonito_model, orig_dir, fq_orig, args.bonito_extra)
    ok_r = run_bonito(args.bonito_python, args.bonito_model, recon_dir, fq_recon, args.bonito_extra)

    if ok_o and ok_r:
        seq_o = parse_fastq(fq_orig)
        seq_r = parse_fastq(fq_recon)
        print(f"[parse] orig={len(seq_o)} reads, recon={len(seq_r)} reads")
        # 5. reference-free basecall preservation
        result["basecall_preservation"] = pairwise_identity(seq_o, seq_r)
        print(f"[identity] orig-vs-recon basecall: {result['basecall_preservation']}")
    else:
        result["basecall_error"] = ("bonito failed; check --bonito_model is downloaded "
                                    "(bonito download --models <name>) and --bonito_python is correct")
        print("[warn] bonito failed; recorded error in results.")

    with open(os.path.join(args.output_dir, "e2_results.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[Saved] {os.path.join(args.output_dir, 'e2_results.json')}")
    print("✅ E2 complete!")


if __name__ == "__main__":
    main()
