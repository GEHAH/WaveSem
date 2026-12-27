#!/usr/bin/env python
"""
e9_persite_methylation.py  (Experiment E9 —— per-CpG-site 甲基化, 回应 R2.Q5 / R3.Q1)
====================================================================================
把 segment 级 5mC 探针升级为 **per-CpG-site** 评测, 直接回应 Reviewer3/2:
"report per-site methylation metrics (not segment-averaged) and clarify the
alignment protocol used for the DeepMod2 comparison."

数据 (已在 methylation_data/ont_benchmark/):
  - movebam/*_sup_v5.2r1.bam : Dorado sup basecall + **move table(mv)** + 已比对到 NC_000913.3(+MD)
  - pod5/*.pod5              : 原始信号
  Ground truth(构造真值, 该 ONT benchmark 标准): DM_MSssI = 所有 CpG 甲基化(+); DM = 无甲基化(−)。

协议 (= DeepMod2 式对齐协议):
  1. movebam: 每条 read 用 MD 重建参考、定位 CpG(参考上 C-G 二核苷酸)。
  2. mv tag(stride + moves)+ ts 把该 CpG 的 C 碱基映射到原始信号采样点(正/反链分别处理)。
  3. 从 pod5 取以该采样点为中心、长度 L=10240 的窗口(整条 read 先 MAD 归一化)。
  4. 冻结 WaveSem 5mC 探针(E3 训好的 detector)→ 逐 (read, site) 甲基化概率。
  5. 按参考 CpG 坐标聚合(covering reads 取均值)→ **per-site** 甲基化水平。
  6. 指标: DM_MSssI vs DM 在**相同 CpG 位点**上的 per-site AUROC/ACC/F1 + 位点级甲基化率分布。

用法 (env-3.10, GPU):
  python e9_persite_methylation.py \
    --pos_movebam methylation_data/ont_benchmark/movebam/Ecoli_DM_MSssI_5kHz_sup_v5.2r1.bam \
    --pos_pod5    methylation_data/ont_benchmark/pod5/Ecoli_DM_MSssI_5kHz.pod5 \
    --neg_movebam methylation_data/ont_benchmark/movebam/Ecoli_DM_5kHz_sup_v5.2r1.bam \
    --neg_pod5    methylation_data/ont_benchmark/pod5/Ecoli_DM_5kHz.pod5 \
    --pretrain_ckpt outputs/wave_vqmodel/checkpoints/best_model.pth \
    --detector_ckpt outputs/methylation_5mC_comparison/wavesem/best_model.pth \
    --limit_reads 300 --out_dir outputs/e9_persite_methylation
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import warnings
warnings.filterwarnings("ignore")

WINDOW_LEN = 10240


def mad_normalize(sig: np.ndarray) -> np.ndarray:
    """必须与 prepare_ecoli_benchmark.py 训练数据完全一致 (含 1.4826 因子,
    使 MAD 与标准差同尺度)。漏掉该因子会把幅度整体放大 ~48%, 对冻结探针构成
    严重分布偏移。"""
    med = np.median(sig)
    mad = np.median(np.abs(sig - med))
    mad = max(mad * 1.4826, 1e-6)
    return (sig - med) / mad


def base_to_signal_map(mv, ts: int) -> np.ndarray:
    """mv=[stride, m1, m2, ...] (0/1 moves) + ts(trim) -> 每个碱基(测序顺序)的信号采样起点。"""
    mv = np.asarray(mv, dtype=np.int64)
    stride = int(mv[0])
    moves = mv[1:]
    move_idx = np.nonzero(moves == 1)[0]      # 第 k 个碱基对应的 move 步
    return ts + move_idx * stride             # [n_bases] 信号采样起点


def collect_sites_from_bam(bam_path: str, limit_reads: int, min_mapq: int = 20,
                           site_subsample: int = 150, max_windows_total: int = 300000,
                           ) -> Dict[str, List[Tuple[int, int]]]:
    """返回 {read_id: [(ref_pos_of_CpG_C, signal_center_sample), ...]}。

    site_subsample: 只保留 ref_pos % site_subsample == 0 的 CpG 位点。**确定性**下采样,
        因此同一位点在不同 read、不同条件(DM_MSssI/DM)之间一致 -> per-site 聚合与
        pos/neg 位点配对仍然成立。全基因组均匀采样, 无偏。
    max_windows_total: 窗口总数硬上限 (防止 34M 级爆炸)。
    """
    import pysam
    out: Dict[str, List[Tuple[int, int]]] = {}
    f = pysam.AlignmentFile(bam_path, "rb", check_sq=False)
    n = 0
    n_win = 0
    for r in f.fetch(until_eof=True):
        if r.is_unmapped or r.mapping_quality < min_mapq:
            continue
        tags = dict(r.tags)
        if "mv" not in tags or "ts" not in tags:
            continue
        try:
            b2s = base_to_signal_map(tags["mv"], int(tags["ts"]))
        except Exception:
            continue
        seq = r.query_sequence
        if seq is None:
            continue
        Lseq = len(seq)
        rev = r.is_reverse
        # 参考碱基 (forward 参考方向) 与 query 索引
        ref_at: Dict[int, str] = {}
        q_at: Dict[int, int] = {}
        for qpos, rpos, refbase in r.get_aligned_pairs(with_seq=True, matches_only=True):
            if refbase is None:
                continue
            ref_at[rpos] = refbase.upper()
            q_at[rpos] = qpos
        sites: List[Tuple[int, int]] = []
        for rpos in ref_at:
            if site_subsample > 1 and (rpos % site_subsample) != 0:
                continue                       # 确定性位点下采样 (跨 read/条件一致)
            if ref_at.get(rpos) == "C" and ref_at.get(rpos + 1) == "G" and rpos in q_at:
                qpos = q_at[rpos]
                # 测序顺序索引 (反链: 存储 SEQ 是 revcomp, move 表按测序顺序)
                seq_order = (Lseq - 1 - qpos) if rev else qpos
                if 0 <= seq_order < len(b2s):
                    sites.append((rpos, int(b2s[seq_order])))
        if sites:
            out[str(r.query_name)] = sites
            n += 1
            n_win += len(sites)
        if 0 < limit_reads <= n:
            break
        if 0 < max_windows_total <= n_win:
            print(f"[BAM] hit max_windows_total={max_windows_total}, stop scanning")
            break
    print(f"[BAM] {os.path.basename(bam_path)}: collected {n} reads, "
          f"{n_win} CpG windows (site_subsample={site_subsample})")
    return out


def load_detector(pretrain_ckpt: str, detector_ckpt: str, device, model: str = "wavesem"):
    """用项目里 shape-robust 的 load_checkpoint 载入 (裸 strict=False 会静默丢弃
    `_codebook.initted` 等 buffer, 导致 RVQ 走 kmeans 重初始化 -> 探针失效)。

    model: wavesem | random_frozen | cnnae | soundstream ... —— 让同一条 per-site
    管线也能跑批次效应对照 (random_frozen), 否则 per-site 数字没有对照可比。
    """
    import run_5mC_baseline_comparison as B
    from run_5mC_baseline_comparison import load_checkpoint

    builders = {
        "wavesem": lambda: B.build_wavesem_detector(pretrain_ckpt, str(device)),
        "wavesem_texture": lambda: B.build_wavesem_texture_detector(pretrain_ckpt, str(device)),
        "wavesem_dual": lambda: B.build_wavesem_dual_detector(pretrain_ckpt, str(device)),
        "cnnae": lambda: B.build_cnnae_detector(pretrain_ckpt, str(device)),
        "odwt": lambda: B.build_odwt_detector(pretrain_ckpt, str(device)),
        "svqvae": lambda: B.build_svqvae_detector(pretrain_ckpt, str(device)),
        "rvqvae": lambda: B.build_rvqvae_detector(pretrain_ckpt, str(device)),
        "soundstream": lambda: B.build_soundstream_detector(pretrain_ckpt, str(device)),
        "random_frozen": lambda: B.build_random_frozen_detector(str(device)),
    }
    if model not in builders:
        raise ValueError(f"unknown --model {model}; 可选: {sorted(builders)}")
    print(f"[detector] model={model}")
    det = builders[model]()
    det = load_checkpoint(det, detector_ckpt, str(device))
    det.eval()

    # 自检: 所有 RVQ codebook 必须已 initted, 否则前向会触发 kmeans 重初始化
    bad = [n for n, b in det.named_buffers()
           if n.endswith("initted") and not bool(b.reshape(-1)[0].item())]
    if bad:
        print(f"[WARN] {len(bad)} codebook(s) NOT initted -> 会走 kmeans 重初始化! e.g. {bad[:3]}")
    else:
        print("[check] all RVQ codebooks initted=True (探针 codebook 正确加载)")
    return det


def score_condition(movebam: str, pod5_path: str, det, device, limit_reads: int,
                    batch_size: int = 64, site_subsample: int = 150,
                    max_windows_total: int = 300000) -> Dict[int, List[float]]:
    """返回 {ref_pos: [prob, prob, ...]} 该条件下每个 CpG 位点的逐 read 甲基化概率。"""
    import torch
    import pod5

    sites_by_read = collect_sites_from_bam(movebam, limit_reads,
                                           site_subsample=site_subsample,
                                           max_windows_total=max_windows_total)
    read_ids = list(sites_by_read.keys())
    n_total_win = sum(len(v) for v in sites_by_read.values())

    persite: Dict[int, List[float]] = defaultdict(list)
    buf_win: List[np.ndarray] = []
    buf_pos: List[int] = []
    done = [0]

    def flush():
        if not buf_win:
            return
        xb = torch.from_numpy(np.stack(buf_win)).float().unsqueeze(1).to(device)  # [B,1,L]
        with torch.no_grad():
            logits = det(xb)
            prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        for p, rp in zip(prob, buf_pos):
            persite[rp].append(float(p))
        if done[0] == 0:
            # 幅度自检: 训练分段 (prepare_ecoli_benchmark MAD) 的 per-seg std ≈ 0.78。
            # 明显偏离说明归一化与训练不一致 -> 冻结探针会失效。
            s = float(np.std(np.stack(buf_win), axis=1).mean())
            flag = "OK" if 0.6 < s < 1.0 else "!! 与训练分布 (~0.78) 不符"
            print(f"  [scale-check] per-window std = {s:.3f}  [{flag}]", flush=True)
        done[0] += len(buf_win)
        if done[0] % (batch_size * 200) < batch_size:
            print(f"  [progress] {done[0]}/{n_total_win} windows "
                  f"({100.0*done[0]/max(1,n_total_win):.1f}%)", flush=True)
        buf_win.clear(); buf_pos.clear()

    reader = pod5.Reader(pod5_path)
    half = WINDOW_LEN // 2
    got = 0
    for rec in reader.reads(selection=read_ids, missing_ok=True):
        rid = str(rec.read_id)
        sites = sites_by_read.get(rid)
        if not sites:
            continue
        sig = mad_normalize(rec.signal.astype(np.float32))
        Lsig = len(sig)
        for rpos, center in sites:
            s = center - half
            e = s + WINDOW_LEN
            if s < 0:
                s, e = 0, WINDOW_LEN
            if e > Lsig:
                e, s = Lsig, max(0, Lsig - WINDOW_LEN)
            win = sig[s:e]
            if len(win) < WINDOW_LEN:
                win = np.pad(win, (0, WINDOW_LEN - len(win)), mode="edge")
            buf_win.append(win)
            buf_pos.append(rpos)
            if len(buf_win) >= batch_size:
                flush()
        got += 1
    flush()
    print(f"[score] {os.path.basename(movebam)}: scored {got} reads, "
          f"{len(persite)} distinct CpG sites")
    return persite


def per_site_means(persite: Dict[int, List[float]], min_cov: int
                   ) -> Dict[int, float]:
    return {rp: float(np.mean(ps)) for rp, ps in persite.items() if len(ps) >= min_cov}


def flatten_persite(d: Dict[int, List[float]]):
    """{site: [p,...]} -> (site_array, prob_array) 逐 (read,site) 明细。"""
    sites, probs = [], []
    for rp, ps in d.items():
        sites.extend([rp] * len(ps))
        probs.extend(ps)
    return np.asarray(sites, dtype=np.int64), np.asarray(probs, dtype=np.float32)


def read_level_metrics(pos, neg) -> Dict:
    """**不做聚合**的逐 (read, site) 指标 —— 与 DeepMod2 的 per-read modified-base
    call 可比, 是最保守也最站得住脚的主指标。"""
    _, pp = flatten_persite(pos)
    _, np_ = flatten_persite(neg)
    y = np.concatenate([np.ones(len(pp)), np.zeros(len(np_))])
    s = np.concatenate([pp, np_])
    out = {"n_read_site_pairs": int(len(y)),
           "read_level_pos_mean": float(pp.mean()), "read_level_neg_mean": float(np_.mean())}
    try:
        from sklearn.metrics import (roc_auc_score, average_precision_score,
                                     f1_score, accuracy_score)
        pred = (s >= 0.5).astype(int)
        out.update({
            "read_level_auroc": float(roc_auc_score(y, s)),
            "read_level_auprc": float(average_precision_score(y, s)),
            "read_level_f1@0.5": float(f1_score(y, pred)),
            "read_level_acc@0.5": float(accuracy_score(y, pred)),
        })
    except Exception as e:
        print(f"[sklearn] {e}")
    return out


def coverage_sweep(pos, neg, ks=(1, 3, 5, 10, 20, 50), seed: int = 0) -> Dict:
    """per-site AUROC 随每位点使用 read 数 k 的变化。说明聚合后的高分来自
    read 级性能 + 覆盖度平均, 而非位点级分辨率本身。"""
    rng = np.random.default_rng(seed)
    try:
        from sklearn.metrics import roc_auc_score
    except Exception:
        return {}
    out = {}
    for k in ks:
        y, s = [], []
        for d, lab in ((pos, 1), (neg, 0)):
            for ps in d.values():
                if len(ps) >= k:
                    sel = rng.choice(len(ps), k, replace=False)
                    y.append(lab); s.append(float(np.mean(np.asarray(ps)[sel])))
        if len(set(y)) == 2:
            out[f"k={k}"] = {"n_sites": len(y), "auroc": float(roc_auc_score(y, s))}
    return out


def titration(pos, neg, n: int = 20, fracs=(0.0, 0.25, 0.5, 0.75, 1.0),
              seed: int = 0) -> Dict:
    """in-silico 甲基化滴定: 在每个位点按已知比例 f 混合 DM_MSssI / DM 的 reads,
    检验预测的 per-site 甲基化水平能否追踪真实水平 (per-site caller 的标准评价方式,
    对应 bisulfite/EM-seq frequency 相关性), 而非只做二分类。"""
    rng = np.random.default_rng(seed)
    shared = [rp for rp in pos if rp in neg and len(pos[rp]) >= n and len(neg[rp]) >= n]
    if not shared:
        return {"n_sites": 0}
    true_f, pred_f = [], []
    per_frac = {}
    for f in fracs:
        n_m = int(round(f * n))
        vals = []
        for rp in shared:
            a = np.asarray(pos[rp]); b = np.asarray(neg[rp])
            m = rng.choice(len(a), n_m, replace=False) if n_m > 0 else []
            u = rng.choice(len(b), n - n_m, replace=False) if n - n_m > 0 else []
            mix = np.concatenate([a[m], b[u]]) if n_m and n_m < n else (a[m] if n_m else b[u])
            vals.append(float(mix.mean()))
        per_frac[f"f={f}"] = {"pred_mean": float(np.mean(vals)),
                              "pred_std": float(np.std(vals))}
        true_f.extend([f] * len(vals)); pred_f.extend(vals)
    true_f = np.asarray(true_f); pred_f = np.asarray(pred_f)
    r = float(np.corrcoef(true_f, pred_f)[0, 1])
    return {"n_sites": len(shared), "reads_per_site": n,
            "pearson_r": r, "r2": r * r,
            "mae_vs_true_fraction": float(np.mean(np.abs(pred_f - true_f))),
            "per_fraction": per_frac}


def main():
    ap = argparse.ArgumentParser(description="E9: per-CpG-site 5mC methylation via frozen WaveSem probe")
    ap.add_argument("--pos_movebam", required=True)
    ap.add_argument("--pos_pod5", required=True)
    ap.add_argument("--neg_movebam", required=True)
    ap.add_argument("--neg_pod5", required=True)
    ap.add_argument("--pretrain_ckpt", default="outputs/wave_vqmodel/checkpoints/best_model.pth")
    ap.add_argument("--detector_ckpt", default="outputs/methylation_5mC_comparison/wavesem/best_model.pth")
    ap.add_argument("--model", default="wavesem",
                    help="探针类型: wavesem | random_frozen | cnnae | soundstream | ... "
                         "(random_frozen = 批次效应对照)")
    ap.add_argument("--limit_reads", type=int, default=300, help=">0 时每条件最多用多少 reads")
    ap.add_argument("--min_cov", type=int, default=3, help="位点最少覆盖 reads 才纳入")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--site_subsample", type=int, default=150,
                    help="只保留 ref_pos %% N == 0 的 CpG 位点 (确定性, 跨条件一致)。"
                         "E.coli 全基因组约 290k 个 CpG, N=150 -> 约 2k 个位点。")
    ap.add_argument("--max_windows_total", type=int, default=300000,
                    help="每条件窗口总数硬上限 (0=不限)")
    ap.add_argument("--out_dir", default="outputs/e9_persite_methylation")
    args = ap.parse_args()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"\n{'#'*70}\n  E9: per-CpG-site 5mC methylation (frozen WaveSem probe)\n{'#'*70}")
    print(f"[device] {device}")

    det = load_detector(args.pretrain_ckpt, args.detector_ckpt, device, args.model)

    print("\n== POSITIVE (DM_MSssI, expect methylated) ==")
    pos = score_condition(args.pos_movebam, args.pos_pod5, det, device, args.limit_reads,
                          args.batch_size, args.site_subsample, args.max_windows_total)
    print("\n== NEGATIVE (DM, expect unmethylated) ==")
    neg = score_condition(args.neg_movebam, args.neg_pod5, det, device, args.limit_reads,
                          args.batch_size, args.site_subsample, args.max_windows_total)

    pos_site = per_site_means(pos, args.min_cov)
    neg_site = per_site_means(neg, args.min_cov)
    shared = sorted(set(pos_site) & set(neg_site))
    print(f"\n[sites] pos={len(pos_site)} neg={len(neg_site)} shared={len(shared)} (min_cov={args.min_cov})")

    # ── per-site 指标: 在相同 CpG 位点上区分 DM_MSssI(=1) vs DM(=0) ──
    y, s = [], []
    for rp in pos_site:
        y.append(1); s.append(pos_site[rp])
    for rp in neg_site:
        y.append(0); s.append(neg_site[rp])
    y = np.array(y); s = np.array(s)

    metrics = {}
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
        thr = 0.5
        pred = (s >= thr).astype(int)
        metrics = {
            "per_site_auroc": float(roc_auc_score(y, s)),
            "per_site_auprc": float(average_precision_score(y, s)),
            "per_site_f1@0.5": float(f1_score(y, pred)),
            "per_site_acc@0.5": float(accuracy_score(y, pred)),
        }
    except Exception as e:
        print(f"[sklearn unavailable] {e}; 仅存均值分布")

    # ── 更保守/更有信息量的补充指标 ──
    rl = read_level_metrics(pos, neg)
    print(f"\n[read-level] 逐 (read,site) AUROC = {rl.get('read_level_auroc')} "
          f"(n={rl.get('n_read_site_pairs')} pairs)  <- 主指标, 无聚合")
    cov = coverage_sweep(pos, neg)
    print("[coverage sweep] per-site AUROC vs 每位点 read 数:")
    for k, v in cov.items():
        print(f"    {k:6s} n_sites={v['n_sites']:5d}  auroc={v['auroc']:.4f}")
    tit = titration(pos, neg)
    if tit.get("n_sites"):
        print(f"[titration] n_sites={tit['n_sites']} pearson_r={tit['pearson_r']:.4f} "
              f"MAE={tit['mae_vs_true_fraction']:.4f}")
        for f, v in tit["per_fraction"].items():
            print(f"    true {f:8s} -> pred {v['pred_mean']:.3f} ± {v['pred_std']:.3f}")

    cov_pos = np.array([len(v) for v in pos.values()])
    cov_neg = np.array([len(v) for v in neg.values()])
    coverage_stats = {
        "pos_reads_per_site_mean": float(cov_pos.mean()) if len(cov_pos) else None,
        "pos_reads_per_site_median": float(np.median(cov_pos)) if len(cov_pos) else None,
        "neg_reads_per_site_mean": float(cov_neg.mean()) if len(cov_neg) else None,
        "neg_reads_per_site_median": float(np.median(cov_neg)) if len(cov_neg) else None,
    }
    print(f"[coverage] pos {coverage_stats['pos_reads_per_site_mean']:.1f} reads/site, "
          f"neg {coverage_stats['neg_reads_per_site_mean']:.1f} reads/site")

    metrics.update(rl)

    summary = {
        "experiment": "E9 per-CpG-site 5mC methylation via frozen WaveSem probe",
        "reference": "NC_000913.3 (E. coli K-12)",
        "ground_truth": "construction: DM_MSssI=methylated(1), DM=unmethylated(0)",
        "alignment_protocol": "Dorado sup move-table BAM aligned to NC_000913.3; per-CpG "
                              "aggregation over covering reads (same loci/reference as DeepMod2).",
        "limit_reads": args.limit_reads, "min_cov": args.min_cov,
        "n_sites_pos": len(pos_site), "n_sites_neg": len(neg_site), "n_sites_shared": len(shared),
        "pos_site_mean_prob": float(np.mean(list(pos_site.values()))) if pos_site else None,
        "neg_site_mean_prob": float(np.mean(list(neg_site.values()))) if neg_site else None,
        "coverage_stats": coverage_stats,
        "metrics": metrics,
        "coverage_sweep": cov,
        "titration": tit,
        "caveat": "阳性/阴性位点分别来自 DM_MSssI 与 DM 两个不同 run, 因此聚合后的 "
                  "per_site_auroc 受 run 间批次差异影响 (参见 random_frozen 对照 AUROC 0.889), "
                  "并且每位点平均约 100x 覆盖会把 read 级噪声平均掉。应以 read_level_auroc "
                  "与 titration 的 pearson_r 作为主要结论依据。",
    }
    with open(os.path.join(args.out_dir, "persite_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    # 存位点级 + 逐 (read,site) 原始明细 (后者用于重算任何指标而无需再跑 GPU)
    pr_s, pr_p = flatten_persite(pos)
    nr_s, nr_p = flatten_persite(neg)
    np.savez_compressed(
        os.path.join(args.out_dir, "persite_scores.npz"),
        pos_pos=np.array(list(pos_site.keys())), pos_val=np.array(list(pos_site.values())),
        neg_pos=np.array(list(neg_site.keys())), neg_val=np.array(list(neg_site.values())),
        pos_raw_site=pr_s, pos_raw_prob=pr_p,
        neg_raw_site=nr_s, neg_raw_prob=nr_p,
    )

    print("\n── 结果 ──")
    print(f"  per-site 甲基化概率均值: DM_MSssI={summary['pos_site_mean_prob']}  DM={summary['neg_site_mean_prob']}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print(f"\n[Saved] {os.path.join(args.out_dir, 'persite_summary.json')}")
    print("✅ E9 complete!")


if __name__ == "__main__":
    main()
