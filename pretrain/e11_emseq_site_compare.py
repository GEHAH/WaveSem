#!/usr/bin/env python
"""
e11_emseq_site_compare.py  (P1 / R3.Q1 延伸)
============================================
在 **同一批参考 CpG 位点** 上对比:
  1) WaveSem frozen per-site 概率 (E9 产物)
  2) EM-seq (Bismark XM) 位点甲基化频率  —— 正交短读金标准
  3) (可选) DeepMod2 per_site / per_site.aggregated 输出
  4) (可选) random_frozen E9 对照

这直接回应 Reviewer 3: per-site 指标 + 与生产/正交标签的对齐协议澄清。
主张仍然是 **information retention / 同向相关**, 不是宣称超过 DeepMod2。

用法 (CPU 即可完成 EM-seq 相关; DeepMod2 需另跑 detect):
  # 仅 EM-seq ↔ WaveSem (推荐先跑这个)
  python e11_emseq_site_compare.py \
      --wavesem_npz outputs/e9_persite_methylation/persite_scores.npz \
      --emseq_pos_bams methylation_data/ont_benchmark/emseq_bam/Ecoli_DM_MSssI_rep01.deduplicated.bam \
                       methylation_data/ont_benchmark/emseq_bam/Ecoli_DM_MSssI_rep02.deduplicated.bam \
      --emseq_neg_bams methylation_data/ont_benchmark/emseq_bam/Ecoli_DM_rep01.deduplicated.bam \
                       methylation_data/ont_benchmark/emseq_bam/Ecoli_DM_rep02.deduplicated.bam \
      --site_subsample 150 \
      --out_dir outputs/e11_emseq_site_compare

  # 若已有 DeepMod2 输出:
  python e11_emseq_site_compare.py ... \
      --deepmod2_pos outputs/e11_deepmod2/pos/output.per_site.aggregated \
      --deepmod2_neg outputs/e11_deepmod2/neg/output.per_site.aggregated
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# ═══════════════════════════════════════════════════════════════════════════════
#  EM-seq (Bismark) CpG frequency
# ═══════════════════════════════════════════════════════════════════════════════

def accumulate_emseq_cpg(
    bam_paths: List[str],
    site_subsample: int = 150,
    min_mapq: int = 20,
    max_reads: int = 0,
) -> Dict[int, Dict[str, float]]:
    """Parse Bismark XM tags → {ref_pos: {meth, cov}} for CpG (Z/z).

    site_subsample: keep only ref_pos % site_subsample == 0 (match E9).
    """
    import pysam

    counts: Dict[int, List[int]] = defaultdict(lambda: [0, 0])  # meth, cov
    n_reads = 0
    for bam_path in bam_paths:
        if not os.path.isfile(bam_path):
            raise FileNotFoundError(bam_path)
        f = pysam.AlignmentFile(bam_path, "rb")
        for r in f.fetch(until_eof=True):
            if r.is_unmapped or r.is_secondary or r.is_supplementary:
                continue
            if r.mapping_quality < min_mapq:
                continue
            tags = dict(r.tags)
            xm = tags.get("XM")
            if not xm:
                continue
            # XM is indexed by query position; use pysam aligned pairs for robustness
            try:
                pairs = r.get_aligned_pairs(matches_only=True)
            except Exception:
                continue
            for qpos, rpos in pairs:
                if qpos is None or rpos is None:
                    continue
                if qpos < 0 or qpos >= len(xm):
                    continue
                ch = xm[qpos]
                if ch not in ("Z", "z"):
                    continue
                if site_subsample > 1 and (rpos % site_subsample) != 0:
                    continue
                counts[int(rpos)][1] += 1
                if ch == "Z":
                    counts[int(rpos)][0] += 1
            n_reads += 1
            if max_reads > 0 and n_reads >= max_reads:
                break
        f.close()
        if max_reads > 0 and n_reads >= max_reads:
            break

    out = {}
    for pos, (meth, cov) in counts.items():
        if cov <= 0:
            continue
        out[int(pos)] = {"meth": float(meth), "cov": float(cov), "freq": meth / cov}
    print(f"[EM-seq] reads≈{n_reads}  CpG sites={len(out)}  (subsample%{site_subsample})")
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Load WaveSem / DeepMod2 site tables
# ═══════════════════════════════════════════════════════════════════════════════

def load_wavesem_e9(npz_path: str) -> Dict[str, Dict[int, float]]:
    """Return {'pos': {site: mean_prob}, 'neg': {...}} from E9 npz."""
    d = np.load(npz_path, allow_pickle=True)
    pos = {int(p): float(v) for p, v in zip(d["pos_pos"], d["pos_val"])}
    neg = {int(p): float(v) for p, v in zip(d["neg_pos"], d["neg_val"])}
    print(f"[WaveSem E9] pos_sites={len(pos)} neg_sites={len(neg)}")
    return {"pos": pos, "neg": neg}


def load_deepmod2_persite(path: str) -> Dict[int, float]:
    """Parse DeepMod2 output.per_site or .per_site.aggregated.

    Aggregated header (often starts with '#'):
      chromosome  position_before  position  ...  mod_fraction  ...

    Coordinate convention: WaveSem E9 / EM-seq use the CpG C coordinate that
    matches DeepMod2 **position_before** (not `position`, which is typically +2).
    Frequency column must be **mod_fraction** — trailing phase2 fractions are 0
    and must not be used as a fallback.
    """
    freqs: Dict[int, List[float]] = defaultdict(list)
    with open(path) as f:
        header = None
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            # Accept "#chromosome ..." as a real header (DeepMod2 style).
            if header is None and "chrom" in raw.lower() and (
                raw.startswith("#") or raw.lower().startswith("chromosome")
            ):
                header = [c.lower() for c in raw.lstrip("#").split()]
                continue
            if raw.startswith("#"):
                continue
            parts = raw.split()
            if header:
                row = {header[j]: parts[j] for j in range(min(len(header), len(parts)))}
                pos = None
                # Prefer position_before to match E9 ref_pos of CpG C.
                for k in ("position_before", "pos", "position", "start", "ref_pos"):
                    if k in row:
                        pos = int(float(row[k]))
                        break
                freq = None
                for k in (
                    "mod_fraction",
                    "mod_freq",
                    "meth_freq",
                    "frequency",
                    "methylation_frequency",
                    "frac",
                ):
                    if k in row:
                        freq = float(row[k])
                        break
                if pos is None or freq is None:
                    continue
                freqs[pos].append(freq)
            else:
                # no header: chrom pos ... avoid trailing zeros; prefer col that
                # looks like a site methyl fraction with coverage nearby.
                try:
                    pos = int(float(parts[1]))
                    cand = None
                    # DeepMod2 aggregated without header: mod_fraction at index 7
                    if len(parts) > 7:
                        try:
                            v = float(parts[7])
                            if 0.0 <= v <= 1.0:
                                cand = v
                        except ValueError:
                            pass
                    if cand is None:
                        for p in parts[3:8]:
                            try:
                                v = float(p)
                            except ValueError:
                                continue
                            if 0.0 <= v <= 1.0:
                                cand = v
                                break
                    if cand is None:
                        continue
                    freqs[pos].append(cand)
                except Exception:
                    continue
    out = {p: float(np.mean(vs)) for p, vs in freqs.items()}
    vals = np.array(list(out.values())) if out else np.array([])
    print(
        f"[DeepMod2] {path}: sites={len(out)}"
        + (f" mean_freq={vals.mean():.4f}" if len(vals) else "")
    )
    return out


# ═══════════════════════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    if denom < 1e-12:
        return float("nan")
    return float((x * y).sum() / denom)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = x.argsort().argsort().astype(np.float64)
    ry = y.argsort().argsort().astype(np.float64)
    return pearson(rx, ry)


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """AUROC without sklearn (for environments missing it)."""
    # Mann–Whitney
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # rank all
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # average ties
    # (simple version OK for large n)
    sum_ranks_pos = ranks[labels == 1].sum()
    u = sum_ranks_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def shared_corr(
    a: Dict[int, float],
    b: Dict[int, float],
    min_sites: int = 50,
) -> Dict:
    keys = sorted(set(a) & set(b))
    if len(keys) < min_sites:
        return {"n": len(keys), "pearson_r": float("nan"), "spearman_r": float("nan")}
    xa = np.array([a[k] for k in keys], dtype=np.float64)
    xb = np.array([b[k] for k in keys], dtype=np.float64)
    return {
        "n": len(keys),
        "pearson_r": pearson(xa, xb),
        "spearman_r": spearman(xa, xb),
        "a_mean": float(xa.mean()),
        "b_mean": float(xb.mean()),
    }


def condition_auroc(pos_map: Dict[int, float], neg_map: Dict[int, float]) -> Dict:
    shared = sorted(set(pos_map) & set(neg_map))
    # Also allow union with labels by condition maps
    sites = sorted(set(pos_map) | set(neg_map))
    # Prefer shared-site paired protocol (same loci both conditions)
    if len(shared) >= 50:
        scores = np.array([pos_map[s] for s in shared] + [neg_map[s] for s in shared])
        labels = np.array([1] * len(shared) + [0] * len(shared))
        protocol = "shared_sites_paired"
        n = len(shared)
    else:
        scores = np.array([pos_map[s] for s in pos_map] + [neg_map[s] for s in neg_map])
        labels = np.array([1] * len(pos_map) + [0] * len(neg_map))
        protocol = "union_sites"
        n = len(sites)
    return {
        "protocol": protocol,
        "n_sites": n,
        "auroc": binary_auroc(scores, labels),
        "pos_mean": float(np.mean(list(pos_map.values()))) if pos_map else float("nan"),
        "neg_mean": float(np.mean(list(neg_map.values()))) if neg_map else float("nan"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="E11: EM-seq / DeepMod2 same-site compare")
    ap.add_argument("--wavesem_npz", required=True)
    ap.add_argument("--random_frozen_npz", default="",
                    help="Optional E9 random_frozen persite_scores.npz")
    ap.add_argument("--emseq_pos_bams", nargs="+", required=True)
    ap.add_argument("--emseq_neg_bams", nargs="+", required=True)
    ap.add_argument("--site_subsample", type=int, default=150)
    ap.add_argument("--emseq_min_cov", type=int, default=5)
    ap.add_argument("--emseq_max_reads", type=int, default=0, help="0=all (slow but best)")
    ap.add_argument("--deepmod2_pos", default="", help="DeepMod2 per_site(.aggregated) for DM_MSssI")
    ap.add_argument("--deepmod2_neg", default="", help="DeepMod2 per_site(.aggregated) for DM")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    ws = load_wavesem_e9(args.wavesem_npz)
    rf = load_wavesem_e9(args.random_frozen_npz) if args.random_frozen_npz else None

    print("\n[EM-seq] parsing positive BAMs ...")
    em_pos_raw = accumulate_emseq_cpg(
        args.emseq_pos_bams, args.site_subsample, max_reads=args.emseq_max_reads
    )
    print("[EM-seq] parsing negative BAMs ...")
    em_neg_raw = accumulate_emseq_cpg(
        args.emseq_neg_bams, args.site_subsample, max_reads=args.emseq_max_reads
    )
    em_pos = {p: v["freq"] for p, v in em_pos_raw.items() if v["cov"] >= args.emseq_min_cov}
    em_neg = {p: v["freq"] for p, v in em_neg_raw.items() if v["cov"] >= args.emseq_min_cov}
    print(f"[EM-seq] after min_cov>={args.emseq_min_cov}: pos={len(em_pos)} neg={len(em_neg)}")

    report: Dict = {
        "experiment": "E11 EM-seq / DeepMod2 same-site comparison with WaveSem E9",
        "site_subsample": args.site_subsample,
        "emseq_min_cov": args.emseq_min_cov,
        "claim_scope": "information retention / concordance; NOT DeepMod2 SOTA parity",
        "wavesem_condition_auroc": condition_auroc(ws["pos"], ws["neg"]),
        "emseq_condition_auroc": condition_auroc(em_pos, em_neg),
        "corr_wavesem_vs_emseq": {
            "pos_condition": shared_corr(ws["pos"], em_pos),
            "neg_condition": shared_corr(ws["neg"], em_neg),
        },
    }

    # Combined: for each shared site, WaveSem score from pos/neg maps vs EM-seq freq
    # Pos condition: high EM-seq freq expected; correlate WaveSem pos probs with EM-seq pos freq
    # Cross-condition vector: concatenate labeled sites
    shared_pos = sorted(set(ws["pos"]) & set(em_pos))
    shared_neg = sorted(set(ws["neg"]) & set(em_neg))
    if shared_pos and shared_neg:
        ws_scores = np.array(
            [ws["pos"][s] for s in shared_pos] + [ws["neg"][s] for s in shared_neg]
        )
        em_scores = np.array(
            [em_pos[s] for s in shared_pos] + [em_neg[s] for s in shared_neg]
        )
        labels = np.array([1] * len(shared_pos) + [0] * len(shared_neg))
        report["paired_shared"] = {
            "n_pos": len(shared_pos),
            "n_neg": len(shared_neg),
            "pearson_wavesem_vs_emseq": pearson(ws_scores, em_scores),
            "spearman_wavesem_vs_emseq": spearman(ws_scores, em_scores),
            "wavesem_auroc": binary_auroc(ws_scores, labels),
            "emseq_auroc": binary_auroc(em_scores, labels),
        }

    if rf is not None:
        report["random_frozen_condition_auroc"] = condition_auroc(rf["pos"], rf["neg"])
        report["corr_random_vs_emseq"] = {
            "pos_condition": shared_corr(rf["pos"], em_pos),
            "neg_condition": shared_corr(rf["neg"], em_neg),
        }
        if shared_pos and shared_neg:
            rf_scores = np.array(
                [rf["pos"].get(s, np.nan) for s in shared_pos]
                + [rf["neg"].get(s, np.nan) for s in shared_neg]
            )
            mask = np.isfinite(rf_scores)
            report["paired_shared"]["pearson_random_vs_emseq"] = pearson(
                rf_scores[mask], em_scores[mask]
            )
            report["paired_shared"]["random_auroc"] = binary_auroc(
                rf_scores[mask], labels[mask]
            )

    if args.deepmod2_pos and args.deepmod2_neg:
        dm_pos = load_deepmod2_persite(args.deepmod2_pos)
        dm_neg = load_deepmod2_persite(args.deepmod2_neg)
        # apply same subsample filter if DeepMod2 dumped all sites
        if args.site_subsample > 1:
            dm_pos = {p: v for p, v in dm_pos.items() if p % args.site_subsample == 0}
            dm_neg = {p: v for p, v in dm_neg.items() if p % args.site_subsample == 0}
        report["deepmod2_condition_auroc"] = condition_auroc(dm_pos, dm_neg)
        report["corr_wavesem_vs_deepmod2"] = {
            "pos_condition": shared_corr(ws["pos"], dm_pos),
            "neg_condition": shared_corr(ws["neg"], dm_neg),
        }
        report["corr_deepmod2_vs_emseq"] = {
            "pos_condition": shared_corr(dm_pos, em_pos),
            "neg_condition": shared_corr(dm_neg, em_neg),
        }
        # Paired pos+neg concordance (same protocol as WaveSem↔EM-seq)
        dm_shared_pos = sorted(set(ws["pos"]) & set(dm_pos))
        dm_shared_neg = sorted(set(ws["neg"]) & set(dm_neg))
        if dm_shared_pos and dm_shared_neg:
            ws_dm = np.array(
                [ws["pos"][s] for s in dm_shared_pos] + [ws["neg"][s] for s in dm_shared_neg]
            )
            dm_sc = np.array(
                [dm_pos[s] for s in dm_shared_pos] + [dm_neg[s] for s in dm_shared_neg]
            )
            em_dm_pos = sorted(set(dm_pos) & set(em_pos))
            em_dm_neg = sorted(set(dm_neg) & set(em_neg))
            report["paired_shared_deepmod2"] = {
                "n_pos": len(dm_shared_pos),
                "n_neg": len(dm_shared_neg),
                "pearson_wavesem_vs_deepmod2": pearson(ws_dm, dm_sc),
                "spearman_wavesem_vs_deepmod2": spearman(ws_dm, dm_sc),
                "deepmod2_auroc": binary_auroc(
                    dm_sc, np.array([1] * len(dm_shared_pos) + [0] * len(dm_shared_neg))
                ),
            }
            if em_dm_pos and em_dm_neg:
                dm2 = np.array(
                    [dm_pos[s] for s in em_dm_pos] + [dm_neg[s] for s in em_dm_neg]
                )
                em2 = np.array(
                    [em_pos[s] for s in em_dm_pos] + [em_neg[s] for s in em_dm_neg]
                )
                report["paired_shared_deepmod2"]["n_pos_vs_emseq"] = len(em_dm_pos)
                report["paired_shared_deepmod2"]["n_neg_vs_emseq"] = len(em_dm_neg)
                report["paired_shared_deepmod2"]["pearson_deepmod2_vs_emseq"] = pearson(dm2, em2)
                report["paired_shared_deepmod2"]["spearman_deepmod2_vs_emseq"] = spearman(dm2, em2)


    out_json = os.path.join(args.out_dir, "e11_site_compare.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Saved] {out_json}")

    print("\n===== SUMMARY =====")
    ps = report.get("paired_shared", {})
    if ps:
        print(f"Shared sites: pos={ps.get('n_pos')} neg={ps.get('n_neg')}")
        print(f"WaveSem AUROC (paired): {ps.get('wavesem_auroc'):.4f}")
        print(f"EM-seq  AUROC (paired): {ps.get('emseq_auroc'):.4f}")
        print(f"Pearson WaveSem↔EM-seq: {ps.get('pearson_wavesem_vs_emseq'):.4f}")
        if "pearson_random_vs_emseq" in ps:
            print(f"Pearson random↔EM-seq:  {ps.get('pearson_random_vs_emseq'):.4f}")
            print(f"random_frozen AUROC:    {ps.get('random_auroc'):.4f}")
    if "corr_wavesem_vs_deepmod2" in report:
        c = report["corr_wavesem_vs_deepmod2"]["pos_condition"]
        print(f"WaveSem↔DeepMod2 (pos) Pearson={c.get('pearson_r')} n={c.get('n')}")


if __name__ == "__main__":
    main()
