#!/usr/bin/env python
"""
E14: Dorado hac vs sup basecalling on the same E. coli POD5
==========================================================
Responds to Reviewer 3 (Dorado SOTA / hac·sup tiers).

- hac: local model dna_r10.4.1_e8.2_400bps_hac@v4.3.0 (DeepMod2 bundle)
- sup: download into the same models/ dir if missing, else fall back to
  scoring the existing moveBAM (*_sup_v5.2r1.bam) as the production-sup baseline

Metrics (primary alignments): mean identity = 1 - (NM)/alen, and % aligned.

Usage:
  python e14_dorado_hac_sup.py --max_reads 500
  python e14_dorado_hac_sup.py --skip_download --sup_bam_only   # only score existing BAM
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Dict, Optional


def bam_identity_stats(bam_path: str, max_reads: int = 0) -> Dict:
    import pysam

    bam = pysam.AlignmentFile(bam_path, "rb")
    idents = []
    n_primary = 0
    n_unmapped = 0
    for r in bam.fetch(until_eof=True):
        if r.is_secondary or r.is_supplementary:
            continue
        if r.is_unmapped:
            n_unmapped += 1
            continue
        n_primary += 1
        # NM tag preferred; else approx from cigartuples
        nm = r.get_tag("NM") if r.has_tag("NM") else None
        alen = r.query_alignment_length or 0
        if nm is not None and alen > 0:
            idents.append(1.0 - float(nm) / float(alen))
        elif alen > 0 and r.infer_query_length():
            # fallback: matched / query
            matched = sum(l for op, l in r.cigartuples if op in (0, 7, 8))  # M/=/X
            idents.append(matched / float(r.infer_query_length()))
        if max_reads > 0 and n_primary >= max_reads:
            break
    bam.close()
    import numpy as np
    arr = np.array(idents, dtype=np.float64) if idents else np.array([])
    return {
        "bam": bam_path,
        "n_primary": n_primary,
        "n_unmapped_seen": n_unmapped,
        "n_with_identity": int(len(arr)),
        "identity_mean": float(arr.mean()) if len(arr) else None,
        "identity_median": float(np.median(arr)) if len(arr) else None,
        "identity_p10": float(np.percentile(arr, 10)) if len(arr) else None,
    }


def run_dorado(
    dorado: str,
    model: str,
    pod5: str,
    out_bam: str,
    ref: str,
    device: str,
    max_reads: int,
) -> None:
    cmd = [
        dorado, "basecaller", model, pod5,
        "--device", device,
        "--reference", ref,
        "--no-trim",
    ]
    if max_reads > 0:
        cmd += ["--max-reads", str(max_reads)]
    print("[dorado]", " ".join(cmd), f"> {out_bam}")
    with open(out_bam, "wb") as fout:
        p = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode("utf-8", errors="replace")[-4000:])
        raise RuntimeError(f"dorado failed rc={p.returncode}")


def ensure_sup_model(dorado: str, models_dir: str, skip_download: bool) -> Optional[str]:
    """Return path or short-name for a sup basecall model if available."""
    # Prefer any local *sup* dna r10 model
    if os.path.isdir(models_dir):
        for name in sorted(os.listdir(models_dir)):
            if "sup" in name and "r10.4.1" in name and "5mC" not in name and "5hmC" not in name:
                path = os.path.join(models_dir, name)
                if os.path.isdir(path):
                    print(f"[sup] found local model {path}")
                    return path
    if skip_download:
        return None
    # Try dorado download for a few common tags
    candidates = [
        "dna_r10.4.1_e8.2_400bps_sup@v4.3.0",
        "dna_r10.4.1_e8.2_400bps_sup@v5.0.0",
        "sup@v4.3.0",
    ]
    for m in candidates:
        print(f"[sup] trying download: {m}")
        p = subprocess.run(
            [dorado, "download", "--model", m, "--directory", models_dir],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        print(p.stdout[-2000:] if p.stdout else "")
        # re-scan
        found = ensure_sup_model(dorado, models_dir, skip_download=True)
        if found:
            return found
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dorado",
        default="./external/DeepMod2/data_download/"
                "dorado-0.5.3-linux-x64/bin/dorado",
    )
    ap.add_argument(
        "--models_dir",
        default="./external/DeepMod2/data_download/"
                "dorado-0.5.3-linux-x64/models",
    )
    ap.add_argument(
        "--hac_model",
        default="./external/DeepMod2/data_download/"
                "dorado-0.5.3-linux-x64/models/dna_r10.4.1_e8.2_400bps_hac@v4.3.0",
    )
    ap.add_argument(
        "--pod5",
        default="./"
                "methylation_data/ont_benchmark/pod5/Ecoli_DM_5kHz.pod5",
    )
    ap.add_argument(
        "--ref",
        default="./"
                "methylation_data/ont_benchmark/reference/ecoli.fa",
    )
    ap.add_argument(
        "--sup_bam",
        default="./"
                "methylation_data/ont_benchmark/movebam/Ecoli_DM_5kHz_sup_v5.2r1.bam",
        help="Existing production Dorado-sup BAM (always scored as baseline)",
    )
    ap.add_argument("--out_dir", default="outputs/e14_dorado_hac_sup")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max_reads", type=int, default=500)
    ap.add_argument("--skip_download", action="store_true")
    ap.add_argument("--sup_bam_only", action="store_true",
                    help="Only score existing BAMs / skip dorado runs")
    ap.add_argument("--skip_hac", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    report = {
        "experiment": "E14 Dorado hac vs super-accuracy (sup)",
        "pod5": args.pod5,
        "ref": args.ref,
        "max_reads": args.max_reads,
        "claim_scope": (
            "Production Dorado tier comparison on clean POD5; "
            "WaveSem is complementary compression/representation — not a Dorado replacement"
        ),
    }

    # Always score existing sup BAM
    if os.path.isfile(args.sup_bam):
        print(f"[sup-bam] scoring {args.sup_bam}")
        report["sup_v5_2_existing_bam"] = bam_identity_stats(args.sup_bam, max_reads=args.max_reads)
    else:
        print(f"[warn] missing sup BAM {args.sup_bam}")

    if not args.sup_bam_only:
        if not os.path.isfile(args.dorado):
            raise FileNotFoundError(args.dorado)
        if not os.path.isfile(args.ref):
            # try gz sibling uncompressed
            raise FileNotFoundError(f"ref missing: {args.ref} (gunzip ecoli.fa.gz first)")

        if not args.skip_hac:
            hac_bam = os.path.join(args.out_dir, f"hac_max{args.max_reads}.bam")
            if not os.path.isfile(hac_bam) or os.path.getsize(hac_bam) < 1000:
                run_dorado(args.dorado, args.hac_model, args.pod5, hac_bam,
                           args.ref, args.device, args.max_reads)
            report["hac_v4_3"] = bam_identity_stats(hac_bam, max_reads=0)
            report["hac_v4_3"]["model"] = args.hac_model

        sup_model = ensure_sup_model(args.dorado, args.models_dir, args.skip_download)
        if sup_model:
            sup_bam = os.path.join(args.out_dir, f"sup_rerun_max{args.max_reads}.bam")
            if not os.path.isfile(sup_bam) or os.path.getsize(sup_bam) < 1000:
                run_dorado(args.dorado, sup_model, args.pod5, sup_bam,
                           args.ref, args.device, args.max_reads)
            report["sup_rerun"] = bam_identity_stats(sup_bam, max_reads=0)
            report["sup_rerun"]["model"] = sup_model
        else:
            report["sup_rerun"] = {
                "status": "skipped",
                "reason": "no local/downloadable sup simplex model; use existing sup BAM baseline",
            }

    out_json = os.path.join(args.out_dir, "e14_dorado_hac_sup.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Saved] {out_json}")
    # compact print
    for k in ("hac_v4_3", "sup_rerun", "sup_v5_2_existing_bam"):
        if k in report and isinstance(report[k], dict) and report[k].get("identity_mean") is not None:
            print(f"  {k}: identity_mean={report[k]['identity_mean']:.4f}  "
                  f"n={report[k]['n_with_identity']}")


if __name__ == "__main__":
    main()
