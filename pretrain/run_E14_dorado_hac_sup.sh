#!/usr/bin/env bash
# ============================================================================
# E14: Dorado hac vs sup（回应 R3 Dorado SOTA / 档位）
#
# 用法:
#   bash run_E14_dorado_hac_sup.sh                 # hac 重跑 + 尝试下 sup + 评现有 sup BAM
#   MAX_READS=200 bash run_E14_dorado_hac_sup.sh
#   SUP_BAM_ONLY=1 bash run_E14_dorado_hac_sup.sh  # 只评现有 *_sup_v5.2r1.bam（无 GPU 也可）
#   SKIP_DOWNLOAD=1 bash run_E14_dorado_hac_sup.sh # 不下载，hac + 现有 BAM
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
OUT=${OUT:-$ROOT/outputs/e14_dorado_hac_sup}
MAX_READS=${MAX_READS:-500}
DEVICE=${DEVICE:-cuda:0}
SUP_BAM_ONLY=${SUP_BAM_ONLY:-0}
SKIP_DOWNLOAD=${SKIP_DOWNLOAD:-0}
# PYTHON=${PYTHON:-${PYTHON:-python3}}

cd "$ROOT"
mkdir -p "$OUT"

# Ensure plain FASTA for dorado --reference
REF=$ROOT/methylation_data/ont_benchmark/reference/ecoli.fa
if [ ! -f "$REF" ] && [ -f "${REF}.gz" ]; then
  echo "[info] gunzip → $REF"
  gzip -dc "${REF}.gz" > "$REF"
fi

EXTRA=()
if [ "$SUP_BAM_ONLY" = "1" ]; then EXTRA+=(--sup_bam_only); fi
if [ "$SKIP_DOWNLOAD" = "1" ]; then EXTRA+=(--skip_download); fi

echo "══════ E14 Dorado hac/sup ══════"
python e14_dorado_hac_sup.py \
  --out_dir "$OUT" \
  --max_reads "$MAX_READS" \
  --device "$DEVICE" \
  --ref "$REF" \
  "${EXTRA[@]}"

echo "结果: $OUT/e14_dorado_hac_sup.json"
