#!/usr/bin/env bash
# ============================================================================
# E9: per-CpG-site 5mC 甲基化 (回应 R2.Q5 / R3.Q1)
#   用 movebam(Dorado sup + move table + 已比对) 定位 CpG -> pod5 取 CpG 中心窗口
#   -> 冻结 WaveSem 5mC 探针 -> 按位点聚合 -> per-site AUROC/ACC/F1。
#   Ground truth(构造): DM_MSssI 全甲基化(+) / DM 无甲基化(−)。
#
# 用法:
#   LIMIT_READS=300 CUDA_VISIBLE_DEVICES=X bash run_E9_persite_methylation.sh   # 先小规模验证
#   LIMIT_READS=0   CUDA_VISIBLE_DEVICES=X bash run_E9_persite_methylation.sh   # 全量 reads
#
# 注意: LIMIT_READS=0 时必须靠 SITE_SUBSAMPLE / MAX_WINDOWS 限制窗口数。
#   65k reads x ~528 CpG/read = 3400 万窗口, 不做位点下采样根本跑不完。
#   SITE_SUBSAMPLE=N 只保留 ref_pos%N==0 的 CpG (确定性, pos/neg 取到同一批位点)。
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BENCH=$ROOT/methylation_data/ont_benchmark
MODEL=${MODEL:-wavesem}          # wavesem | random_frozen | cnnae | ...  (批次效应对照用 random_frozen)
if [ "$MODEL" = "wavesem" ]; then
    OUT=${OUT:-$ROOT/outputs/e9_persite_methylation}          # 保持原路径, 不覆盖已有结果
else
    OUT=${OUT:-$ROOT/outputs/e9_persite_methylation_$MODEL}
fi
PRETRAIN_CKPT=${PRETRAIN_CKPT:-$ROOT/outputs/wave_vqmodel/checkpoints/best_model.pth}
DETECTOR_CKPT=${DETECTOR_CKPT:-$ROOT/outputs/methylation_5mC_comparison/$MODEL/best_model.pth}
LIMIT_READS=${LIMIT_READS:-300}
MIN_COV=${MIN_COV:-3}
BATCH_SIZE=${BATCH_SIZE:-32}
SITE_SUBSAMPLE=${SITE_SUBSAMPLE:-150}
MAX_WINDOWS=${MAX_WINDOWS:-300000}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

cd "$ROOT"
echo "══════ 环境自检 ══════"
python -c "import torch,pysam,pod5;print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| pysam',pysam.__version__)"

echo "══════ E9: per-site 5mC (limit_reads=$LIMIT_READS, site_subsample=$SITE_SUBSAMPLE, max_windows=$MAX_WINDOWS) ══════"
python e9_persite_methylation.py \
    --pos_movebam "$BENCH/movebam/Ecoli_DM_MSssI_5kHz_sup_v5.2r1.bam" \
    --pos_pod5    "$BENCH/pod5/Ecoli_DM_MSssI_5kHz.pod5" \
    --neg_movebam "$BENCH/movebam/Ecoli_DM_5kHz_sup_v5.2r1.bam" \
    --neg_pod5    "$BENCH/pod5/Ecoli_DM_5kHz.pod5" \
    --pretrain_ckpt "$PRETRAIN_CKPT" \
    --detector_ckpt "$DETECTOR_CKPT" \
    --model "$MODEL" \
    --limit_reads "$LIMIT_READS" \
    --min_cov "$MIN_COV" \
    --batch_size "$BATCH_SIZE" \
    --site_subsample "$SITE_SUBSAMPLE" \
    --max_windows_total "$MAX_WINDOWS" \
    --out_dir "$OUT"

echo ""
echo "结果: $OUT/persite_summary.json"
