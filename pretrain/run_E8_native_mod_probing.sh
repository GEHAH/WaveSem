#!/usr/bin/env bash
# ============================================================================
# E8: "5mC 之外"的额外下游证据 —— 天然修饰 (dam-6mA + dcm-5mC) 冻结探针
#     (回应 Reviewer1 Q1: beyond 5mC, what other tasks + additional evidence)
#
# 任务设计 (与 CpG-5mC benchmark 正交):
#   正类 (label=1): Ecoli_WT   —— 含天然 dam 6mA(GATC) + dcm 5mC(CCWGG)
#   负类 (label=0): Ecoli_DM   —— dam-/dcm- 双突变, 无天然修饰
#   => 这是一个 **不同修饰碱基(6mA/腺嘌呤) + 不同序列基序(GATC)** 的检测任务,
#      与论文原有的 M.SssI CpG-5mC(胞嘧啶) 任务互补, 用同一冻结编码器 + 同一探针协议。
#
# 诚实注意: WT vs DM 检测的是"天然修饰整体"(以 dam-6mA 为主, 兼含 dcm-5mC),
#           不是纯 6mA 单碱基定量; 论文中应如此表述。
#
# 用法 (GPU 机器):  bash run_E8_native_mod_probing.sh
# ============================================================================
set -euo pipefail

# PY=${PY:-${PYTHON:-python3}}
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BENCH=$ROOT/methylation_data/ont_benchmark/pod5
TRAIN_H5=${TRAIN_H5:-$ROOT/methylation_data/ecoli_nativemod_train.h5}
OUT=${OUT:-$ROOT/outputs/native_mod_comparison}
MODELS=${MODELS:-wavesem,wavesem_dual,svqvae,rvqvae,soundstream}
EPOCHS=${EPOCHS:-30}
BATCH_SIZE=${BATCH_SIZE:-64}
MAX_READS=${MAX_READS:-5000}
MAX_SEG=${MAX_SEG:-50000}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

cd "$ROOT"
echo "══════ 环境自检 ══════"
python -c "import torch;assert torch.cuda.is_available(),'no GPU visible';print('GPU:',torch.cuda.get_device_name(0))"

# ── 1. 准备 WT(+) vs DM(-) 数据 (若不存在) ──
if [ ! -f "$TRAIN_H5" ]; then
  echo "══════ 准备天然修饰数据 (WT vs DM) ══════"
  python - <<PY
import sys; sys.path.insert(0, "$ROOT")
from prepare_ecoli_benchmark import build_dataset
build_dataset(
    positive_pod5="$BENCH/Ecoli_WT_5kHz.pod5",   # 天然修饰 (+)
    negative_pod5="$BENCH/Ecoli_DM_5kHz.pod5",    # 无修饰 (-)
    output_path="$TRAIN_H5",
    segment_length=10240, stride=5120,
    max_reads_per_class=$MAX_READS,
    max_segments_per_class=$MAX_SEG,
    normalize="mad", seed=42,
)
PY
else
  echo "[skip] 已存在: $TRAIN_H5"
fi

# ── 2. 冻结探针对比 (同 5mC 协议) ──
echo "══════ E8: 天然修饰冻结探针 models=$MODELS ══════"
python run_5mC_baseline_comparison.py \
    --models "$MODELS" \
    --train_data "$TRAIN_H5" \
    --test_data "/nonexistent_skip_wt" \
    --output_dir "$OUT" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --compression_ratio 64

echo ""
echo "结果: $OUT/comparison_summary.json"
echo "(用途: Reviewer1 Q1 的额外下游任务证据 —— 天然 6mA/5mC 修饰检测)"
