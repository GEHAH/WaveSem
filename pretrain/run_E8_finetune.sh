#!/usr/bin/env bash
# ============================================================================
# E8-FT: 天然修饰检测 —— 编码器 **端到端微调 (解冻)** 诊断上界
#
#   与 run_E8_native_mod_probing.sh 的唯一区别: 传 --finetune 解冻编码器。
#   ⚠️ 这 **不再是** frozen-probing 实验, 不能替换 E8 主表; 仅作诊断/上界,
#      用来看"若允许编码器适应任务, 天然修饰可分性能到多高"。
#
#   - 编码器: 加载预训练权重后解冻, 用较小 LR (encoder_lr) 微调
#   - 分类头: 同 --lr
#   - 复用已准备好的 WT-vs-DM 数据 (ecoli_nativemod_train.h5)
#   - 写到独立 OUT (不覆盖 frozen 结果)
#
# 用法 (GPU):  CUDA_VISIBLE_DEVICES=X bash run_E8_finetune.sh
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TRAIN_H5=${TRAIN_H5:-$ROOT/methylation_data/ecoli_nativemod_train.h5}
OUT=${OUT:-$ROOT/outputs/native_mod_finetune}
MODELS=${MODELS:-wavesem,wavesem_dual,svqvae,rvqvae,soundstream}
EPOCHS=${EPOCHS:-30}
BATCH_SIZE=${BATCH_SIZE:-64}
LR=${LR:-1e-3}
ENCODER_LR=${ENCODER_LR:-1e-4}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

cd "$ROOT"
echo "══════ 环境自检 ══════"
python -c "import torch;assert torch.cuda.is_available(),'no GPU visible';print('GPU:',torch.cuda.get_device_name(0))"

if [ ! -f "$TRAIN_H5" ]; then
  echo "[ERROR] 未找到 $TRAIN_H5 —— 请先跑 run_E8_native_mod_probing.sh 生成数据" >&2
  exit 1
fi

echo "══════ E8-FT: 天然修饰 **微调(解冻)** models=$MODELS ══════"
echo "  encoder_lr=$ENCODER_LR  head_lr=$LR  (⚠️ 诊断上界, 非 frozen probing)"
python run_5mC_baseline_comparison.py \
    --models "$MODELS" \
    --train_data "$TRAIN_H5" \
    --test_data "/nonexistent_skip_wt" \
    --output_dir "$OUT" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr "$LR" \
    --encoder_lr "$ENCODER_LR" \
    --compression_ratio 64 \
    --finetune

echo ""
echo "结果: $OUT/comparison_summary.json"
echo "(诊断上界: 解冻编码器端到端微调; 对照 frozen 版 outputs/native_mod_comparison/)"
