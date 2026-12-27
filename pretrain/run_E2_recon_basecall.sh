#!/usr/bin/env bash
# ============================================================================
# E2: 重建信号 -> 独立训练的 raw-signal CRF Bonito  —— 回应 Reviewer2 Q4
#
# 复用 basecalling_architectures 的 Bonito (BasecallingModel) + parasail 评准确率。
# ⚠️ 对外措辞: "independently trained raw-signal CRF Bonito that never saw WaveSem",
#    不要写 "off-the-shelf ONT Bonito/Dorado"。
#
# 双阶段:
#   Stage A: WaveSem 重建 (编码前域对齐 + pad 到 10240) -> e2_conditions.npz
#   Stage B: 冻结 Bonito basecall + parasail 评测
#
# conditions: clean / wavesem / wavesem_selfnorm / bittrunc{8,4,2}
#   bittrunc-2 = 2.0 b/sample (8×) —— 与 WaveSem 1.125 b/sample (14.2×) 最接近的速率匹配对照
#
# 用法:
#   SMOKE=1 bash run_E2_recon_basecall.sh                 # 少量样本冒烟
#   CUDA_VISIBLE_DEVICES=1 bash run_E2_recon_basecall.sh  # 正式重跑 (域/长度对齐版)
#
# 可选环境变量:
#   BITS=8,4,2          位截断比特数 (默认含 2-bit 速率匹配)
#   NUM_SAMPLES=2000
#   OUT=...             输出目录 (默认 e2_recon_basecall_aligned, 不覆盖旧结果)
#   TARGET_LEN=10240    编码前反射 pad 到的长度; 设 0 = 旧行为(只补到 64 倍数)
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BCA="${BCA:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../basecalling" && pwd)}"
CKPT=${CKPT:-$ROOT/outputs/wave_vqmodel/checkpoints/best_model.pth}
DATA_VAL=${DATA_VAL:-./data/example_data_dna_r10.4.1_v0/validation}
BC_CKPT=${BC_CKPT:-$BCA/results/basecalling/checkpoints/checkpoint_234421.pt}
# 默认写到 _aligned, 保留旧 outputs/e2_recon_basecall/ (wavesem≈0.49) 作对照
OUT=${OUT:-$ROOT/outputs/e2_recon_basecall_aligned}
COND=$OUT/e2_conditions.npz
NUM_SAMPLES=${NUM_SAMPLES:-2000}
BATCH_SIZE=${BATCH_SIZE:-64}
BITS=${BITS:-8,4,2}
TARGET_LEN=${TARGET_LEN:-10240}
SMOKE=${SMOKE:-0}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

mkdir -p "$OUT"
cd "$ROOT"

if [ "$SMOKE" = "1" ]; then
  NUM_SAMPLES=4
  echo "[SMOKE] num_samples=$NUM_SAMPLES"
fi

echo "══════ E2 配置 ══════"
echo "  OUT=$OUT"
echo "  BITS=$BITS  (2-bit = rate-matched vs WaveSem ~1.1 b/sample)"
echo "  TARGET_LEN=$TARGET_LEN  (10240=域+长度对齐; 0=旧 pad-only)"
echo "  NUM_SAMPLES=$NUM_SAMPLES  BATCH_SIZE=$BATCH_SIZE"
echo "  关键看 Stage A 的 [diag] Pearson / MSE / time-lag"

echo ""
echo "══════ Stage A: WaveSem 重建各 condition ══════"
python e2_prepare_recon.py \
    --data_dir "$DATA_VAL" \
    --num_samples "$NUM_SAMPLES" \
    --checkpoint "$CKPT" \
    --bits "$BITS" \
    --target_len "$TARGET_LEN" \
    --batch_size "$BATCH_SIZE" \
    --output "$COND"

echo ""
echo "══════ Stage B: frozen Bonito basecall + parasail ══════"
python e2_basecall_eval.py \
    --data_dir "$DATA_VAL" \
    --conditions_npz "$COND" \
    --basecalling_checkpoint "$BC_CKPT" \
    --num_samples "$NUM_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --output_json "$OUT/e2_accuracy.json"

echo ""
echo "══════ 解读提示 ══════"
echo "  clean ≈ 0.97          → 评测链正常"
echo "  bittrunc8 ≈ clean     → 轻度有损可接冻结 Bonito"
echo "  bittrunc2 vs wavesem  → 速率接近时的对照 (2.0 vs 1.125 b/sample)"
echo "  wavesem > 0.85        → 可作正面证据写入 rebuttal"
echo "  wavesem 仍 ~0.5       → 只报诚实下界; 主战场仍是 token-decoder 表"
echo ""
echo "结果: $OUT/e2_accuracy.json"
echo "旧结果(未对齐): $ROOT/outputs/e2_recon_basecall/e2_accuracy.json"
