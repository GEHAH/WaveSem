#!/usr/bin/env bash
# ============================================================================
# E2b: 微调 WaveSem codec 接冻结 Bonito  (env-3.10, GPU 单环境)
#
#   WaveSem(可训练) -> 重建 -> 冻结 Bonito -> CRF loss -> 反传微调 WaveSem。
#   证明: 只微调 codec(basecaller 不动、CR 仍 14x)即可让有损重建重新可 basecall。
#
#   变体:
#     默认        : 全模型微调
#     DECODER_ONLY=1: 只微调 decoder (encoder/tokens 不变 => 5mC probing 结论仍成立)
#
# 用法:  CUDA_VISIBLE_DEVICES=X bash run_E2b_finetune_codec.sh
#        DECODER_ONLY=1 CUDA_VISIBLE_DEVICES=X bash run_E2b_finetune_codec.sh
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BCA="${BCA:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../basecalling" && pwd)}"
WS_CKPT=${WS_CKPT:-$ROOT/outputs/wave_vqmodel/checkpoints/best_model.pth}
BC_CKPT=${BC_CKPT:-$BCA/results/basecalling/checkpoints/checkpoint_234421.pt}
DATA_VAL=${DATA_VAL:-./data/example_data_dna_r10.4.1_v0/validation}
OUT=${OUT:-$ROOT/outputs/e2_finetune_codec}
NUM_TRAIN=${NUM_TRAIN:-4000}
NUM_VAL=${NUM_VAL:-2000}
EPOCHS=${EPOCHS:-8}
BATCH_SIZE=${BATCH_SIZE:-16}
LR=${LR:-1e-4}
LAMBDA_MSE=${LAMBDA_MSE:-0.0}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

cd "$ROOT"
echo "══════ 环境自检 ══════"
python -c "import torch;assert torch.cuda.is_available(),'no GPU';print('GPU:',torch.cuda.get_device_name(0))"

EXTRA=""
if [ "${DECODER_ONLY:-0}" = "1" ]; then
  EXTRA="--decoder_only"
  OUT="${OUT}_decoderonly"
  echo "[mode] decoder-only 微调 (encoder/tokens 冻结)"
else
  echo "[mode] 全模型微调"
fi

echo "══════ E2b: WaveSem codec 微调 (Bonito 冻结) ══════"
python e2_finetune_codec.py \
    --data_dir "$DATA_VAL" \
    --wavesem_ckpt "$WS_CKPT" \
    --basecalling_ckpt "$BC_CKPT" \
    --num_train "$NUM_TRAIN" \
    --num_val "$NUM_VAL" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr "$LR" \
    --lambda_mse "$LAMBDA_MSE" \
    --out_dir "$OUT" \
    $EXTRA

echo ""
echo "结果: $OUT/e2b_finetune.json"
