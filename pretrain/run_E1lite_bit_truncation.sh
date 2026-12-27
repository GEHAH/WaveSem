#!/usr/bin/env bash
# ============================================================================
# E1-lite: bit-truncation rate-distortion (ex-zd 代理)  —— 回应 Reviewer1 Q2
#   在与 WaveSem 相同 held-out 片段上给出「重建 MSE vs 有效码率」R-D 曲线。
#   纯 numpy 位截断; --with_wavesem 时叠加 WaveSem 实测工作点 (需 GPU/模型)。
# 用法:
#   bash run_E1lite_bit_truncation.sh                 # 仅 bit-truncation (CPU 即可)
#   WITH_WAVESEM=1 bash run_E1lite_bit_truncation.sh  # 叠加 WaveSem 工作点 (GPU)
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CKPT=${CKPT:-$ROOT/outputs/wave_vqmodel/checkpoints/best_model.pth}
DATA=${DATA:-$ROOT/raw_data/temp_signal_segments_10240}
OUT=${OUT:-$ROOT/outputs/e1lite_bit_truncation}
NUM_SAMPLES=${NUM_SAMPLES:-5000}
MAX_FILES=${MAX_FILES:-2}
BITS=${BITS:-12,10,8,6,4,2}
WITH_WAVESEM=${WITH_WAVESEM:-0}
# 真实 RVQ: codebook_size=512 => 每个 token log2(512)=9 bits
# (tokens_per_segment 已含 low 6 + high 2 个量化器的全部 token)
CODEBOOK_BITS=${CODEBOOK_BITS:-9}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

cd "$ROOT"
EXTRA=""
if [ "$WITH_WAVESEM" = "1" ]; then
  echo "══════ 环境自检 (WaveSem 需 GPU) ══════"
  python -c "import torch;print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
  EXTRA="--with_wavesem --checkpoint $CKPT --wavesem_codebook_bits $CODEBOOK_BITS"
fi

echo "══════ E1-lite: bit-truncation R-D (bits=$BITS) ══════"
python e1lite_bit_truncation.py \
    --data_path "$DATA" \
    --max_files "$MAX_FILES" \
    --num_samples "$NUM_SAMPLES" \
    --bits "$BITS" \
    --output_dir "$OUT" \
    $EXTRA

echo ""
echo "结果: $OUT/bit_truncation_rd.json"
echo "R-D 曲线: $OUT/rate_distortion_curve.png"
