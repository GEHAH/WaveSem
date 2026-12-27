#!/usr/bin/env bash
# ============================================================================
# E5: OOD 泛化 —— HG002(human, IID) vs E.coli(OOD) 零样本重构 (回应 Reviewer3 R3.3)
#
# 用 HG002 预训练的冻结 WaveSem tokenizer, 在两域上评测重构保真度 (MSE/SNR/STFT/Pearson),
# 证明 tokenizer 跨物种 zero-shot 迁移能力。复用 eval_texture_stream_ablation.py 的重构评测。
#
# 注意: tokenizer 完全冻结、zero-shot (不重训/不微调); normalize 两域保持一致 (默认 none,
#       因两域信号均已 MAD 归一化)。
#
# 用法:
#   bash run_E5_ood_generalization.sh
# ============================================================================
set -euo pipefail

# PY=${PY:-${PYTHON:-python3}}
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CKPT=${CKPT:-$ROOT/outputs/wave_vqmodel/checkpoints/best_model.pth}
HG002_DIR=${HG002_DIR:-$ROOT/raw_data/temp_signal_segments_10240}
ECOLI_H5=${ECOLI_H5:-$ROOT/methylation_data/ecoli_5mC_train.h5}
OUT=${OUT:-$ROOT/outputs/ood_generalization}
NUM_SAMPLES=${NUM_SAMPLES:-5000}
BATCH_SIZE=${BATCH_SIZE:-64}
NORMALIZE=${NORMALIZE:-none}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

cd "$ROOT"
echo "══════ 环境自检 ══════"
python -c "import torch;assert torch.cuda.is_available(),'no GPU visible';print('GPU:',torch.cuda.get_device_name(0))"

mkdir -p "$OUT"
# E.coli 单文件需放入独立目录供 glob *.h5
ECOLI_DIR="$OUT/ecoli_signal_dir"
mkdir -p "$ECOLI_DIR"
ln -sf "$ECOLI_H5" "$ECOLI_DIR/$(basename "$ECOLI_H5")"

run_domain () {
  local name=$1 data=$2 maxf=$3
  echo ""
  echo "══════ E5[$name]: 重构评测 ($data) ══════"
  python eval_texture_stream_ablation.py \
      --checkpoint "$CKPT" \
      --data_path "$data" \
      --output_dir "$OUT/$name" \
      --modes full \
      --normalize "$NORMALIZE" \
      --num_samples "$NUM_SAMPLES" \
      --batch_size "$BATCH_SIZE" \
      --max_files "$maxf" \
      --no_plot
}

# HG002 (IID): 目录下多 h5, 取 2 个文件即可
run_domain "hg002_iid" "$HG002_DIR" 2
# E.coli (OOD): 单文件目录
run_domain "ecoli_ood" "$ECOLI_DIR" 0

echo ""
echo "══════ 汇总 ══════"
python - <<PY
import json, os
out="$OUT"
for name in ["hg002_iid","ecoli_ood"]:
    p=os.path.join(out,name,"ablation_results.json")
    if os.path.exists(p):
        r=json.load(open(p))["full"]
        print(f"{name:12s}  MSE={r['mse_mean']:.4f}  SNR={r['snr_mean']:.2f}dB  STFT={r['stft_error_mean']:.4f}  Pearson={r['pearson_mean']:.4f}")
print("\n结果目录:", out)
PY
