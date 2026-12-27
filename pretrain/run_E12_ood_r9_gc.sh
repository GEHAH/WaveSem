#!/usr/bin/env bash
# ============================================================================
# E12: R9→R10 零样本重建 + GC 分箱 OOD（回应 R3.Q2 其余轴）
#
# 冻结 HG002 WaveSem tokenizer：
#   - R10.4.1 Bonito val = chemistry-matched / 近 IID 对照
#   - R9.4.1  Bonito val = pore-chemistry OOD（零样本）
#   - 两域按 reference GC 分 tertile，报分箱 MSE/SNR/Pearson
#
# 用法:
#   bash run_E12_ood_r9_gc.sh
#   NUM_SAMPLES=500 bash run_E12_ood_r9_gc.sh          # 冒烟
#   CUDA_VISIBLE_DEVICES=1 bash run_E12_ood_r9_gc.sh
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CKPT=${CKPT:-$ROOT/outputs/wave_vqmodel/checkpoints/best_model.pth}
OUT=${OUT:-$ROOT/outputs/e12_ood_r9_gc}
NUM_SAMPLES=${NUM_SAMPLES:-2000}
BATCH_SIZE=${BATCH_SIZE:-64}
DEVICE=${DEVICE:-cuda}
# 默认：R10 上估 GC 边界，R9 复用同一边界，便于跨化学对比
SHARED_GC=${SHARED_GC:-1}

cd "$ROOT"
echo "══════ E12 环境自检 ══════"
python -c "import torch;assert torch.cuda.is_available(),'no GPU';print('GPU:',torch.cuda.get_device_name(0))"

mkdir -p "$OUT"
SHARED_FLAG=""
if [ "$SHARED_GC" = "1" ]; then
  SHARED_FLAG="--shared_gc_edges"
fi

python e12_ood_r9_gc.py \
  --checkpoint "$CKPT" \
  --num_samples "$NUM_SAMPLES" \
  --batch_size "$BATCH_SIZE" \
  --device "$DEVICE" \
  --n_gc_bins 3 \
  $SHARED_FLAG \
  --out_dir "$OUT"

echo ""
echo "摘要: $OUT/e12_ood_r9_gc_summary.json"
python - <<PY
import json
p="$OUT/e12_ood_r9_gc_summary.json"
d=json.load(open(p))
for key in ("r10_iid","r9_ood"):
    if key not in d: continue
    o=d[key]["overall"]
    print(f"{key:10s} n={o['n']}  MSE={o['mse_mean']:.4f}  SNR={o['snr_db_mean']:.2f}dB  Pearson={o['pearson_mean']:.4f}")
    for b in d[key]["gc"]["bins"]:
        if not b.get("n"): continue
        print(f"  {b['label']:22s} n={b['n']:4d}  MSE={b['mse_mean']:.4f}  Pearson={b['pearson_mean']:.4f}")
if "delta_r9_minus_r10" in d:
    x=d["delta_r9_minus_r10"]
    print(f"Δ(R9-R10) MSE={x['mse_mean']:+.4f} ({x['mse_rel_pct']:+.1f}%)  "
          f"SNR={x['snr_db_mean']:+.2f}dB  Pearson={x['pearson_mean']:+.4f}")
PY
