#!/usr/bin/env bash
# ============================================================================
# E7: wall-clock 吞吐 & 峰值内存  —— 回应 Reviewer2 Q2
#   WaveSem(GPU) + GZIP/Zstd/LZMA/BZ2(CPU)
#   + 可选真实 SLOW5(SVB-zd) / ex-zd (需 slow5tools≥1.3)
#
# 用法:
#   bash run_E7_throughput_memory.sh
#   WITH_SLOW5TOOLS=1 bash run_E7_throughput_memory.sh   # P1: 实测 SLOW5/ex-zd
#   SKIP_WAVESEM=1 bash run_E7_throughput_memory.sh
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CKPT=${CKPT:-$ROOT/outputs/wave_vqmodel/checkpoints/best_model.pth}
DATA=${DATA:-$ROOT/raw_data/temp_signal_segments_10240}
OUT=${OUT:-$ROOT/outputs/e7_throughput_memory}
NUM_SAMPLES=${NUM_SAMPLES:-2000}
MAX_FILES=${MAX_FILES:-2}
BATCH_SIZE=${BATCH_SIZE:-64}
SKIP_WAVESEM=${SKIP_WAVESEM:-0}
WITH_SLOW5TOOLS=${WITH_SLOW5TOOLS:-1}
EXZD_BITS=${EXZD_BITS:-3}
THREADS=${THREADS:-8}
POD5="${POD5:-${ROOT}/data/Ecoli_DM_5kHz.pod5}"
POD5_MAX_READS=${POD5_MAX_READS:-300}
# PYTHON=${PYTHON:-${PYTHON:-python3}}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

cd "$ROOT"
EXTRA=""
if [ "$SKIP_WAVESEM" = "1" ]; then
  EXTRA="$EXTRA --skip_wavesem"
else
  echo "══════ 环境自检 ══════"
  python -c "import torch;print('device:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
fi

if [ "$WITH_SLOW5TOOLS" = "1" ]; then
  S5_ARGS="--with_slow5tools --slow5_threads $THREADS --exzd_degrade_bits $EXZD_BITS"
  if [ -f "$POD5" ]; then
    S5_ARGS="$S5_ARGS --pod5_path $POD5 --pod5_max_reads $POD5_MAX_READS"
  else
    echo "[warn] POD5 missing at $POD5 — slow5tools will use synthetic ADC (ex-zd may skip)"
  fi
  # Prefer project-local official binary (avoids conda Exec format error)
  if [ -z "${SLOW5TOOLS:-}" ]; then
    for c in \
        "$ROOT/third_party/slow5tools" \
        "$ROOT/third_party/slow5tools-v1.4.0/slow5tools" \
        /data/miniconda3/envs/slow5tools/bin/slow5tools \
        ${SLOW5TOOLS:-slow5tools}
    do
      if [ -e "$c" ] && "$c" --version >/dev/null 2>&1; then
        SLOW5TOOLS=$c
        break
      fi
    done
  fi
  if [ -n "${SLOW5TOOLS:-}" ] && "$SLOW5TOOLS" --version >/dev/null 2>&1; then
    EXTRA="$EXTRA $S5_ARGS --slow5tools $SLOW5TOOLS"
    echo "slow5tools -> $SLOW5TOOLS"
  elif command -v slow5tools >/dev/null 2>&1 && slow5tools --version >/dev/null 2>&1; then
    EXTRA="$EXTRA $S5_ARGS"
  else
    echo "[warn] no working slow5tools; run: bash install_slow5tools.sh"
  fi
fi

echo "══════ E7: 吞吐/内存 (n=$NUM_SAMPLES) ══════"
python e7_throughput_memory.py \
    --data_path "$DATA" \
    --max_files "$MAX_FILES" \
    --num_samples "$NUM_SAMPLES" \
    --checkpoint "$CKPT" \
    --batch_size "$BATCH_SIZE" \
    --output_dir "$OUT" \
    $EXTRA

echo ""
echo "结果: $OUT/throughput_memory.json"
