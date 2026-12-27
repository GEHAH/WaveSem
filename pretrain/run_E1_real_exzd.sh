#!/usr/bin/env bash
# ============================================================================
# E1 REAL: slow5tools 实测 SLOW5(SVB-zd) / ex-zd lossless / ex-zd lossy(degrade -b)
#   → Reviewer 1 Q2 (重建+CR) + Reviewer 2 Q2 (吞吐)
#
# 前置 (只需一次, 推荐官方二进制, 不要用坏掉的 conda 包):
#   bash install_slow5tools.sh
#
# 用法 (共享盘 GPU 节点):
#   bash run_E1_real_exzd.sh
#
# 环境变量可覆盖:
#   SLOW5TOOLS=...  POD5=...  MAX_READS=200  NUM_SAMPLES=2000
#   WITH_WAVESEM=1  CKPT=...  THREADS=8  KEEP_WORKDIR=1
#   PYTHON=...   # 必须是带 torch/pyslow5/pod5 的解释器, 默认 llm3.10
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PAPER="${PAPER:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT=${OUT:-$ROOT/outputs/e1_real_exzd}
DATA=${DATA:-$ROOT/raw_data/temp_signal_segments_10240}
POD5=${POD5:-$PAPER/Ecoli_DM_5kHz.pod5}
CKPT=${CKPT:-$ROOT/outputs/wave_vqmodel/checkpoints/best_model.pth}
MAX_READS=${MAX_READS:-300}
NUM_SAMPLES=${NUM_SAMPLES:-2000}
MAX_FILES=${MAX_FILES:-2}
BITS=${BITS:-1,2,3,4}
THREADS=${THREADS:-8}
WITH_WAVESEM=${WITH_WAVESEM:-1}
CODEBOOK_BITS=${CODEBOOK_BITS:-9}
KEEP_WORKDIR=${KEEP_WORKDIR:-0}
export HDF5_USE_FILE_LOCKING=${HDF5_USE_FILE_LOCKING:-FALSE}

# Prefer llm3.10 for torch/pyslow5/pod5. Do NOT use the slow5tools conda env python.
if [ -z "${PYTHON:-}" ]; then
  for c in \
      ${PYTHON:-python3} \
      /data/miniconda3/envs/llm3.10/bin/python \
      "$HOME/miniconda3/envs/llm3.10/bin/python"
  do
    if [ -x "$c" ]; then PYTHON=$c; break; fi
  done
  PYTHON=${PYTHON:-python3}
fi

cd "$ROOT"
mkdir -p "$OUT"

pick_slow5tools() {
  local cand
  for cand in \
      "${SLOW5TOOLS:-}" \
      "$ROOT/third_party/slow5tools" \
      "$ROOT/third_party/slow5tools-v1.4.0/slow5tools" \
      "$(command -v slow5tools 2>/dev/null || true)" \
      ${SLOW5TOOLS:-slow5tools} \
      /data/miniconda3/envs/slow5tools/bin/slow5tools
  do
    [ -n "$cand" ] || continue
    [ -e "$cand" ] || continue
    # Must actually execute on THIS node (guards Exec format error)
    if "$cand" --version >/dev/null 2>&1; then
      echo "$cand"
      return 0
    else
      echo "[warn] unusable slow5tools candidate: $cand (Exec format / broken)" >&2
      file "$cand" 2>/dev/null || true
    fi
  done
  return 1
}

echo "══════ 定位 slow5tools ══════"
if ! S5=$(pick_slow5tools); then
  echo "ERROR: no working slow5tools on this node."
  echo "Conda packages often break across nodes (Exec format error)."
  echo "Install the official x86_64 binary into the shared project tree:"
  echo "  bash $ROOT/install_slow5tools.sh"
  echo "  export SLOW5TOOLS=$ROOT/third_party/slow5tools"
  exit 1
fi
echo "slow5tools -> $S5"
"$S5" --version || true

echo ""
echo "══════ GPU / Python 自检 ══════"
echo "PYTHON -> $PYTHON"
"$PYTHON" - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
import pyslow5, pod5
print("pyslow5/pod5 OK")
PY

EXTRA=""
if [ "$WITH_WAVESEM" = "1" ]; then
  EXTRA="--with_wavesem --checkpoint $CKPT --wavesem_codebook_bits $CODEBOOK_BITS"
fi
KEEP=""
if [ "$KEEP_WORKDIR" = "1" ]; then
  KEEP="--keep_workdir"
fi

POD5_ARGS=""
if [ -f "$POD5" ]; then
  POD5_ARGS="--pod5_path $POD5 --pod5_max_reads $MAX_READS"
else
  echo "[warn] POD5 not found at $POD5 — skipping POD5 path (H5 path still runs)"
fi

echo ""
echo "══════ E1 REAL ex-zd / SLOW5 ══════"
"$PYTHON" e1_real_exzd.py \
  --slow5tools "$S5" \
  $POD5_ARGS \
  --data_path "$DATA" \
  --max_files "$MAX_FILES" \
  --num_samples "$NUM_SAMPLES" \
  --bits "$BITS" \
  --threads "$THREADS" \
  --record_compress zlib \
  --output_dir "$OUT" \
  $EXTRA \
  $KEEP

echo ""
echo "结果 JSON: $OUT/e1_real_exzd.json"
echo "把 CR / encode_mb_s / decode_mb_s / mse_* 填进 rebuttal Table + 附录压缩表。"
