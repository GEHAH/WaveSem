#!/usr/bin/env bash
# ============================================================================
# E13: ex-zd (LSB-elim = slow5tools degrade) → basecall + 5mC
#
# 外部 conda 友好：默认用当前环境的 python，不依赖 llm3.10 / ont3.10 路径。
#
# 当前环境需要:
#   PY_PREP (写 npz / 5mC): torch, numpy, pywt(WaveSem), h5py
#   PY_BC   (basecall):     torch+CUDA, koi, parasail, fast_ctc_decode
#   若同一环境都装齐，设 PYTHON=$(which python) 即可两边共用。
#
# 用法:
#   conda activate <your_env>
#   bash run_E13_exzd_downstream.sh
#   STAGES=5mc bash run_E13_exzd_downstream.sh
#   SMOKE=1 bash run_E13_exzd_downstream.sh
#   PYTHON=/path/to/python bash run_E13_exzd_downstream.sh
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
STAGES=${STAGES:-both}
NUM_SAMPLES=${NUM_SAMPLES:-2000}
BATCH_SIZE=${BATCH_SIZE:-64}
EXZD_BITS=${EXZD_BITS:-1,2,3,4}
M5C_MAX_VAL=${M5C_MAX_VAL:-0}
SMOKE=${SMOKE:-0}

# ── resolve python: PYTHON > CONDA_PREFIX > PATH ────────────────────────────
resolve_python() {
  if [ -n "${PYTHON:-}" ] && [ -x "${PYTHON}" ]; then
    echo "$PYTHON"; return
  fi
  if [ -n "${CONDA_PREFIX:-}" ] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
    echo "${CONDA_PREFIX}/bin/python"; return
  fi
  if command -v python >/dev/null 2>&1; then
    command -v python; return
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3; return
  fi
  echo "ERROR: no python found. Activate conda or set PYTHON=/path/to/python" >&2
  exit 1
}

has_koi() {
  local py=$1
  "$py" -c "import koi.ctc, parasail" >/dev/null 2>&1
}

has_torch_cuda() {
  local py=$1
  "$py" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1
}

# Prefer a koi-capable interpreter for basecall (same env first, then known fallbacks)
pick_basecall_python() {
  local preferred=$1
  local cand
  for cand in \
      "${PY_BC:-}" \
      "$preferred" \
      "${CONDA_PREFIX:-}/bin/python" \
      ${BONITO_PYTHON:-python3} \
      /data/miniconda3/envs/ont3.10/bin/python \
      "$(command -v python 2>/dev/null || true)" \
      "$(command -v python3 2>/dev/null || true)"; do
    [ -n "$cand" ] || continue
    [ -x "$cand" ] || continue
    if has_koi "$cand"; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

PY_PREP=${PY_PREP:-$(resolve_python)}
if ! PY_BC=$(pick_basecall_python "$PY_PREP"); then
  echo "ERROR: no python with koi+parasail found for Stage B basecall."
  echo "Install into the current env, e.g.:"
  echo "  pip install parasail fast-ctc-decode"
  echo "  # koi usually comes with: pip install ont-bonito   or the env used for E2"
  echo "Or point to a working interpreter:"
  echo "  PY_BC=/path/to/python_with_koi bash run_E13_exzd_downstream.sh"
  exit 1
fi

cd "$ROOT"

# writable output (root-owned outputs/ often blocks non-root)
OUT=${OUT:-}
if [ -z "$OUT" ]; then
  if mkdir -p "$ROOT/outputs/e13_exzd_downstream" 2>/dev/null \
     && touch "$ROOT/outputs/e13_exzd_downstream/.write_test" 2>/dev/null; then
    rm -f "$ROOT/outputs/e13_exzd_downstream/.write_test"
    OUT="$ROOT/outputs/e13_exzd_downstream"
  else
    OUT="$ROOT/outputs_user/e13_exzd_downstream"
    mkdir -p "$OUT"
    echo "[info] outputs/ not writable → using $OUT"
  fi
fi
mkdir -p "$OUT"

if [ "$SMOKE" = "1" ]; then
  NUM_SAMPLES=64
  M5C_MAX_VAL=512
  echo "[SMOKE] NUM_SAMPLES=$NUM_SAMPLES M5C_MAX_VAL=$M5C_MAX_VAL"
fi

echo "══════ E13 env ══════"
echo "  CONDA_PREFIX=${CONDA_PREFIX:-<none>}"
echo "  PY_PREP=$PY_PREP"
echo "  PY_BC=$PY_BC"
echo "  OUT=$OUT"
"$PY_PREP" -c "import torch,numpy; print('prep: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
"$PY_BC" -c "import koi.ctc, parasail, torch; print('bc:   koi+parasail OK; cuda', torch.cuda.is_available())"

if [ "$STAGES" = "basecall" ] || [ "$STAGES" = "both" ]; then
  if ! has_torch_cuda "$PY_BC"; then
    echo "ERROR: Stage B basecall needs GPU (CRF decode hardcodes .cuda())."
    echo "Run on a GPU node with: conda activate <env>; bash run_E13_exzd_downstream.sh"
    exit 1
  fi
fi

echo "══════ E13 ex-zd downstream (stages=$STAGES) ══════"
$PY_PREP e13_exzd_downstream.py \
  --stages "$STAGES" \
  --out_dir "$OUT" \
  --exzd_bits "$EXZD_BITS" \
  --num_samples "$NUM_SAMPLES" \
  --batch_size "$BATCH_SIZE" \
  --m5c_max_val "$M5C_MAX_VAL" \
  --basecall_python "$PY_BC" \
  --wavesem_npz outputs/e2_recon_basecall_aligned/e2_conditions.npz

echo ""
echo "结果:"
ls -la "$OUT"/*.json 2>/dev/null || true
