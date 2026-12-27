#!/usr/bin/env bash
# ============================================================================
# E11 (P1): EM-seq / DeepMod2 同位点对比 —— 回应 R3.Q1 延伸
#
# Stage A (默认, CPU): EM-seq Bismark XM 频率 ↔ WaveSem E9 per-site
# Stage B (可选, GPU): 跑 DeepMod2 detect 后再比同位点
#
# 用法:
#   bash run_E11_emseq_site_compare.sh              # 只做 EM-seq 相关 (推荐先跑)
#   RUN_DEEPMOD2=1 bash run_E11_emseq_site_compare.sh  # 额外跑 DeepMod2 (慢)
# ============================================================================
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
BENCH=$ROOT/methylation_data/ont_benchmark
OUT=${OUT:-$ROOT/outputs/e11_emseq_site_compare}
WAVESEM_NPZ=${WAVESEM_NPZ:-$ROOT/outputs/e9_persite_methylation/persite_scores.npz}
RANDOM_NPZ=${RANDOM_NPZ:-$ROOT/outputs/e9_persite_methylation_random_frozen/persite_scores.npz}
SITE_SUBSAMPLE=${SITE_SUBSAMPLE:-150}
EMSEQ_MIN_COV=${EMSEQ_MIN_COV:-5}
EMSEQ_MAX_READS=${EMSEQ_MAX_READS:-0}
RUN_DEEPMOD2=${RUN_DEEPMOD2:-0}
DEEPMOD2_ROOT="${DEEPMOD2_ROOT:-./external/DeepMod2}"
DEEPMOD2_MODEL=${DEEPMOD2_MODEL:-bilstm_r10.4.1_5khz_v4.3}
# DeepMod2/pysam need uncompressed FASTA or bgzip — plain gzip (.fa.gz) fails with
# "Cannot index files compressed with gzip, please use bgzip".
REF_GZ=$BENCH/reference/ecoli.fa.gz
REF_FA=$BENCH/reference/ecoli.fa
REF=${REF:-}
THREADS=${THREADS:-8}

cd "$ROOT"
mkdir -p "$OUT"

# Resolve / prepare reference for DeepMod2
ensure_ref() {
  if [ -n "${REF}" ] && [ -f "$REF" ]; then
    case "$REF" in
      *.fa.gz|*.fasta.gz)
        # reject plain-gzip unless it is already bgzip (rare); prefer sibling .fa
        local plain="${REF%.gz}"
        if [ -f "$plain" ]; then
          REF="$plain"
        else
          echo "[info] decompressing gzip ref → $plain (pysam needs plain/bgzip)"
          gzip -dc "$REF" > "$plain"
          REF="$plain"
        fi
        ;;
    esac
    return
  fi
  if [ -f "$REF_FA" ]; then
    REF="$REF_FA"
  elif [ -f "$REF_GZ" ]; then
    echo "[info] creating $REF_FA from $REF_GZ (DeepMod2 cannot index plain gzip)"
    gzip -dc "$REF_GZ" > "$REF_FA"
    REF="$REF_FA"
  else
    echo "[warn] no ecoli reference found; DeepMod2 may fail without --ref"
    REF=""
  fi
}
ensure_ref
echo "[info] REF=$REF"

if [ ! -f "$WAVESEM_NPZ" ]; then
  echo "ERROR: missing WaveSem E9 scores: $WAVESEM_NPZ"
  echo "Run E9 first: bash run_E9_persite_methylation.sh"
  exit 1
fi

RF_ARG=""
if [ -f "$RANDOM_NPZ" ]; then
  RF_ARG="--random_frozen_npz $RANDOM_NPZ"
fi

DM_POS_OUT=$OUT/deepmod2_pos
DM_NEG_OUT=$OUT/deepmod2_neg
DM_ARGS=""

if [ "$RUN_DEEPMOD2" = "1" ]; then
  echo "══════ Stage B: DeepMod2 detect (GPU recommended) ══════"
  # DeepMod2 expects a directory of POD5 files
  POS_POD5_DIR=$OUT/_pod5_pos
  NEG_POD5_DIR=$OUT/_pod5_neg
  mkdir -p "$POS_POD5_DIR" "$NEG_POD5_DIR"
  # soft-link single pod5 into dirs
  ln -sfn "$BENCH/pod5/Ecoli_DM_MSssI_5kHz.pod5" "$POS_POD5_DIR/Ecoli_DM_MSssI_5kHz.pod5"
  ln -sfn "$BENCH/pod5/Ecoli_DM_5kHz.pod5" "$NEG_POD5_DIR/Ecoli_DM_5kHz.pod5"

  REF_ARG=""
  if [ -f "$REF" ]; then
    REF_ARG="--ref $REF"
  fi

  mkdir -p "$DM_POS_OUT" "$DM_NEG_OUT"
  python "$DEEPMOD2_ROOT/deepmod2" detect \
      --seq_type dna \
      --model "$DEEPMOD2_MODEL" \
      --file_type pod5 \
      --bam "$BENCH/movebam/Ecoli_DM_MSssI_5kHz_sup_v5.2r1.bam" \
      --input "$POS_POD5_DIR" \
      --output "$DM_POS_OUT" \
      --threads "$THREADS" \
      $REF_ARG \
      --device cuda

  python "$DEEPMOD2_ROOT/deepmod2" detect \
      --seq_type dna \
      --model "$DEEPMOD2_MODEL" \
      --file_type pod5 \
      --bam "$BENCH/movebam/Ecoli_DM_5kHz_sup_v5.2r1.bam" \
      --input "$NEG_POD5_DIR" \
      --output "$DM_NEG_OUT" \
      --threads "$THREADS" \
      $REF_ARG \
      --device cuda

  # prefer aggregated per-site if present
  POS_SITE=$(ls "$DM_POS_OUT"/*.per_site.aggregated 2>/dev/null | head -1 || true)
  NEG_SITE=$(ls "$DM_NEG_OUT"/*.per_site.aggregated 2>/dev/null | head -1 || true)
  if [ -z "$POS_SITE" ]; then POS_SITE=$(ls "$DM_POS_OUT"/*.per_site 2>/dev/null | head -1 || true); fi
  if [ -z "$NEG_SITE" ]; then NEG_SITE=$(ls "$DM_NEG_OUT"/*.per_site 2>/dev/null | head -1 || true); fi
  if [ -n "${POS_SITE:-}" ] && [ -n "${NEG_SITE:-}" ]; then
    DM_ARGS="--deepmod2_pos $POS_SITE --deepmod2_neg $NEG_SITE"
  else
    echo "[warn] DeepMod2 finished but per_site files not found; continuing with EM-seq only"
  fi
else
  # reuse previous DeepMod2 outputs if present
  POS_SITE=$(ls "$DM_POS_OUT"/*.per_site.aggregated 2>/dev/null | head -1 || true)
  NEG_SITE=$(ls "$DM_NEG_OUT"/*.per_site.aggregated 2>/dev/null | head -1 || true)
  if [ -n "${POS_SITE:-}" ] && [ -n "${NEG_SITE:-}" ]; then
    DM_ARGS="--deepmod2_pos $POS_SITE --deepmod2_neg $NEG_SITE"
    echo "[info] reusing existing DeepMod2 outputs"
  fi
fi

echo "══════ Stage A: EM-seq ↔ WaveSem same-site ══════"
python e11_emseq_site_compare.py \
  --wavesem_npz "$WAVESEM_NPZ" \
  $RF_ARG \
  --emseq_pos_bams \
      "$BENCH/emseq_bam/Ecoli_DM_MSssI_rep01.deduplicated.bam" \
      "$BENCH/emseq_bam/Ecoli_DM_MSssI_rep02.deduplicated.bam" \
  --emseq_neg_bams \
      "$BENCH/emseq_bam/Ecoli_DM_rep01.deduplicated.bam" \
      "$BENCH/emseq_bam/Ecoli_DM_rep02.deduplicated.bam" \
  --site_subsample "$SITE_SUBSAMPLE" \
  --emseq_min_cov "$EMSEQ_MIN_COV" \
  --emseq_max_reads "$EMSEQ_MAX_READS" \
  --out_dir "$OUT" \
  $DM_ARGS

echo ""
echo "结果: $OUT/e11_site_compare.json"
