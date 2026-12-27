# Basecalling Environment & Training Reference

## Environment Setup

```bash
conda create -n wavesem-basecall python=3.10 -y
conda activate wavesem-basecall

# Install PyTorch matching your CUDA toolkit, then:
pip install h5py vector_quantize_pytorch PyWavelets scipy pandas einops tqdm
pip install fast_ctc_decode parasail ont_fast5_api ont-koi
```

## Directory Variables

Set paths to your local Bonito-format dataset (`chunks.npy` / `references.npy`) and downloaded or locally trained WaveSem checkpoints:

```bash
export DATA_TRAIN="./data/example_data_dna_r10.4.1_v0"
export DATA_VAL="./data/example_data_dna_r10.4.1_v0/validation"
export CKPT_DIR="../checkpoints"
export RESULTS_DIR="./results"
```

## Example Training Commands

### Raw-signal Bonito baseline

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_original_zip.py \
  --model basecalling \
  --data-dir-train "${DATA_TRAIN}" \
  --data-dir-val "${DATA_VAL}" \
  --window-size 4000 --num-epochs 60 --batch-size 256 \
  --decoder_stride "[2,2,2]" \
  --output-dir "${RESULTS_DIR}/basecalling"
```

### WaveSem token-to-CRF basecalling (64× semantic stream, dual stream, and ablations)

```bash
# WaveSem 64x (Semantic stream)
CUDA_VISIBLE_DEVICES=0 python scripts/train_original_zip.py \
  --model vq_model \
  --vqvae_model_path "${CKPT_DIR}/pretrained/wavesem_64x_60ep.pth" \
  --cnn_compression_ratio 4 --window-size 4000 --num-epochs 60 \
  --decoder_stride "[2,2,2]" --batch-size 128 \
  --output-dir "${RESULTS_DIR}/wave64"

# WaveSem 64x (Dual stream: Semantic + Texture)
CUDA_VISIBLE_DEVICES=0 python scripts/train_original_zip.py \
  --model vq_model_wavesem_all \
  --vqvae_model_path "${CKPT_DIR}/pretrained/wavesem_64x_60ep.pth" \
  --window-size 4000 --num-epochs 60 --decoder_stride "[2,2,2]" \
  --output-dir "${RESULTS_DIR}/rec_64_all"

# WaveSem 64x (Texture stream only)
CUDA_VISIBLE_DEVICES=0 python scripts/train_original_zip.py \
  --model VQVAEModel_wavesem_high_basecalling \
  --vqvae_model_path "${CKPT_DIR}/pretrained/wavesem_64x_60ep.pth" \
  --window-size 4000 --num-epochs 60 --decoder_stride "[2,2,2]" \
  --output-dir "${RESULTS_DIR}/rec_64_high"

# Ablations: No-DWT, No-Gate, Swap-Bits
CUDA_VISIBLE_DEVICES=0 python scripts/train_original_zip.py \
  --model vq_model_wavesem_oDWT \
  --vqvae_model_path "${CKPT_DIR}/ablations/wavesem_64x_no_dwt.pth" \
  --window-size 4000 --num-epochs 60 --decoder_stride "[2,2,2]" \
  --output-dir "${RESULTS_DIR}/wave_64_odwt"

CUDA_VISIBLE_DEVICES=0 python scripts/train_original_zip.py \
  --model vq_model_wavesem_ogate \
  --vqvae_model_path "${CKPT_DIR}/ablations/wavesem_64x_no_gate.pth" \
  --window-size 4000 --num-epochs 60 --decoder_stride "[2,2,2]" \
  --output-dir "${RESULTS_DIR}/wave_64_ogate"

CUDA_VISIBLE_DEVICES=0 python scripts/train_original_zip.py \
  --model vq_model \
  --vqvae_model_path "${CKPT_DIR}/ablations/wavesem_64x_swap_bits.pth" \
  --window-size 4000 --num-epochs 60 --decoder_stride "[2,2,2]" \
  --output-dir "${RESULTS_DIR}/wave_64_vq2"
```

### Multi-ratio sweeps

See the shell launchers in this directory (`wavesem16_32.sh`, `wavesem96_128.sh`, `wavesem160_256.sh`, `singlevq*.sh`, `rvq*.sh`, `odwt.sh`).
