# WaveSem: Frequency-Adaptive Tokenization for Disentangling Semantics and Noise in Genomics

Official code and pretrained checkpoints for **WaveSem**, a frequency-adaptive neural codec for Oxford Nanopore Technologies (ONT) raw ionic-current signals.

A multi-level discrete wavelet transform (DWT) separates each latent sequence into a low-frequency **semantic stream** (Transformer + 6-layer RVQ) and a high-frequency **texture stream** (hierarchical gated fusion + 2-layer RVQ), allocating codebook capacity to discrete biological motifs rather than high-entropy stochastic sensor noise.

<p align="center">
  <img src="assets/wavesem_architecture.png" alt="WaveSem architecture" width="100%">
</p>

<p align="center"><em>
<b>Figure 1. Overview of the WaveSem architecture.</b> A CNN encoder extracts latent features that are decomposed by a multi-level DWT into a low-frequency semantic core and multi-scale high-frequency details. The <b>Semantic Stream</b> contextualizes the core with a Transformer encoder and quantizes it via a 6-layer RVQ, while the <b>Texture Stream</b> aggregates multi-scale residuals through Hierarchical Gated Fusion, a 2-layer RVQ, and a hierarchical upsampling decoder before multi-level IDWT and CNN reconstruction.
</em></p>

## Abstract

High-throughput scientific sensing, exemplified by nanopore genomics, faces a representation bottleneck in which discrete biological events are obscured by continuous, high-entropy stochastic noise. Standard neural codecs allocate their information budget uniformly across raw waveform fluctuations rather than low-entropy structural motifs. WaveSem introduces a wavelet inductive bias into discrete representation learning to explicitly disentangle each signal into a structured semantic core and high-frequency texture residuals. On large-scale ONT sequencing data, WaveSem achieves a **14.22×** storage reduction relative to raw Int16 signals (1.125 bits/sample) while preserving competitive downstream basecalling accuracy and retaining epigenetic signals (**0.928** frozen-encoder segment 5mC AUROC; **0.930** per-CpG read-level AUROC).

## Highlights (Final Camera-Ready Results)

| Benchmark / Setting | Result |
| --- | --- |
| Storage compression vs. Int16 raw signal (64×) | **14.22×** reduction (`1.125` bits/sample; `13.4 GB` for 10M segments of length `10,240`) |
| Reconstruction at 64× (50-shard 20ep / 5,000 HG002 segs) | MSE **0.0757**, SNR **9.65 dB**, Pearson *r* **0.934** |
| Reconstruction at 64× (60ep ablation suite / 512 HG002 segs) | MSE **0.0317**, Multi-scale STFT **0.7043** |
| Token-to-CRF basecalling (jointly adapted encoder) | **96.97%** (16×), **96.90%** (32×), **95.75%** (64× sem) / **95.79%** (64× dual); matched Bonito baseline **97.21%** |
| Reconstructed-waveform basecalling on frozen raw-signal Bonito | **50.3%** zero-shot → **85.0%** after codec adaptation (E2b, 14.22× CR) |
| 5mC CpG linear probe (frozen encoder, segment-level) | ACC **0.852**, F1 **0.851**, AUROC **0.928**, AUPRC **0.936** |
| Per-CpG 5mC read-level AUROC / EM-seq concordance | AUROC **0.930** (*n* ≈ 400k), titration *r* **0.898**, concordance **0.949** |
| Cross-organism OOD transfer (HG002 → *E. coli*, zero-shot) | MSE `0.0757 → 0.0830` (+9.6% rel.), Pearson *r* `0.934 → 0.930` |

## Visual Results

<p align="center">
  <img src="assets/reconstruction_psd.png" alt="Reconstruction fidelity and PSD analysis" width="100%">
</p>

<p align="center"><em>
<b>Figure 2. Reconstruction fidelity and spectral error analysis.</b> (a) MSE and multi-scale STFT reconstruction error across temporal downsampling ratios (16×–128×) comparing WaveSem against Standard VQ-VAE. (b) Power spectral density (PSD) at 64× and 32× showing that reconstruction error remains roughly two orders of magnitude below the original signal energy across the low-frequency biological band.
</em></p>

<p align="center">
  <img src="assets/codebook_tsne.png" alt="Codebook utilization heatmaps and quantized t-SNE" width="100%">
</p>

<p align="center"><em>
<b>Figure 3. Codebook utilization and disentangled latent space.</b> (a, b) Codebook activation heatmaps and active-code ratios evaluated in strict <code>eval()</code> mode over 5,000 held-out HG002 segments (800,000 tokens per layer); high active-code ratios across layers confirm effective utilization without codebook collapse. (c) t-SNE visualization of quantized Semantic and Texture Stream features showing clear cross-stream separation.
</em></p>

<p align="center">
  <img src="assets/downsampling_rd_gflops.png" alt="Downsampling stability, rate-distortion frontier, and GFLOPs" width="100%">
</p>

<p align="center"><em>
<b>Figure 4. Semantic stability, rate–distortion frontier, and computational efficiency.</b> (a) Best-epoch basecalling accuracy (left axis) and exact integer latent sequence lengths (right axis, orange: [640, 320, 160, 107, 80, 64] tokens for <em>T</em> = 10,240) across 16×–160× downsampling. (b) Held-out strict-<code>eval()</code> rate–distortion MSE across downsampling rates. (c) Encoder inference cost (GFLOPs).
</em></p>

<p align="center">
  <img src="assets/stream_decomposition.png" alt="Frequency-structured stream decomposition waveforms" width="100%">
</p>

<p align="center"><em>
<b>Figure 5. Frequency-structured stream decomposition on held-out ONT signals.</b> For two representative nanopore current windows (samples 2,000–6,000): (a) full WaveSem reconstruction combining both streams, (b) Semantic Stream low-frequency reconstruction capturing discrete k-mer translocation plateaus, and (c) Texture Stream high-frequency residual capturing fine-grained ionic-current fluctuations.
</em></p>

## Pretrained Checkpoints (Google Drive)

All pretrained codecs, 64× ablation checkpoints, and downstream 5mC / E2b weights are hosted on Google Drive:

- **Root folder (`WaveSem/`)**: https://drive.google.com/drive/folders/1P4dsKSWR-0iChYGs930TF6o7n0qmFv2m
  - [`pretrained/`](https://drive.google.com/drive/folders/13m-4mkJlUeDuR-UJbykgGbF4UKbqf3cG) — Multi-ratio WaveSem codecs (`16×`–`256×`)
  - [`ablations/`](https://drive.google.com/drive/folders/1XKJOzP0huGzLwf4CZfi1bdNa_G1P4NUQ) — 64× architecture & bit-allocation ablations
  - [`downstream/`](https://drive.google.com/drive/folders/1sRVxW-fgysXLf_m_r4km8kAgqe-1t5Yf) — 5mC methylation probes/fine-tuned models & E2b codec-adapted checkpoint

| Folder | Checkpoint | Size | SHA-256 (prefix) | Role in Paper |
| --- | --- | ---: | --- | --- |
| `pretrained/` | `wavesem_64x_main_50shard.pth` | 229.3 MB | `8e758ac17d81` | **Main 64× codec** (14.22× CR, 50-shard 20ep; MSE 0.0757, 5mC Table 2, Fig. 3/7, E5–E12) |
| `pretrained/` | `wavesem_64x_60ep.pth` | 229.3 MB | `857a776d07a3` | 64× 60-epoch ablation reference (Table 1 & Table 3; MSE 0.0317, STFT 0.7043) |
| `pretrained/` | `wavesem_16x.pth` | 208.1 MB | `a0cdffa133b7` | WaveSem 16× downsampling (`cnn_compression_ratio=1`) |
| `pretrained/` | `wavesem_32x.pth` | 218.7 MB | `31ff6b880040` | WaveSem 32× downsampling (`cnn_compression_ratio=2`) |
| `pretrained/` | `wavesem_96x_stride.pth` | 229.3 MB | `04ad3dc290e9` | WaveSem 96× stride variant (`strides=[2,3]`) |
| `pretrained/` | `wavesem_128x_cnn.pth` | 239.9 MB | `b35104a5f96c` | WaveSem 128× downsampling (`cnn_compression_ratio=8`) |
| `pretrained/` | `wavesem_128x_stride.pth` | 229.3 MB | `e6a98a6c1914` | WaveSem 128× stride variant (`strides=[2,4]`) |
| `pretrained/` | `wavesem_256x_stride.pth` | 239.9 MB | `16e8d62084e3` | WaveSem 256× stride variant (`strides=[2,4,2]`) |
| `ablations/` | `wavesem_64x_no_dwt.pth` | 271.7 MB | `2303959172d2` | Ablation: *Dual (No DWT)* at 64× |
| `ablations/` | `wavesem_64x_no_gate.pth` | 236.4 MB | `8609a040f65f` | Ablation: *Dual (No Gate)* at 64× |
| `ablations/` | `wavesem_64x_swap_bits.pth` | 229.3 MB | `72119e1cbe3d` | Ablation: *Dual (Swap Bits: 2 semantic + 6 texture)* at 64× |
| `downstream/` | `5mc_probe_wavesem_semantic.pth` | 58.9 MB | `d116733f7385` | Frozen-encoder 5mC linear probe on Semantic Stream (AUROC 0.928) |
| `downstream/` | `5mc_probe_wavesem_dual.pth` | 69.7 MB | `aa6894ec4dad` | Frozen-encoder 5mC linear probe on Dual Stream |
| `downstream/` | `5mc_probe_wavesem_texture.pth` | 14.3 MB | `038639c3ae31` | Frozen-encoder 5mC linear probe on Texture Stream |
| `downstream/` | `5mc_finetune_wavesem.pth` | 58.9 MB | `1aacd004981a` | Fine-tuned 5mC model on ONT *E. coli* benchmark |
| `downstream/` | `e2b_wavesem_codec_adapted_bonito.pth` | 81.8 MB | `c571a6d395af` | E2b codec-adapted WaveSem (64×, adapted against frozen Bonito; ACC 0.850) |

Verify downloaded files using the `SHA256SUMS.txt` provided in the root Google Drive folder:

```bash
sha256sum -c SHA256SUMS.txt
```

## Repository Layout

```text
pretrain/     WaveSem architecture, pretraining, ablations, 5mC probing, and E1-E14 evaluation scripts
basecalling/  Token-to-CRF basecalling decoder and training scripts (adapted from basecalling_architectures)
analysis/     Reconstruction, bitrate, GFLOPs, and paper figure reproduction (Fig. 3, 4, 7)
assets/       Architecture diagram and paper result figures used in README
```

`pretrain/soundstream/audiolm-pytorch-main/` vendors the SoundStream baseline.

## Setup

```bash
pip install -r requirements.txt
```

Downstream basecalling requires the additional packages in `basecalling/requirements.txt` (`fast_ctc_decode`, `parasail`, `ont_fast5_api`). See `basecalling/install.md` for full setup details.

Training uses Hugging Face Accelerate on one or more GPUs (AdamW, global batch size 2,048, cosine schedule warming up to `1e-4`).

## Data & Configuration

- **Pretraining**: Directory of HDF5 shards storing `signal_segments` of shape `[N, 10240]` (MAD-normalized HG002 nanopore current windows).
- **Basecalling**: Paired signal chunks and reference sequences in Bonito / `basecalling_architectures` format (`chunks.npy`, `references.npy`, `reference_lengths.npy`).
- **5mC Probing**: ONT *E. coli* CpG benchmark (M.SssI-treated positive reads vs. WGA/DM negative reads), MAD-normalized into HDF5.

All shell scripts use environment variables with repo-relative defaults so no paths need to be hardcoded:

```bash
export ROOT_DIR=/path/to/WaveSem/pretrain
export DATA_PATH=/path/to/signal_segments_10240
export OUT_DIR=/path/to/outputs/wavesem
```

## Training

From `pretrain/`:

```bash
bash train_wave_vqmodel_accelerate.sh
```

| Script | Model |
| --- | --- |
| `train_wave_vqmodel_accelerate.sh` | WaveSem (default 64×; set `CNN_RATIO=1,2,4,8` for 16×/32×/64×/128×) |
| `train_wavesem_stride_accelerate_{96,128,160,256}.sh` | Stride variants (`96×`–`256×`) |
| `train_wavesem_oDWT_accelerate.sh` | Ablation: no wavelet decomposition (*Dual No DWT*) |
| `train_wavesem_ogate_accelerate.sh` | Ablation: no hierarchical gated fusion (*Dual No Gate*) |
| `train_single_codebook_vqvae_accelerate.sh` | Standard single-codebook VQ-VAE baseline |
| `train_R_codebook_vqvae_accelerate.sh` | Multi-layer residual VQ-VAE baseline |
| `train_strided_cnn_ae_accelerate.sh` | Continuous strided CNN autoencoder baseline |
| `train_soundstream_accelerate.sh` | SoundStream neural audio codec baseline |
| `sweep_compression_ratios_baselines_*.sh` | Baseline compression-ratio sweeps |

## Experiments & Benchmarks

### 1. Basecalling (`basecalling/`)

Trains a 5-layer Bonito-style BiLSTM–CRF decoder on post-quantization token embeddings (with the encoder jointly adapted during training; see paper Section 4.2 and Appendix D):

```bash
cd basecalling
export PRETRAIN_OUT=../checkpoints/pretrained
bash wavesem16_32.sh     # WaveSem 16× and 32×
bash wavesem96_128.sh    # WaveSem 96× and 128×
bash wavesem160_256.sh   # WaveSem 160× and 256×
bash odwt.sh             # Dual (No DWT) ablation
```

Baseline sweeps are provided in `singlevq*.sh`, `rvq*.sh`, and `install.md`.

### 2. Epigenetic 5mC Probing & Native Modifications (`pretrain/`)

```bash
cd pretrain
python run_ecoli_5mC_experiment.py     # Frozen WaveSem encoder + linear probe
python run_5mC_baseline_comparison.py  # WaveSem vs. RVQ, Single-VQ, No-DWT, CNN-AE, SoundStream
bash run_5mC_finetune.sh               # Unfrozen fine-tuning
bash run_E8_native_mod_probing.sh      # Natural E. coli WT vs. DM modifications
bash run_E9_persite_methylation.sh     # Per-CpG site-level methylation & titration
bash run_E11_emseq_site_compare.sh     # EM-seq & DeepMod2 site-level concordance
```

### 3. Compression, Disentanglement, OOD & Extended Benchmarks (`pretrain/`)

| Script | Experiment (Paper Appendix) |
| --- | --- |
| `run_E1_real_exzd.sh` / `run_E1lite_bit_truncation.sh` | Authentic `slow5tools` (SLOW5 / ex-zd) file-level CR & bit-truncation R–D curve |
| `run_E2_recon_basecall.sh` / `run_E2b_finetune_codec.sh` | Frozen raw-signal Bonito on reconstructed waveforms $\hat{\mathbf{x}}$ (zero-shot & codec-adapted) |
| `run_E5_ood_generalization.sh` / `run_E12_ood_r9_gc.sh` | Zero-shot cross-organism (*E. coli*), cross-chemistry (R10.4.1 → R9.4.1), and GC-content OOD |
| `run_E6_disentanglement.sh` / `eval_texture_stream_ablation.sh` | Cross-stream CKA, token NMI, spectral flatness, and stream-wise ablations |
| `run_E7_throughput_memory.sh` | Wall-clock encode/decode throughput and peak GPU memory |
| `e10_wavelet_orthonormality.py` | Wavelet filter orthonormality verification |
| `run_E13_exzd_downstream.sh` / `run_E14_dorado_hac_sup.sh` | ex-zd downstream LSB boundaries and Dorado `hac`/`sup` reference context |

### 4. Reproducing Paper Figures (`analysis/`)

To regenerate native vector PDFs for **Figure 3** (codebook heatmaps + quantized t-SNE), **Figure 4** (downsampling stability, R–D frontier, GFLOPs), and **Appendix Figure 7** (rank-frequency distributions) directly from the included strict-`eval()` measurements (`analysis/paper_figure_data.json`):

```bash
python analysis/reproduce_paper_figures.py --out-dir analysis/figures
```

To re-extract `paper_figure_data.json` from scratch using held-out HG002 segments and pretrained checkpoints (strictly enforcing `model.eval()` and `torch.inference_mode()`):

```bash
WAVESEM_OUTPUTS_ROOT=/path/to/outputs \
WAVESEM_HELDOUT_H5=/path/to/batch_0055.h5 \
WAVESEM_BASECALL_RESULTS=/path/to/basecalling/results \
python analysis/extract_paper_data.py
```

Additional utilities under `analysis/` include `predict_signal_batch.sh`, `computer_compress.sh`, `compute_gflops.py`, and `basecalling.sh`.

## Citation

```bibtex
@inproceedings{wavesem2026,
  title     = {WaveSem: Frequency-Adaptive Tokenization for Disentangling Semantics and Noise in Genomics},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://github.com/GEHAH/WaveSem}
}
```

## Acknowledgements

The SoundStream baseline builds on [audiolm-pytorch](https://github.com/lucidrains/audiolm-pytorch). The basecalling decoder builds on [basecalling_architectures](https://github.com/marcpaga/basecalling_architectures).
