#!/usr/bin/env python
"""
e2_finetune_codec.py  (Experiment E2b —— 单一环境 env-3.10, GPU)
================================================================
把 WaveSem 的「encode -> RVQ -> decode」重建 **接到冻结的 off-the-shelf Bonito** 上,
用 basecalling(CRF) loss 反传去 **微调 WaveSem**(Bonito 全程冻结),使有损重建变得
"basecalling-aware",再用同一个冻结 Bonito 预测 read accuracy。

回应 Reviewer2 Q4 / Reviewer3:
  之前 E2 显示"现成 Bonito 直接吃 WaveSem 14x 有损重建"只有 ~0.49 —— 那是把有损重建
  当成 OOD 输入喂给只见过 clean 信号的 basecaller 的**下界**。本实验证明:重建瓶颈**不是
  本质的** —— 仅微调 codec(basecaller 不动、压缩率结构上仍是 14x)即可让重建重新可 basecall。

关键设计:
  - Bonito: 加载 checkpoint 后 **冻结**(requires_grad=False) + eval(); 但**不**包 no_grad,
    以便梯度经 Bonito 回传到 WaveSem。
  - WaveSem: 可训练; 经 RVQ 直通估计器接收梯度。CR(14x)是结构性的, 微调不改变压缩率,
    只改变 token 的含义/解码。
  - --decoder_only: 只微调 decoder(编码器/tokens 不变 => 5mC probing 结论仍成立),
    是更干净的叙事。
  - loss = CRF basecalling loss + lambda_mse * MSE(recon, clean)。

模块名冲突处理: ont_pretrain/wave_vqmodel 与框架自带 wave_vqmodel 同名。这里用 importlib
以唯一名 'wavesem_tokenizer' 载入 WaveSem, 再做框架 sys.path 手术导入 vq_model。

用法 (env-3.10, GPU):
  python e2_finetune_codec.py \
      --data_dir ./data/example_data_dna_r10.4.1_v0/validation \
      --wavesem_ckpt outputs/wave_vqmodel/checkpoints/best_model.pth \
      --basecalling_ckpt ../basecalling/results/basecalling/checkpoints/checkpoint_234421.pt \
      --num_train 4000 --num_val 2000 --epochs 8 --batch_size 16 \
      --out_dir outputs/e2_finetune_codec
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
BCA_ROOT = "./basecalling_architectures"
DOWNSAMPLE_FACTOR = 64  # CNN(4) * 2^DWT_levels(4)

import warnings
warnings.filterwarnings("ignore")


# ─── 1. 以唯一模块名载入 WaveSem tokenizer (避免与框架 wave_vqmodel 冲突) ──────
def load_wavesem_class():
    path = os.path.join(ROOT, "wave_vqmodel.py")
    spec = importlib.util.spec_from_file_location("wavesem_tokenizer", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wavesem_tokenizer"] = mod
    spec.loader.exec_module(mod)
    return mod.WaveletMambaDualStreamVQVAE


def build_wavesem(ckpt_path: str, device: torch.device, decoder_only: bool):
    WaveletMambaDualStreamVQVAE = load_wavesem_class()
    model = WaveletMambaDualStreamVQVAE(
        input_dim=1, hidden_dim=256, cnn_compression_ratio=4, wavelet="db4", learnable=True
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)

    if decoder_only:
        # 只训练 decoder: 冻结除 decoder 外的一切 (encoder/DWT/streams/RVQ codebook)
        n_train = 0
        for name, p in model.named_parameters():
            train = ("decoder" in name.lower())
            p.requires_grad = train
            if train:
                n_train += p.numel()
        print(f"[WaveSem] decoder-only 微调: {n_train:,} 参数可训练 (encoder/tokens 冻结)")
    else:
        for p in model.parameters():
            p.requires_grad = True
        n_train = sum(p.numel() for p in model.parameters())
        print(f"[WaveSem] 全模型微调: {n_train:,} 参数可训练")
    return model


# ─── 2. 框架 sys.path 手术后构建冻结 Bonito ──────────────────────────────────
class _RefDecoder:
    decoding_dict = {1: "A", 2: "C", 3: "G", 4: "T", 0: ""}

    def encoded_array_to_list_strings(self, arr):
        return ["".join(self.decoding_dict[int(b)] for b in s) for s in arr]


def build_frozen_bonito(checkpoint: str, device: torch.device):
    _self_dir = ROOT
    sys.path = [p for p in sys.path
                if os.path.abspath(p) != _self_dir and "ont_paper/ont_pretrain" not in p]
    for p in (os.path.join(BCA_ROOT, "models", "bonito"), os.path.join(BCA_ROOT, "src")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import vq_model
    BasecallingModel = vq_model.BasecallingModel
    dl_shim = types.SimpleNamespace(dataset=_RefDecoder())
    model = BasecallingModel(
        vqvae_model_path="__unused__", decoder_stride="[2,2,2]", device=device,
        dataloader_train=dl_shim, dataloader_validation=dl_shim, use_amp=False,
    ).to(device)
    with torch.no_grad():
        model.eval()
        _ = model.forward(torch.randn(2, 1, 5000, device=device))
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Bonito] load: missing={len(missing)} unexpected={len(unexpected)}")

    for p in model.parameters():        # 冻结 basecaller
        p.requires_grad = False
    model.eval()
    return model


# ─── 3. WaveSem 重建 (可微, pad->trim) ───────────────────────────────────────
def wavesem_recon(wavesem, x: torch.Tensor) -> torch.Tensor:
    """x: [B, L] -> recon [B, 1, L] (保留计算图)。"""
    B, L = x.shape
    Lpad = int(np.ceil(L / DOWNSAMPLE_FACTOR) * DOWNSAMPLE_FACTOR)
    pad_r = Lpad - L
    xin = x
    if pad_r > 0:
        xin = torch.nn.functional.pad(x, (0, pad_r), mode="replicate") \
            if x.dim() == 2 else x
    out = wavesem(xin.unsqueeze(1))[0]  # [B,1,Lpad]
    return out[..., :L]                 # [B,1,L]


# ─── 4. 评估 (冻结 Bonito, decode + parasail) ────────────────────────────────
@torch.no_grad()
def eval_accuracy(wavesem, bonito, x: np.ndarray, refs: np.ndarray, device, batch_size: int,
                  use_wavesem: bool = True):
    accs = []
    n = len(x)
    was_training = wavesem.training if wavesem is not None else False
    if wavesem is not None:
        wavesem.eval()
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(x[i:i + batch_size]).float().to(device)
        if use_wavesem:
            recon = wavesem_recon(wavesem, xb)          # [B,1,L]
        else:
            recon = xb.unsqueeze(1)
        yb = torch.from_numpy(refs[i:i + batch_size].astype(np.int64))
        p, _ = bonito.forward(recon)
        preds = bonito.decode(p, greedy=True)
        m = bonito.evaluate({"y": yb}, preds)
        accs.extend(m.get("metric.accuracy", []))
    if wavesem is not None and was_training:
        wavesem.train()
    return float(np.mean(accs)) if accs else 0.0, len(accs)


def main():
    ap = argparse.ArgumentParser(description="E2b: finetune WaveSem codec against a frozen Bonito")
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--wavesem_ckpt", type=str,
                    default="outputs/wave_vqmodel/checkpoints/best_model.pth")
    ap.add_argument("--basecalling_ckpt", type=str, required=True)
    ap.add_argument("--num_train", type=int, default=4000)
    ap.add_argument("--num_val", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda_mse", type=float, default=0.0,
                    help="MSE(recon,clean) 正则权重; 0=纯 basecalling loss")
    ap.add_argument("--decoder_only", action="store_true",
                    help="只微调 WaveSem decoder (encoder/tokens 冻结 => 5mC probing 结论不变)")
    ap.add_argument("--warmup_epochs", type=int, default=2, help="LR 线性升温轮数 (防发散)")
    ap.add_argument("--eval_every", type=int, default=1)
    ap.add_argument("--out_dir", type=str, default="outputs/e2_finetune_codec")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"\n{'#'*70}\n  E2b: finetune WaveSem codec vs FROZEN Bonito\n{'#'*70}")
    print(f"[device] {device}  decoder_only={args.decoder_only}  lambda_mse={args.lambda_mse}")

    # ── 数据 (chunks.npy = 归一化信号 [N,5000], references.npy = int 标签 [N,S]) ──
    chunks = np.load(os.path.join(args.data_dir, "chunks.npy"), mmap_mode="r")
    refs = np.load(os.path.join(args.data_dir, "references.npy"), mmap_mode="r")
    N = min(chunks.shape[0], refs.shape[0])
    n_tr = min(args.num_train, N)
    n_va = min(args.num_val, N - n_tr)
    x_tr = np.array(chunks[:n_tr], dtype=np.float32)
    y_tr = np.array(refs[:n_tr])
    x_va = np.array(chunks[n_tr:n_tr + n_va], dtype=np.float32)
    y_va = np.array(refs[n_tr:n_tr + n_va])
    L = x_tr.shape[1]
    print(f"[Data] train={x_tr.shape} val={x_va.shape} (chunk_len={L})")

    # ── 模型: WaveSem(可训练, 先建) + 冻结 Bonito(后建, 需 sys.path 手术) ──
    wavesem = build_wavesem(args.wavesem_ckpt, device, args.decoder_only)
    bonito = build_frozen_bonito(args.basecalling_ckpt, device)

    # ── 基线: 微调前的 read accuracy (WaveSem原始重建 & clean上界) ──
    acc_clean, _ = eval_accuracy(wavesem, bonito, x_va, y_va, device, args.batch_size, use_wavesem=False)
    acc_before, _ = eval_accuracy(wavesem, bonito, x_va, y_va, device, args.batch_size, use_wavesem=True)
    print(f"[baseline] clean上界={acc_clean:.4f}  WaveSem重建(微调前)={acc_before:.4f}")

    # ── 优化器 + warmup + cosine LR schedule (只优化 WaveSem 可训练参数) ──
    trainable = [p for p in wavesem.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    warm = max(0, min(args.warmup_epochs, args.epochs - 1))
    if warm > 0:
        from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
        scheduler = SequentialLR(
            optimizer,
            [LinearLR(optimizer, start_factor=0.1, total_iters=warm),
             CosineAnnealingLR(optimizer, T_max=max(args.epochs - warm, 1))],
            milestones=[warm],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    mse = torch.nn.MSELoss()

    history = [{"epoch": 0, "val_acc": acc_before, "clean_ceiling": acc_clean}]
    best_acc, best_state = acc_before, None
    idx = np.arange(n_tr)

    for epoch in range(1, args.epochs + 1):
        wavesem.train(); bonito.eval()
        np.random.shuffle(idx)
        t0, ep_loss, steps = time.time(), 0.0, 0
        for i in range(0, n_tr, args.batch_size):
            bi = idx[i:i + args.batch_size]
            xb = torch.from_numpy(x_tr[bi]).float().to(device)
            yb = torch.from_numpy(y_tr[bi].astype(np.int64)).to(device)
            recon = wavesem_recon(wavesem, xb)      # [B,1,L], 保留计算图
            # 冻结 Bonito 保持 eval() 以确定性推理; 但 cuDNN 融合 RNN 无法在 eval 下做 backward,
            # 故其 forward 用原生 LSTM (cudnn.flags(enabled=False)), 梯度才能穿过 RNN 回传 WaveSem。
            with torch.backends.cudnn.flags(enabled=False):
                p, _ = bonito.forward(recon)        # 冻结 bonito, 梯度可穿过
                loss_crf, _ = bonito.calculate_loss(yb, p)
                loss = loss_crf
                if args.lambda_mse > 0:
                    loss = loss + args.lambda_mse * mse(recon.squeeze(1), xb)
                optimizer.zero_grad()
                loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            ep_loss += float(loss.item()); steps += 1
        scheduler.step()
        dt = time.time() - t0

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            acc, _ = eval_accuracy(wavesem, bonito, x_va, y_va, device, args.batch_size, use_wavesem=True)
            print(f"  [ep {epoch}/{args.epochs}] loss={ep_loss/max(steps,1):.4f} "
                  f"val_acc={acc:.4f}  ({dt:.0f}s)")
            history.append({"epoch": epoch, "val_acc": acc, "train_loss": ep_loss/max(steps,1)})
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in wavesem.state_dict().items()}

    # ── 保存 ──
    if best_state is not None:
        torch.save({"model_state_dict": best_state}, os.path.join(args.out_dir, "wavesem_finetuned.pth"))
    summary = {
        "experiment": "E2b finetune WaveSem codec against frozen off-the-shelf Bonito",
        "decoder_only": args.decoder_only,
        "lambda_mse": args.lambda_mse,
        "clean_ceiling_acc": acc_clean,
        "wavesem_acc_before": acc_before,
        "wavesem_acc_after_best": best_acc,
        "delta": round(best_acc - acc_before, 4),
        "gap_to_clean_before": round(acc_clean - acc_before, 4),
        "gap_to_clean_after": round(acc_clean - best_acc, 4),
        "history": history,
        "note": "CR 仍为结构性 14x; Bonito 全程冻结; 梯度经 RVQ 直通估计器回传 WaveSem。",
    }
    with open(os.path.join(args.out_dir, "e2b_finetune.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n[Saved] {os.path.join(args.out_dir, 'e2b_finetune.json')}")
    print("\n── 结果 ──")
    print(f"  clean 上界            : {acc_clean:.4f}")
    print(f"  WaveSem 重建 (微调前) : {acc_before:.4f}")
    print(f"  WaveSem 重建 (微调后) : {best_acc:.4f}   (Δ={best_acc-acc_before:+.4f})")
    print(f"  距 clean 上界: 微调前 {acc_clean-acc_before:.4f} -> 微调后 {acc_clean-best_acc:.4f}")
    print("✅ E2b complete!")


if __name__ == "__main__":
    main()
