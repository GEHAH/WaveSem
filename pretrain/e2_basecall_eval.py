#!/usr/bin/env python
"""
e2_basecall_eval.py  (Experiment E2 · Stage B —— 在含 bonito+parasail 的环境运行, 如 ont3.10)
==========================================================================================
用**同一个独立训练的 raw-signal CRF Bonito** (`basecalling_architectures` 的
`BasecallingModel`, 在原始信号上训练) 对 Stage A 产生的各 condition 信号做 basecalling,
并用框架自带的 parasail 对齐计算 read accuracy。

这回应 Reviewer2 Q4:
  "reconstruct and run an existing Bonito model on the reconstructed signal ...
   to separate compression fidelity from the capacity of a newly trained
   token-based decoder."

⚠️ 措辞准确性: 这个 checkpoint 是**本项目自己训练**的 Bonito 架构模型, **不是** ONT 官方
发布的 Bonito/Dorado 权重。对外描述必须写成 "an independently trained raw-signal CRF
Bonito that has never seen WaveSem tokens or outputs", **不能**写 "off-the-shelf" ——
R3 正在以 Dorado/sup 为由质疑我们的 SOTA 覆盖, 用词不实会成为硬伤。
科学意图仍然满足: 该 basecaller 从未见过 WaveSem 的 token 或输出, 也未为 tokens 重训,
因此 clean->wavesem 的 accuracy 下降 = **纯压缩保真度损失**, 与「新训 token decoder
的能力」解耦。

condition (来自 Stage A 的 e2_conditions.npz):
  clean / wavesem / wavesem_selfnorm / bittrunc-8 / bittrunc-4 / bittrunc-2

用法 (ont3.10):
  python e2_basecall_eval.py \
      --data_dir ./data/example_data_dna_r10.4.1_v0/validation \
      --conditions_npz outputs/e2_recon_basecall/e2_conditions.npz \
      --basecalling_checkpoint ../basecalling/results/basecalling/checkpoints/checkpoint_234421.pt \
      --num_samples 2000 --batch_size 64 \
      --output_json outputs/e2_recon_basecall/e2_accuracy.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import types

import numpy as np
import torch

# ── basecalling_architectures 源码路径 ──
# 注意: 本脚本位于 ont_pretrain/, 而 ont_pretrain 里也有同名的 wave_vqmodel/baseline_models,
# 会遮蔽框架 src 下的版本; 因此先把 ont_pretrain 从 sys.path 移除, 再把框架 src + models/bonito
# 放到最前, 并以 top-level `import vq_model` 方式导入 (规避 pip 安装的 bonito 包名冲突)。
BCA_ROOT = "./basecalling_architectures"
_SELF_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p) != _SELF_DIR and "ont_paper/ont_pretrain" not in p]
for p in (os.path.join(BCA_ROOT, "models", "bonito"), os.path.join(BCA_ROOT, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import warnings
warnings.filterwarnings("ignore")


class _RefDecoder:
    """提供 model.evaluate() 需要的 encoded_array_to_list_strings (无需加载全量数据集)。"""
    decoding_dict = {1: "A", 2: "C", 3: "G", 4: "T", 0: ""}

    def encoded_array_to_list_strings(self, arr):
        out = []
        for s in arr:
            out.append("".join(self.decoding_dict[int(b)] for b in s))
        return out


def build_basecaller(checkpoint: str, device: torch.device, dl_shim):
    import vq_model
    BasecallingModel = vq_model.BasecallingModel
    model = BasecallingModel(
        vqvae_model_path="__unused__",
        decoder_stride="[2,2,2]",
        device=device,
        dataloader_train=dl_shim,
        dataloader_validation=dl_shim,
        use_amp=False,
    ).to(device)

    # 初始化任何 lazy 层后再载入权重
    with torch.no_grad():
        model.eval()
        _ = model.forward(torch.randn(2, 1, 5000, device=device))

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[load] missing keys: {len(missing)} (e.g. {list(missing)[:3]})")
    if unexpected:
        print(f"[load] unexpected keys: {len(unexpected)} (e.g. {list(unexpected)[:3]})")
    model.eval()
    return model


@torch.no_grad()
def eval_condition(model, x_cond: np.ndarray, refs: np.ndarray, device, batch_size: int):
    accs = []
    n = len(x_cond)
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(x_cond[i:i + batch_size]).float().to(device).unsqueeze(1)  # [B,1,L]
        yb = torch.from_numpy(refs[i:i + batch_size].astype(np.int64))
        p, _ = model.forward(xb)
        preds = model.decode(p, greedy=True)
        metrics = model.evaluate({"y": yb}, preds)
        accs.extend(metrics.get("metric.accuracy", []))
    return float(np.mean(accs)) if accs else 0.0, len(accs)


def main():
    ap = argparse.ArgumentParser(description="E2 Stage B: basecall conditions with off-the-shelf Bonito")
    ap.add_argument("--data_dir", type=str, required=True, help="含 references.npy 的目录")
    ap.add_argument("--conditions_npz", type=str, required=True)
    ap.add_argument("--basecalling_checkpoint", type=str, required=True)
    ap.add_argument("--num_samples", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--output_json", type=str, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'#'*70}\n  E2 Stage B: off-the-shelf Bonito on reconstructed signal\n{'#'*70}")
    print(f"[device] {device}")

    # references (y), mmap + subset
    refs_path = os.path.join(args.data_dir, "references.npy")
    refs_all = np.load(refs_path, mmap_mode="r")
    cond = np.load(args.conditions_npz)
    n = min(args.num_samples, refs_all.shape[0], cond["x_clean"].shape[0])
    refs = np.array(refs_all[:n])
    print(f"[Data] references={refs_all.shape} -> using {refs.shape}; conditions={args.conditions_npz}")

    dl_shim = types.SimpleNamespace(dataset=_RefDecoder())
    model = build_basecaller(args.basecalling_checkpoint, device, dl_shim)

    cond_keys = [k for k in cond.files if k.startswith("x_")]
    # 让 clean 排在最前面作为上界
    cond_keys = (["x_clean"] if "x_clean" in cond_keys else []) + \
                sorted([k for k in cond_keys if k != "x_clean"])

    results = []
    for k in cond_keys:
        x_cond = cond[k][:n]
        acc, m = eval_condition(model, x_cond, refs, device, args.batch_size)
        name = k[2:]  # strip 'x_'
        results.append({"condition": name, "read_accuracy": acc, "n_reads": m})
        print(f"  [{name:>12s}] read_accuracy={acc:.4f}  (n={m})")

    # Δ vs clean
    clean_acc = next((r["read_accuracy"] for r in results if r["condition"] == "clean"), None)
    if clean_acc is not None:
        for r in results:
            r["delta_vs_clean"] = round(r["read_accuracy"] - clean_acc, 4)

    out = {
        "experiment": "E2 reconstruct -> independently trained raw-signal CRF Bonito "
                      "(basecalling_architectures; never saw WaveSem tokens/outputs)",
        "basecaller": "BasecallingModel (frozen; no token retraining). NOT ONT Dorado/Bonito release weights.",
        "checkpoint": args.basecalling_checkpoint,
        "num_reads": int(n),
        "protocol_note": "Separates compression fidelity from token-decoder capacity (R2.Q4). "
                         "Cross-domain: WaveSem trained on HG002/10240; chunks are Bonito-val/5000 "
                         "with encode-time median/MAD + length alignment.",
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved] {args.output_json}")

    # LaTeX
    print("\n── LaTeX Table ──")
    print(r"\begin{tabular}{l c c}")
    print(r"\toprule")
    print(r"Signal fed to frozen CRF Bonito & Read accuracy $\uparrow$ & $\Delta$ vs clean \\")
    print(r"\midrule")
    labels = {"clean": "Original (uncompressed)",
              "wavesem": r"WaveSem recon (1.125 b/sample, 14.2$\times$; domain+len aligned)",
              "wavesem_selfnorm": "WaveSem recon (self-normalized diagnostic)",
              "bittrunc8": r"bit-truncation 8-bit (8.0 b/sample, 2.0$\times$)",
              "bittrunc4": r"bit-truncation 4-bit (4.0 b/sample, 4.0$\times$)",
              "bittrunc2": r"bit-truncation 2-bit (2.0 b/sample, 8.0$\times$; rate-matched)"}
    for r in results:
        d = r.get("delta_vs_clean", 0.0)
        print(f"{labels.get(r['condition'], r['condition'])} & {r['read_accuracy']:.4f} & "
              f"{d:+.4f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print("\n✅ E2 Stage B complete!")


if __name__ == "__main__":
    main()
