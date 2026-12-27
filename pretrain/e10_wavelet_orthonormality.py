"""E10: quantify how far the learned DWT filters drift from the db4 orthonormal init.

The model is trained with ``learnable_wavelet=True``, so the analysis filters are
unconstrained ``nn.Parameter``s. The Parseval-style motivation in the paper only holds
if they stay close to orthonormal; this script measures that gap.

Usage:
    python e10_wavelet_orthonormality.py \
        --checkpoint outputs/wave_vqmodel/checkpoints/best_model.pth \
        --wavelet db4 \
        --output outputs/e10_wavelet_orthonormality/orthonormality.json
"""

import argparse
import json
import os

import numpy as np
import pywt
import torch


def reference_filters(wavelet: str):
    w = pywt.Wavelet(wavelet)
    lo = np.flip(np.array(w.dec_lo, dtype=np.float64)).copy()
    hi = np.flip(np.array(w.dec_hi, dtype=np.float64)).copy()
    return lo, hi


def max_double_shift_autocorr(f: np.ndarray) -> float:
    """Orthonormal wavelets satisfy <f, f shifted by 2k> = 0 for k != 0."""
    n = len(f)
    vals = [abs(float(np.dot(f[: n - k], f[k:]))) for k in range(2, n, 2)]
    return max(vals) if vals else 0.0


def summarize(x: np.ndarray) -> dict:
    return {
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def analyze(lo: np.ndarray, hi: np.ndarray, lo_ref: np.ndarray, hi_ref: np.ndarray) -> dict:
    norm_lo = (lo ** 2).sum(axis=1)
    norm_hi = (hi ** 2).sum(axis=1)
    cross = np.abs((lo * hi).sum(axis=1))
    shift_lo = np.array([max_double_shift_autocorr(f) for f in lo])
    shift_hi = np.array([max_double_shift_autocorr(f) for f in hi])

    drift_lo = np.linalg.norm(lo - lo_ref, axis=1) / np.linalg.norm(lo_ref)
    drift_hi = np.linalg.norm(hi - hi_ref, axis=1) / np.linalg.norm(hi_ref)

    # Parseval gap: an orthonormal pair maps unit energy to unit energy.
    parseval = np.abs(norm_lo + norm_hi - 2.0) / 2.0

    return {
        "num_channels": int(lo.shape[0]),
        "filter_length": int(lo.shape[1]),
        "lowpass_norm_sq": summarize(norm_lo),
        "highpass_norm_sq": summarize(norm_hi),
        "abs_cross_inner_product": summarize(cross),
        "max_double_shift_autocorr_low": summarize(shift_lo),
        "max_double_shift_autocorr_high": summarize(shift_hi),
        "relative_drift_from_init_low": summarize(drift_lo),
        "relative_drift_from_init_high": summarize(drift_hi),
        "parseval_relative_gap": summarize(parseval),
    }


def load_filters(checkpoint: str):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck))

    def grab(name: str) -> np.ndarray:
        if name not in sd:
            raise KeyError(f"{name} not found in checkpoint; available DWT keys: "
                           f"{[k for k in sd if 'conv' in k and ('lo' in k or 'hi' in k)]}")
        return sd[name].float().squeeze(1).double().numpy()

    return grab("multi_level_dwt.dwt.lo_conv"), grab("multi_level_dwt.dwt.hi_conv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--wavelet", default="db4")
    p.add_argument("--output", default="outputs/e10_wavelet_orthonormality/orthonormality.json")
    args = p.parse_args()

    lo, hi = load_filters(args.checkpoint)
    lo_ref, hi_ref = reference_filters(args.wavelet)
    if lo.shape[1] != lo_ref.shape[0]:
        raise ValueError(f"filter length {lo.shape[1]} != {args.wavelet} length {lo_ref.shape[0]}")

    learned = analyze(lo, hi, lo_ref, hi_ref)
    init = analyze(lo_ref[None, :], hi_ref[None, :], lo_ref, hi_ref)

    result = {
        "experiment": "E10 learned-DWT orthonormality drift",
        "checkpoint": args.checkpoint,
        "wavelet_init": args.wavelet,
        "learnable_wavelet": True,
        "init_reference": init,
        "learned": learned,
    }

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    lo_n = learned["lowpass_norm_sq"]
    hi_n = learned["highpass_norm_sq"]
    print(f"channels={learned['num_channels']} filter_len={learned['filter_length']}")
    print(f"||lo||^2 {lo_n['mean']:.4f} +/- {lo_n['std']:.4f}   (orthonormal = 1)")
    print(f"||hi||^2 {hi_n['mean']:.4f} +/- {hi_n['std']:.4f}   (orthonormal = 1)")
    print(f"|<lo,hi>| mean {learned['abs_cross_inner_product']['mean']:.4f}  (orthonormal = 0)")
    print(f"double-shift autocorr mean {learned['max_double_shift_autocorr_low']['mean']:.4f}")
    print(f"relative drift from {args.wavelet}: "
          f"mean {learned['relative_drift_from_init_low']['mean'] * 100:.2f}%  "
          f"max {learned['relative_drift_from_init_low']['max'] * 100:.2f}%")
    print(f"Parseval relative gap mean {learned['parseval_relative_gap']['mean'] * 100:.2f}%")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
