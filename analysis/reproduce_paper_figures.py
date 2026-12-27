#!/usr/bin/env python3
"""
Generate native vector publication PDFs for WaveSem (NeurIPS 2026) directly from
paper_figure_data.json (produced by extract_paper_data.py under strict model.eval()).

Generates:
  - NeurIPS_WaveSem/Fig/F3.pdf  (Codebook heatmaps + active-code bars + t-SNE)
  - NeurIPS_WaveSem/Fig/F4.pdf  (Basecalling vs ratio + Rate-Distortion + GFLOPs)
  - NeurIPS_WaveSem/Fig/F5.pdf  (Appendix Fig. 7: Rank-frequency distributions)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.colors import LogNorm

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#111111",
        "axes.labelcolor": "#111111",
    }
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_JSON = Path(os.environ.get("WAVESEM_DATA_JSON", str(REPO_ROOT / "analysis" / "paper_figure_data.json")))
FIG_DIR = Path(os.environ.get("WAVESEM_FIG_DIR", str(REPO_ROOT / "analysis" / "figures")))


def _make_mako_r_cmap():
    import seaborn as sns

    cmap = sns.color_palette("mako_r", as_cmap=True).copy()
    cmap.set_bad(color="#f7fcfb")
    return cmap


def plot_f3(data: dict, out_path: Path) -> None:
    """Plot Fig. 3: (a) Semantic codebook, (b) Texture codebook, (c) Quantized t-SNE."""
    cb = data["codebook_and_tsne"]
    sem_counts = np.array(cb["semantic"]["counts"], dtype=np.float64)  # [6, 512]
    tex_counts = np.array(cb["texture"]["counts"], dtype=np.float64)   # [2, 512]
    sem_pcts = [l["active_pct"] for l in cb["semantic"]["layers"]]
    tex_pcts = [l["active_pct"] for l in cb["texture"]["layers"]]

    sem_xy = np.array(cb["tsne"]["semantic_xy"], dtype=np.float64)
    tex_xy = np.array(cb["tsne"]["texture_xy"], dtype=np.float64)

    cmap = _make_mako_r_cmap()

    fig = plt.figure(figsize=(16.5, 4.35))
    outer = gridspec.GridSpec(
        1, 3, width_ratios=[1.12, 1.05, 1.02], wspace=0.22,
        left=0.04, right=0.985, top=0.88, bottom=0.11
    )

    def draw_codebook_panel(spec, counts: np.ndarray, pcts: list[float], panel_title: str, n_layers: int):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=spec, height_ratios=[1.55, 0.95], hspace=0.40
        )
        # Top: heatmap + colorbar
        top_gs = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=inner[0], width_ratios=[1.0, 0.045], wspace=0.04
        )
        ax_hm = fig.add_subplot(top_gs[0])
        ax_cb = fig.add_subplot(top_gs[1])

        masked = np.ma.masked_where(counts <= 0, counts)
        vmax = max(10.0, float(counts.max()))
        im = ax_hm.imshow(
            masked,
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=LogNorm(vmin=1.0, vmax=vmax),
        )
        ax_hm.set_yticks(np.arange(n_layers))
        ax_hm.set_yticklabels([f"Q{i + 1}" for i in range(n_layers)], fontsize=8.5)
        ax_hm.set_xticks([0, 100, 200, 300, 400, 500])
        ax_hm.set_xticklabels(["0", "100", "200", "300", "400", "500"], fontsize=8.5)
        ax_hm.set_xlabel("Code Index", fontsize=9.5, labelpad=2)
        ax_hm.set_ylabel("Quantizer Layer", fontsize=9.5, labelpad=3)
        ax_hm.set_title(panel_title, fontsize=11.5, fontweight="bold", loc="left", pad=10)
        for sp in ax_hm.spines.values():
            sp.set_linewidth(0.7)

        cbar = fig.colorbar(im, cax=ax_cb)
        cbar.set_label("Usage Count (Log Scale)", fontsize=8.5, labelpad=4)
        cbar.ax.tick_params(labelsize=8)

        # Bottom: Effective Codebook Utilization bar chart
        ax_bar = fig.add_subplot(inner[1])
        xs = np.arange(n_layers)
        bar_w = 0.56 if n_layers == 6 else 0.48
        bars = ax_bar.bar(xs, pcts, width=bar_w, color="#5c7d95", edgecolor="#3b5366", linewidth=0.7)
        for rect, val in zip(bars, pcts):
            ax_bar.text(
                rect.get_x() + rect.get_width() / 2.0,
                val + 2.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color="#222222",
            )
        ax_bar.set_ylim(0, 118)
        ax_bar.set_yticks([0, 20, 40, 60, 80, 100])
        ax_bar.set_yticklabels(["0", "20", "40", "60", "80", "100"], fontsize=8)
        ax_bar.set_xticks(xs)
        ax_bar.set_xticklabels([f"Q{i + 1}" for i in range(n_layers)], fontsize=8.5)
        ax_bar.set_xlabel("Quantizer Layer", fontsize=9.5, labelpad=2)
        ax_bar.set_ylabel("Active Codes (%)", fontsize=9.0, labelpad=3)
        ax_bar.set_title("Effective Codebook Utilization", fontsize=9.2, fontweight="bold", loc="left", pad=4)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.28, linewidth=0.6)
        ax_bar.set_axisbelow(True)

    draw_codebook_panel(
        outer[0], sem_counts, sem_pcts,
        "(a) Semantic Stream Codebook Activation", 6
    )
    draw_codebook_panel(
        outer[1], tex_counts, tex_pcts,
        "(b) Texture Stream Codebook Activation", 2
    )

    # Panel (c): Clean t-SNE scatter
    ax_ts = fig.add_subplot(outer[2])
    ax_ts.scatter(
        sem_xy[:, 0], sem_xy[:, 1],
        s=3.5, alpha=0.52, color="#3b82b8", edgecolors="none",
        label="Semantic Stream (6-layer RVQ)", rasterized=True,
    )
    ax_ts.scatter(
        tex_xy[:, 0], tex_xy[:, 1],
        s=3.5, alpha=0.52, color="#48c9c9", edgecolors="none",
        label="Texture Stream (2-layer RVQ)", rasterized=True,
    )
    ax_ts.set_title("(c) Quantized Features (t-SNE)", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax_ts.set_xticks([])
    ax_ts.set_yticks([])
    x_all = np.concatenate([sem_xy[:, 0], tex_xy[:, 0]])
    y_all = np.concatenate([sem_xy[:, 1], tex_xy[:, 1]])
    xr = x_all.max() - x_all.min()
    yr = y_all.max() - y_all.min()
    ax_ts.set_xlim(x_all.min() - 0.08 * xr, x_all.max() + 0.08 * xr)
    ax_ts.set_ylim(y_all.min() - 0.08 * yr, y_all.max() + 0.22 * yr)
    for sp in ax_ts.spines.values():
        sp.set_edgecolor("#bbbbbb")
        sp.set_linewidth(0.8)
    leg = ax_ts.legend(
        loc="upper right", frameon=True, facecolor="white", framealpha=0.92,
        edgecolor="#dddddd", fontsize=8.0, markerscale=2.4, handletextpad=0.3
    )
    for lh in leg.legend_handles:
        lh.set_alpha(0.95)

    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def plot_f5(data: dict, out_path: Path) -> None:
    """Plot Fig. 7 (Fig/F5.pdf): Rank-frequency distributions (log scale) for Semantic & Texture."""
    import seaborn as sns

    cb = data["codebook_and_tsne"]
    sem_counts = np.array(cb["semantic"]["counts"], dtype=np.float64)
    tex_counts = np.array(cb["texture"]["counts"], dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.15, wspace=0.24)

    sem_colors = sns.color_palette("mako", n_colors=6)
    for q in range(6):
        c = np.sort(sem_counts[q])[::-1]
        freq = c / c.sum()
        nz = freq > 0
        ranks = np.arange(1, 513)[nz]
        ent = cb["semantic"]["layers"][q]["entropy_bits"]
        ax1.plot(
            ranks, freq[nz], linewidth=1.7, color=sem_colors[q],
            label=f"Quantizer {q + 1} (H={ent:.2f} bit)"
        )
    ax1.set_yscale("log")
    ax1.set_xlim(0, 520)
    ax1.set_xlabel("Code Rank (Sorted by Usage)", fontsize=10.5)
    ax1.set_ylabel("Relative Frequency (Log Scale)", fontsize=10.5)
    ax1.set_title("(a) Semantic Stream", fontsize=12.0, fontweight="bold", loc="left", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, which="major", linestyle="--", alpha=0.25, linewidth=0.6)
    ax1.legend(frameon=False, fontsize=8.3, loc="upper right")

    tex_colors = [sns.color_palette("mako", n_colors=6)[1], sns.color_palette("mako", n_colors=6)[4]]
    for q in range(2):
        c = np.sort(tex_counts[q])[::-1]
        freq = c / c.sum()
        nz = freq > 0
        ranks = np.arange(1, 513)[nz]
        ent = cb["texture"]["layers"][q]["entropy_bits"]
        ax2.plot(
            ranks, freq[nz], linewidth=1.8, color=tex_colors[q],
            label=f"Quantizer {q + 1} (H={ent:.2f} bit)"
        )
    ax2.set_yscale("log")
    ax2.set_xlim(0, 520)
    ax2.set_xlabel("Code Rank (Sorted by Usage)", fontsize=10.5)
    ax2.set_ylabel("Relative Frequency (Log Scale)", fontsize=10.5)
    ax2.set_title("(b) Texture Stream", fontsize=12.0, fontweight="bold", loc="left", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, which="major", linestyle="--", alpha=0.25, linewidth=0.6)
    ax2.legend(frameon=False, fontsize=8.8, loc="lower left")

    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def plot_f4(data: dict, out_path: Path) -> None:
    """Plot Fig. 4: (a) Basecalling acc & exact padded sequence length, (b) R-D MSE, (c) GFLOPs."""
    bc = data["basecalling"]
    rec = data["reconstruction_eval_suite"]
    gflops_map = data["gflops"]
    padded = data["metadata"]["padded_token_lengths"]

    ratios = np.array([16, 32, 64, 96, 128, 160])
    ws_keys = [
        "wavesem_16x", "wavesem_32x", "wavesem_64x_sem",
        "wavesem_96x", "wavesem_128x", "wavesem_160x"
    ]
    svq_keys = [
        "singlevq_16x", "singlevq_32x", "singlevq_64x",
        "singlevq_96x", "singlevq_128x", "singlevq_160x"
    ]

    ws_acc = np.array([bc[k]["best_mean"] for k in ws_keys])
    ws_std = np.array([bc[k]["best_std"] for k in ws_keys])
    svq_acc = np.array([bc[k]["best_mean"] for k in svq_keys])
    svq_std = np.array([bc[k]["best_std"] for k in svq_keys])
    seq_lens = np.array([padded[str(r)] for r in ratios])

    fig = plt.figure(figsize=(16.0, 4.35))
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.22, 1.05, 0.88], wspace=0.34,
        left=0.05, right=0.985, top=0.86, bottom=0.20
    )

    # ---- Panel (a) ----
    ax1 = fig.add_subplot(gs[0])
    ax1.axvspan(32, 96, color="#e6f3fa", alpha=0.85, zorder=0)

    l1 = ax1.errorbar(
        ratios, svq_acc, yerr=svq_std, fmt="--^", color="#7c7c7c",
        markersize=6.2, linewidth=1.8, capsize=2.5, label="Standard VQ", zorder=3
    )
    l2 = ax1.errorbar(
        ratios, ws_acc, yerr=ws_std, fmt="-o", color="#2b6cb0",
        markersize=6.5, linewidth=2.1, capsize=2.5, label="WaveSem (Ours)", zorder=4
    )
    # Red highlight ring at 64x (index 2)
    ax1.scatter(
        [64], [ws_acc[2]], s=185, facecolors="none", edgecolors="#d62728",
        linewidths=2.0, zorder=5
    )
    ax1.annotate(
        f"64×: {ws_acc[2]*100:.2f}%",
        xy=(64, ws_acc[2]),
        xytext=(72, ws_acc[2] + 0.025),
        fontsize=8.2,
        fontweight="bold",
        color="#c0392b",
    )

    ax1.set_xlabel("Downsampling Ratio", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Basecalling Accuracy", fontsize=10.5, fontweight="bold")
    ax1.set_xticks(ratios)
    ax1.set_xticklabels([f"{r}×" for r in ratios], fontsize=8.8)
    ax1.set_xlim(8, 172)
    ax1.set_ylim(0.50, 1.01)
    ax1.grid(True, linestyle="--", alpha=0.30, linewidth=0.6)
    ax1.set_title("(a) Semantic Stability vs. Downsampling", fontsize=11.0, fontweight="bold", loc="left", pad=10)

    ax1_r = ax1.twinx()
    l3, = ax1_r.plot(
        ratios, seq_lens, "--s", color="#e67e22",
        markersize=5.2, linewidth=1.6, label="Sequence Length", zorder=2
    )
    ax1_r.set_ylabel("Latent Sequence Length", fontsize=10.2, fontweight="bold", color="#d35400")
    ax1_r.tick_params(axis="y", colors="#d35400", labelsize=8.8)
    ax1_r.set_ylim(0, 710)
    ax1_r.spines["right"].set_color("#d35400")

    handles = [l1, l2, l3]
    labels = ["Standard VQ", "WaveSem (Ours)", "Sequence Length"]
    ax1.legend(
        handles, labels, loc="upper right", frameon=True,
        facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=8.3
    )

    # ---- Panel (b): Rate-Distortion MSE (strict eval() held-out, N=512) ----
    ax2 = fig.add_subplot(gs[1])
    svq_rd_r = [16, 32, 64]
    svq_rd_mse = [
        rec["singlevq_16x"]["mse_mean"],
        rec["singlevq_32x"]["mse_mean"],
        rec["singlevq_64x"]["mse_mean"],
    ]
    ws_rd_r = [16, 32, 64]
    ws_rd_mse = [
        rec["wavesem_16x"]["mse_mean"],
        rec["wavesem_32x"]["mse_mean"],
        rec["wavesem_64x_all"]["mse_mean"],
    ]
    ws50_mse = rec["wavesem_64x_50shard"]["mse_mean"]

    ax2.plot(svq_rd_r, svq_rd_mse, "--o", color="#4c78a8", markersize=6.5, linewidth=1.9, label="Standard VQ (eval)")
    ax2.plot(ws_rd_r, ws_rd_mse, "-o", color="#d62728", markersize=7.0, linewidth=2.2, label="WaveSem (60-ep eval)")
    ax2.scatter([64], [ws50_mse], marker="D", s=52, color="#e6550d", edgecolor="#7f2704", linewidth=0.9, zorder=5, label="WaveSem (50-shard, 64×)")

    # Direct clean non-overlapping point labels
    ax2.annotate(f"VQ-16× ({svq_rd_mse[0]:.3f})", (16, svq_rd_mse[0]), textcoords="offset points", xytext=(-10, 14), fontsize=7.8, color="#2c5282")
    ax2.annotate(f"VQ-32× ({svq_rd_mse[1]:.3f})", (32, svq_rd_mse[1]), textcoords="offset points", xytext=(-54, 10), fontsize=7.8, color="#2c5282")
    ax2.annotate(f"VQ-64× ({svq_rd_mse[2]:.3f})", (64, svq_rd_mse[2]), textcoords="offset points", xytext=(-66, 9), fontsize=7.8, color="#2c5282")
    ax2.annotate(f"50-shard ({ws50_mse:.3f})", (64, ws50_mse), textcoords="offset points", xytext=(-76, 8), fontsize=7.8, color="#a63603")
    ax2.annotate(f"16× ({ws_rd_mse[0]:.3f})", (16, ws_rd_mse[0]), textcoords="offset points", xytext=(-10, -15), fontsize=7.8, fontweight="bold", color="#b2182b")
    ax2.annotate(f"32× ({ws_rd_mse[1]:.3f})", (32, ws_rd_mse[1]), textcoords="offset points", xytext=(-20, -15), fontsize=7.8, fontweight="bold", color="#b2182b")
    ax2.annotate(f"64× ({ws_rd_mse[2]:.3f})", (64, ws_rd_mse[2]), textcoords="offset points", xytext=(-44, -15), fontsize=7.8, fontweight="bold", color="#b2182b")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([16, 32, 64])
    ax2.set_xticklabels(["16×", "32×", "64×"], fontsize=9.0)
    ax2.set_xlim(11.5, 86)
    ymax_rd = max(svq_rd_mse) * 1.25
    ax2.set_ylim(-0.020, ymax_rd)
    ax2.set_xlabel("Downsampling Rate", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Reconstruction Error (MSE)", fontsize=10.5, fontweight="bold")
    ax2.set_title("(b) Rate–Distortion Performance", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.30, linewidth=0.6)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", fontsize=7.6)

    # ---- Panel (c): Computational Efficiency (GFLOPs) ----
    ax3 = fig.add_subplot(gs[2])
    models = list(gflops_map.keys())
    vals = [gflops_map[m] for m in models]
    colors = ["#bdbdbd", "#969696", "#6baed6", "#1f78b4", "#d62728"]
    x3 = np.arange(len(models))
    bars = ax3.bar(x3, vals, width=0.58, color=colors, edgecolor="#222222", linewidth=1.0)
    for rect, v in zip(bars, vals):
        ax3.text(
            rect.get_x() + rect.get_width() / 2.0,
            v + 0.35,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color="#111111",
        )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(models, rotation=28, ha="right", fontsize=8.4)
    ax3.set_ylim(0, 20.0)
    ax3.set_ylabel("Inference Cost (GFLOPs)", fontsize=10.5, fontweight="bold")
    ax3.set_title("(c) Computational Efficiency", fontsize=11.0, fontweight="bold", loc="left", pad=10)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.grid(axis="y", linestyle="--", alpha=0.28, linewidth=0.6)
    ax3.set_axisbelow(True)

    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce WaveSem paper figures (Fig. 3, 4, 7).")
    parser.add_argument("--data-json", type=Path, default=DATA_JSON, help="Path to paper_figure_data.json")
    parser.add_argument("--out-dir", type=Path, default=FIG_DIR, help="Output directory for vector PDFs")
    args = parser.parse_args()
    with open(args.data_json) as f:
        data = json.load(f)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_f3(data, args.out_dir / "F3.pdf")
    plot_f5(data, args.out_dir / "F5.pdf")
    plot_f4(data, args.out_dir / "F4.pdf")
    print("=== All native vector PDF figures regenerated successfully ===")


if __name__ == "__main__":
    main()
