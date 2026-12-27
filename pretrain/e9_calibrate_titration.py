from pathlib import Path
"""E9 后处理: 滴定曲线的线性度 + 锚点校准后的甲基化频率误差。

校准只用两个纯对照 (f=0 的 DM、f=1 的 DM_MSssI) 拟合仿射映射 —— 这正是真实
甲基化 caller 的做法; 中间比例 (0.25/0.5/0.75) 完全不参与拟合, 用作评测。
纯 CPU, 直接读 persite_scores.npz, 无需再跑 GPU。
"""
import json
import os
import numpy as np
from collections import defaultdict

OUT = "outputs/e9_persite_methylation"
SAVE_DIR = os.environ.get("E9_SAVE_DIR", str(Path(__file__).resolve().parent / "outputs"))
d = np.load(os.path.join(OUT, "persite_scores.npz"))


def regroup(sites, probs):
    g = defaultdict(list)
    for s, p in zip(sites, probs):
        g[int(s)].append(float(p))
    return g


pos = regroup(d["pos_raw_site"], d["pos_raw_prob"])
neg = regroup(d["neg_raw_site"], d["neg_raw_prob"])

N = 20
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)
rng = np.random.default_rng(0)
shared = [s for s in pos if s in neg and len(pos[s]) >= N and len(neg[s]) >= N]
print(f"[titration] shared sites with >={N}x in both conditions: {len(shared)}")

preds = {}           # f -> per-site predicted level
for f in FRACS:
    n_m = int(round(f * N))
    vals = []
    for s in shared:
        a, b = np.asarray(pos[s]), np.asarray(neg[s])
        m = rng.choice(len(a), n_m, replace=False) if n_m else np.array([], int)
        u = rng.choice(len(b), N - n_m, replace=False) if N - n_m else np.array([], int)
        vals.append(float(np.concatenate([a[m], b[u]]).mean()))
    preds[f] = np.asarray(vals)

# ── 1. 组均值的线性度 ──
xs = np.array(FRACS)
ys = np.array([preds[f].mean() for f in FRACS])
A = np.polyfit(xs, ys, 1)
fit = np.polyval(A, xs)
ss_res = float(((ys - fit) ** 2).sum())
ss_tot = float(((ys - ys.mean()) ** 2).sum())
print(f"\n[linearity] pred_mean = {A[0]:.4f} * f + {A[1]:.4f}   R^2(组均值) = {1-ss_res/ss_tot:.6f}")
for f in FRACS:
    print(f"    f={f:<5} pred={preds[f].mean():.4f} ± {preds[f].std():.4f}")

# ── 2. 仅用纯对照 (f=0, f=1) 做锚点仿射校准 ──
lo, hi = preds[0.0].mean(), preds[1.0].mean()
scale = hi - lo
print(f"\n[calibration] 锚点: f=0 -> {lo:.4f}, f=1 -> {hi:.4f}  (scale={scale:.4f})")


def calib(p):
    return np.clip((p - lo) / scale, 0.0, 1.0)


held = [0.25, 0.5, 0.75]
rows = []
for f in FRACS:
    c = calib(preds[f])
    rows.append((f, float(c.mean()), float(c.std()), float(np.abs(c - f).mean())))

print("\n  true_f   pred_calibrated      MAE")
for f, mu, sd, mae in rows:
    tag = "  (held-out)" if f in held else "  (anchor)"
    print(f"   {f:<6} {mu:.4f} ± {sd:.4f}   {mae:.4f}{tag}")

all_true = np.concatenate([np.full(len(preds[f]), f) for f in FRACS])
all_pred_raw = np.concatenate([preds[f] for f in FRACS])
all_pred_cal = calib(all_pred_raw)
held_true = np.concatenate([np.full(len(preds[f]), f) for f in held])
held_pred = calib(np.concatenate([preds[f] for f in held]))

r_raw = float(np.corrcoef(all_true, all_pred_raw)[0, 1])
r_cal = float(np.corrcoef(all_true, all_pred_cal)[0, 1])
res = {
    "n_sites": len(shared),
    "reads_per_site": N,
    "linearity_slope": float(A[0]),
    "linearity_intercept": float(A[1]),
    "linearity_r2_group_means": float(1 - ss_res / ss_tot),
    "pearson_r_raw": r_raw,
    "mae_raw": float(np.abs(all_pred_raw - all_true).mean()),
    "pearson_r_calibrated": r_cal,
    "mae_calibrated_all": float(np.abs(all_pred_cal - all_true).mean()),
    "mae_calibrated_heldout_fractions": float(np.abs(held_pred - held_true).mean()),
    "calibration_anchors": {"f0_mean_prob": float(lo), "f1_mean_prob": float(hi)},
    "note": "校准仅用 f=0/f=1 两个纯对照拟合; 0.25/0.5/0.75 为 held-out 评测比例。",
}
print(f"\n[summary] MAE raw={res['mae_raw']:.4f} -> calibrated={res['mae_calibrated_all']:.4f} "
      f"(held-out fractions only: {res['mae_calibrated_heldout_fractions']:.4f})")
print(f"          Pearson r = {r_raw:.4f} (校准是仿射变换, 不改变 r)")

dst = os.path.join(SAVE_DIR, "e9_titration_calibrated.json")
with open(dst, "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print(f"\n[Saved] {dst}")
