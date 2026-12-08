"""Regenerate every figure in results/figures/ from the checkpoints and
results/inversion_estimates.npz (run scripts/run_inversion.py first).

    python scripts/make_figures.py --data data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gwsurrogate.data import load_raw, make_splits  # noqa: E402
from gwsurrogate.metrics import field_metrics  # noqa: E402
from gwsurrogate.models import load_edcnn  # noqa: E402
from gwsurrogate.simulate import WELLS_XY  # noqa: E402

OUT = Path("results/figures")
EXT = [0, 600, 0, 600]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 200,
    "savefig.bbox": "tight", "axes.titleweight": "regular",
})


def field(ax, arr, title, cmap="viridis", vmin=None, vmax=None, wells=True, cbar_label=None):
    """Plot an [ix, iy] array with x horizontal, y vertical, in metres."""
    im = ax.imshow(arr.T, origin="lower", extent=EXT, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    if wells:
        for x, y in WELLS_XY:
            ax.plot(x, y, marker="o", ms=5, mfc="white", mec=INK, mew=1.0)
    ax.set_title(title)
    ax.set_xticks([0, 300, 600]); ax.set_yticks([0, 300, 600])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8)
    if cbar_label:
        cb.ax.set_title(cbar_label, fontsize=8, color=INK2, pad=4)
    return im


def fig_dataset(k, h):
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.2), layout="constrained")
    for c, i in enumerate([0, 1, 2]):
        field(axs[0, c], k[i], f"Sample {i}: conductivity K", wells=True)
        field(axs[1, c], h[i], f"Sample {i}: head H (16x16)", cmap="cividis", cbar_label="m")
    for ax in axs[1]:
        ax.set_xlabel("x (m)")
    for ax in axs[:, 0]:
        ax.set_ylabel("y (m)")
    fig.suptitle("Monte Carlo dataset: random K fields and the steady-state heads they produce "
                 "(left edge 10 m, right edge 9 m, three pumping wells)", fontsize=10.5)
    fig.savefig(OUT / "dataset_samples.png"); plt.close(fig)


def fig_surrogate(model, s):
    kt = torch.as_tensor(s.k_test, dtype=torch.float32)[:, None]
    with torch.no_grad():
        kp, hp = model(kt)
    kp, hp = kp[:, 0].numpy(), hp[:, 0].numpy()
    K = s.k_scaler.inverse; H = s.h_scaler.inverse
    i = 0
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.4), layout="constrained")
    kv = (K(s.k_test[i]).min(), K(s.k_test[i]).max())
    hv = (H(s.h_test[i]).min(), H(s.h_test[i]).max())
    field(axs[0, 0], K(s.k_test[i]), "True K (test sample 0)", vmin=kv[0], vmax=kv[1])
    field(axs[0, 1], K(kp[i]), f"Reconstructed K   R² {field_metrics(s.k_test[i], kp[i])['r2']:.3f}", vmin=kv[0], vmax=kv[1])
    field(axs[0, 2], np.abs(K(kp[i]) - K(s.k_test[i])), "|error| K, this sample", cmap="magma", wells=False)
    field(axs[0, 3], np.mean(np.abs(K(kp) - K(s.k_test)), 0), "Mean |error| K, 518 test samples", cmap="magma", wells=False)
    field(axs[1, 0], H(s.h_test[i]), "True H (solver)", cmap="cividis", vmin=hv[0], vmax=hv[1], cbar_label="m")
    field(axs[1, 1], H(hp[i]), f"Surrogate H   R² {field_metrics(s.h_test[i], hp[i])['r2']:.4f}", cmap="cividis",
          vmin=hv[0], vmax=hv[1], cbar_label="m")
    field(axs[1, 2], np.abs(H(hp[i]) - H(s.h_test[i])), "|error| H, this sample", cmap="magma", wells=False, cbar_label="m")
    field(axs[1, 3], np.mean(np.abs(H(hp) - H(s.h_test)), 0), "Mean |error| H, 518 test samples", cmap="magma",
          wells=False, cbar_label="m")
    fig.suptitle("Forward surrogate (EDCNN, 128-D latent) on held-out data: head errors concentrate at the wells, "
                 "K errors at the domain edges", fontsize=10.5)
    fig.savefig(OUT / "surrogate_test_predictions.png"); plt.close(fig)


def fig_inverse_maps(s, est, inv):
    i = 0
    methods = [("pso_unconstrained", "PSO, unconstrained"), ("pso_regularized", "PSO + latent prior"),
               ("pso_annealed", "PSO + annealed prior"), ("pso_two_stage", "PSO, two-stage"),
               ("gradient_edcnn", "Gradient, latent-mean start")]
    fig, axs = plt.subplots(1, 6, figsize=(22, 4.0), layout="constrained")
    kt = s.k_test[i]
    field(axs[0], kt, "True K (test sample 0)", vmin=0, vmax=1)
    for ax, (m, label) in zip(axs[1:], methods):
        d = inv["per_sample"][m][i]
        field(ax, est[f"est_{m}"][i], f"{label}\nK R² {d['k_r2']:+.2f}   H-MSE {d['h_mse']:.1e}", vmin=0, vmax=1, wells=False)
    fig.suptitle("Inverse modelling: every method matches the observed heads closely, but the recovered K differs widely "
                 "(normalised units, shared colour scale)", fontsize=10.5)
    fig.savefig(OUT / "inverse_estimates_sample0.png"); plt.close(fig)


def fig_inverse_summary(inv):
    order = [("pso_unconstrained", "PSO, unconstrained"), ("gradient_edcnn_randinit", "Gradient, random start"),
             ("pso_regularized", "PSO + latent prior"), ("pso_annealed", "PSO + annealed prior"),
             ("pso_two_stage", "PSO, two-stage"), ("gradient_dual64", "Gradient, 64-D model, mean start"),
             ("gradient_edcnn", "Gradient, 128-D model, mean start")]
    n = inv["n_test_samples"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.35, 1]}, sharey=True)
    y = np.arange(len(order))[::-1]
    lo = -1.0
    for yy, (m, label) in zip(y, order):
        r2 = np.array([d["k_r2"] for d in inv["per_sample"][m]])
        hm = np.array([d["h_mse"] for d in inv["per_sample"][m]])
        shown = np.clip(r2, lo, 1)
        a1.scatter(shown, np.full_like(shown, yy) + np.random.default_rng(1).uniform(-0.12, 0.12, len(r2)),
                   s=16, color=BLUE, alpha=0.45, lw=0)
        mu = r2.mean()
        if mu < lo:
            a1.annotate(f"mean {mu:.1f}  (off scale)", (lo, yy), xytext=(lo + 0.05, yy + 0.28), fontsize=8, color=INK2)
        else:
            a1.plot([mu, mu], [yy - 0.3, yy + 0.3], color=INK, lw=2)
            a1.text(mu, yy + 0.34, f"{mu:+.2f}", ha="center", fontsize=8, color=INK)
        a2.scatter(hm, np.full_like(hm, yy) + np.random.default_rng(2).uniform(-0.12, 0.12, len(hm)),
                   s=16, color=ORANGE, alpha=0.5, lw=0)
        a2.plot([np.median(hm)] * 2, [yy - 0.3, yy + 0.3], color=INK, lw=2)
    a1.axvline(0, color=INK2, lw=0.8, ls=":")
    a1.set_xlim(lo - 0.03, 1); a1.set_yticks(y); a1.set_yticklabels([l for _, l in order])
    a1.set_xlabel("R² of recovered K vs true K  (values below -1 drawn at -1)")
    a1.set_title(f"How well K is recovered ({n} test samples; bar = mean)")
    a2.set_xscale("log"); a2.set_xlabel("Head misfit MSE (normalised)")
    a2.set_title("How well heads are matched (bar = median)")
    for a in (a1, a2):
        a.grid(axis="x", color=GRID, lw=0.8); a.set_axisbelow(True)
        a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    fig.savefig(OUT / "inverse_methods_summary.png"); plt.close(fig)


def fig_identifiability(est, inv, s):
    path = est["path"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
    a1.plot(path[:, 1], path[:, 2], color=BLUE, lw=2, label="gradient path, test sample 0")
    for m, c, lab in [("pso_two_stage", ORANGE, "two-stage PSO end points"), ("pso_annealed", AQUA, "annealed PSO end points")]:
        hm = [d["h_mse"] for d in inv["per_sample"][m]]; r2 = [d["k_r2"] for d in inv["per_sample"][m]]
        a1.scatter(hm, r2, s=22, color=c, alpha=0.75, lw=0, label=lab)
    a1.scatter(path[0, 1], path[0, 2], s=40, color=INK, zorder=5)
    a1.annotate("start: decoder of the\nmean latent vector", (path[0, 1], path[0, 2]), xytext=(8, -26),
                textcoords="offset points", fontsize=8, color=INK2)
    surrogate_err = 2.55e-5
    a1.axvline(surrogate_err, color=INK2, ls="--", lw=1)
    a1.text(surrogate_err * 0.85, 0.72, "surrogate's own\nforward error", fontsize=8, color=INK2, va="top")
    a1.set_xscale("log"); a1.invert_xaxis()
    a1.set_xlabel("Head misfit MSE (normalised, decreasing →)"); a1.set_ylabel("R² of recovered K")
    a1.set_title("K only emerges once heads are matched far below 1e-5")
    a1.set_ylim(-0.45, 0.8); a1.legend(frameon=False, fontsize=8, loc="lower right")

    lv = est["noise_levels_m"] * 100; r2 = est["noise_r2"]; sd = est["noise_r2_std"]
    a2.plot(lv, r2, color=BLUE, lw=2, marker="o", ms=7, mfc=BLUE, mec="white", mew=1.5)
    a2.fill_between(lv, r2 - sd, r2 + sd, color=BLUE, alpha=0.12, lw=0)
    for x, yv in zip(lv, r2):
        a2.text(x, yv + 0.13, f"{yv:+.2f}", ha="center", fontsize=8)
    a2.axhline(0, color=INK2, lw=0.8, ls=":")
    a2.set_xlabel("Gaussian noise added to observed heads, std (cm)")
    a2.set_ylabel("Mean R² of recovered K (± 1 sd)")
    a2.set_title(f"Centimetre-level head noise erases the information ({inv['n_test_samples']} samples)")
    a2.set_ylim(-4.6, 1.0)
    for a in (a1, a2):
        a.grid(color=GRID, lw=0.8); a.set_axisbelow(True)
    fig.savefig(OUT / "identifiability_vs_head_precision.png"); plt.close(fig)


def fig_twin_aquifers(s, est):
    i, j = [int(x) for x in est["nn_pair"]]
    K, H = s.k_scaler.inverse, s.h_scaler.inverse
    ka, kb, ha, hb = K(s.k_test[i]), K(s.k_train[j]), H(s.h_test[i]), H(s.h_train[j])
    fig, axs = plt.subplots(1, 5, figsize=(20, 4.2), layout="constrained")
    kv = (min(ka.min(), kb.min()), max(ka.max(), kb.max())); hv = (min(ha.min(), hb.min()), 10)
    field(axs[0], ka, "Aquifer A: K", vmin=kv[0], vmax=kv[1])
    field(axs[1], kb, f"Aquifer B: K   (R² vs A {field_metrics(ka, kb)['r2']:+.2f})", vmin=kv[0], vmax=kv[1])
    field(axs[2], ha, "Aquifer A: heads", cmap="cividis", vmin=hv[0], vmax=hv[1], cbar_label="m")
    field(axs[3], hb, "Aquifer B: heads", cmap="cividis", vmin=hv[0], vmax=hv[1], cbar_label="m")
    d = hb - ha
    field(axs[4], d, f"B − A heads   (RMSE {np.sqrt(np.mean(d**2))*100:.1f} cm)", cmap="RdBu_r",
          vmin=-np.abs(d).max(), vmax=np.abs(d).max(), cbar_label="m", wells=False)
    med = np.median(est["nn_k_r2"])
    fig.suptitle("Two aquifers from the dataset itself (no neural network involved): near-identical heads, unrelated "
                 f"conductivity. Across all 518 test samples, the nearest-head neighbour has median K R² {med:+.2f}.",
                 fontsize=10.5)
    fig.savefig(OUT / "same_heads_different_aquifers.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    k, h = load_raw(args.data)
    s = make_splits(k, h)
    model = load_edcnn("weights/edcnn_128d.pth")
    est = np.load("results/inversion_estimates.npz")
    inv = json.loads(Path("results/inversion.json").read_text())
    fig_dataset(k, h)
    fig_surrogate(model, s)
    fig_inverse_maps(s, est, inv)
    fig_inverse_summary(inv)
    fig_identifiability(est, inv, s)
    fig_twin_aquifers(s, est)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
