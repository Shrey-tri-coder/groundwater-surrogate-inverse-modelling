"""Run every inverse-modelling method on held-out test samples.

Writes results/inversion.json and results/inversion_estimates.npz (used by
scripts/make_figures.py). All K / H metrics are in normalised units.

    python scripts/run_inversion.py --data data --samples 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gwsurrogate.data import load_raw, make_splits  # noqa: E402
from gwsurrogate.inverse import VARIANTS, PSOConfig, gradient_inversion, latent_stats, pso_inversion  # noqa: E402
from gwsurrogate.metrics import field_metrics  # noqa: E402
from gwsurrogate.models import load_dual_decoder, load_edcnn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--restarts", type=int, default=6, help="independent PSO runs on test sample 0")
    args = ap.parse_args()

    k, h = load_raw(args.data)
    s = make_splits(k, h)
    raw = make_splits(k, h, normalise=False)
    model = load_edcnn(f"{args.weights}/edcnn_128d.pth")
    for p in model.parameters():
        p.requires_grad_(False)
    z_mean, z_std = latent_stats(model.encode, torch.as_tensor(s.k_train, dtype=torch.float32)[:, None])

    methods = [f"pso_{v}" for v in VARIANTS] + ["gradient_edcnn_randinit", "gradient_edcnn", "gradient_dual64_randinit", "gradient_dual64"]
    per_sample = {m: [] for m in methods}
    estimates = {m: [] for m in methods}
    histories = {}

    dual = load_dual_decoder(f"{args.weights}/dual_decoder_64d.pth")
    for p in dual.parameters():
        p.requires_grad_(False)
    zd_mean, _ = latent_stats(dual.encode, torch.as_tensor(raw.k_train, dtype=torch.float32)[:, None])

    def record(m, i, r, k_est_n, h_mse_n):
        per_sample[m].append({"idx": i, "h_mse": h_mse_n, **{f"k_{a}": b for a, b in field_metrics(s.k_test[i], k_est_n).items()}})
        estimates[m].append(k_est_n)
        if i == 0:
            histories[m] = r.history

    for i in range(args.samples):
        k_true = s.k_test[i]
        h_obs = torch.as_tensor(s.h_test[i], dtype=torch.float32)[None, None]
        for v in VARIANTS:
            r = pso_inversion(model.decode_h, model.decode_k, h_obs, z_mean, z_std, PSOConfig(variant=v), seed=i)
            per_sample[f"pso_{v}"].append({"idx": i, "h_mse": r.h_mse, **{f"k_{a}": b for a, b in field_metrics(k_true, r.k_est).items()}})
            estimates[f"pso_{v}"].append(r.k_est)
            if i == 0:
                histories[f"pso_{v}"] = r.history

        # gradient search on the 128-D EDCNN: z0 ~ N(0, I) (as first tried) vs z0 = encoder latent mean
        for m, z0 in (("gradient_edcnn_randinit", None), ("gradient_edcnn", z_mean[None])):
            r = gradient_inversion(model.decode_h, model.decode_k, h_obs, 128, steps=1500, lr=0.01, z0=z0, seed=i)
            record(m, i, r, r.k_est, r.h_mse)

        # gradient search on the 64-D model (physical units); metrics mapped to normalised units
        h_obs_raw = torch.as_tensor(raw.h_test[i], dtype=torch.float32)[None, None]
        for m, z0 in (("gradient_dual64_randinit", None), ("gradient_dual64", zd_mean[None])):
            r = gradient_inversion(dual.decode_h, dual.decode_k, h_obs_raw, 64, steps=1500, lr=0.01, z0=z0, seed=i)
            record(m, i, r, s.k_scaler.transform(r.k_est), r.h_mse / s.h_scaler.span**2)
        print(f"sample {i}: " + "  ".join(f"{m}: R2={per_sample[m][-1]['k_r2']:+.3f}" for m in methods))

    summary = {}
    for m in methods:
        r2 = np.array([d["k_r2"] for d in per_sample[m]])
        hm = np.array([d["h_mse"] for d in per_sample[m]])
        summary[m] = {"k_r2_mean": float(r2.mean()), "k_r2_std": float(r2.std()), "k_r2_max": float(r2.max()),
                      "k_r2_min": float(r2.min()), "h_mse_median": float(np.median(hm)), "h_mse_max": float(hm.max())}

    # ---- non-uniqueness probe 1: independent PSO restarts on one sample ----
    h0 = torch.as_tensor(s.h_test[0], dtype=torch.float32)[None, None]
    restarts = [pso_inversion(model.decode_h, model.decode_k, h0, z_mean, z_std, PSOConfig(variant="two_stage"), seed=100 + j)
                for j in range(args.restarts)]
    rk = np.stack([r.k_est for r in restarts])
    pair_r2 = [field_metrics(rk[a], rk[b])["r2"] for a in range(len(rk)) for b in range(len(rk)) if a != b]
    restart_info = {"h_mse": [r.h_mse for r in restarts],
                    "k_r2_vs_truth": [field_metrics(s.k_test[0], r.k_est)["r2"] for r in restarts],
                    "pairwise_k_r2_mean": float(np.mean(pair_r2))}

    # ---- non-uniqueness probe 2: nearest neighbour in head space, inside the dataset ----
    htr = s.h_train.reshape(len(s.h_train), -1)
    nn_info = []
    for i in range(len(s.k_test)):
        d = np.mean((htr - s.h_test[i].ravel()) ** 2, axis=1)
        j = int(np.argmin(d))
        nn_info.append((float(d[j]), field_metrics(s.k_test[i], s.k_train[j])["r2"], j))
    nn_arr = np.array([(a, b) for a, b, _ in nn_info])
    nn_summary = {"h_mse_median": float(np.median(nn_arr[:, 0])), "k_r2_median": float(np.median(nn_arr[:, 1])),
                  "k_r2_mean": float(nn_arr[:, 1].mean())}

    # ---- how precise must the heads be? gradient search (latent-mean start) under head noise ----
    noise_levels_m = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04]
    rng = np.random.default_rng(0)
    noise = {}
    for sigma in noise_levels_m:
        r2s, fits = [], []
        for i in range(args.samples):
            h_noisy = s.h_test[i] + rng.normal(0, sigma / s.h_scaler.span, s.h_test[i].shape)
            h_obs = torch.as_tensor(h_noisy, dtype=torch.float32)[None, None]
            r = gradient_inversion(model.decode_h, model.decode_k, h_obs, 128, steps=1500, lr=0.01, z0=z_mean[None], seed=i)
            r2s.append(field_metrics(s.k_test[i], r.k_est)["r2"])
            fits.append(r.h_mse)
        noise[str(sigma)] = {"k_r2_mean": float(np.mean(r2s)), "k_r2_std": float(np.std(r2s)), "h_mse_median": float(np.median(fits))}
        print(f"head noise {sigma*100:.2f} cm -> K R2 {np.mean(r2s):+.3f} +- {np.std(r2s):.3f}")

    # ---- K recovery along one gradient path (test sample 0) ----
    h0n = torch.as_tensor(s.h_test[0], dtype=torch.float32)[None, None]
    z = z_mean[None].clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.01)
    path = []
    for t in range(1, 5001):
        opt.zero_grad()
        loss = torch.mean((model.decode_h(z) - h0n) ** 2)
        loss.backward()
        opt.step()
        if t % 10 == 0 or t < 10:
            with torch.no_grad():
                path.append((t, loss.item(), field_metrics(s.k_test[0], model.decode_k(z).squeeze().numpy())["r2"]))

    out = {"n_test_samples": args.samples, "units": "normalised [0,1]", "summary": summary, "per_sample": per_sample,
           "pso_restarts_sample0": restart_info, "head_space_nearest_neighbour": nn_summary,
           "head_noise_sensitivity_gradient": {"noise_std_m": noise_levels_m, "results": noise}}
    Path("results").mkdir(exist_ok=True)
    Path("results/inversion.json").write_text(json.dumps(out, indent=2))
    best_nn = int(np.argmin(nn_arr[:, 0]))
    np.savez_compressed(
        "results/inversion_estimates.npz",
        **{f"est_{m}": np.stack(estimates[m]) for m in methods},
        **{f"hist_{m}": np.array(v) for m, v in histories.items()},
        path=np.array(path), noise_levels_m=np.array(noise_levels_m),
        noise_r2=np.array([noise[str(x)]["k_r2_mean"] for x in noise_levels_m]),
        noise_r2_std=np.array([noise[str(x)]["k_r2_std"] for x in noise_levels_m]),
        restarts_k=rk, restarts_h_mse=np.array(restart_info["h_mse"]),
        nn_h_mse=nn_arr[:, 0], nn_k_r2=nn_arr[:, 1], nn_pair=np.array([best_nn, nn_info[best_nn][2]]),
    )
    print(json.dumps(summary, indent=2))
    print("restarts:", restart_info)
    print("head-space NN:", nn_summary)


if __name__ == "__main__":
    main()
