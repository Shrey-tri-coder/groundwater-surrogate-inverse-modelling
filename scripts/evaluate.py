"""Evaluate the released checkpoints and write results/metrics.json.

    python scripts/evaluate.py --data data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gwsurrogate.data import describe, load_raw, make_splits  # noqa: E402
from gwsurrogate.metrics import field_metrics  # noqa: E402
from gwsurrogate.models import count_parameters, load_dual_decoder, load_edcnn  # noqa: E402


@torch.no_grad()
def predict_edcnn(model, k):
    kp, hp = model(torch.as_tensor(k, dtype=torch.float32)[:, None])
    return kp[:, 0].numpy(), hp[:, 0].numpy()


@torch.no_grad()
def predict_dual(model, k):
    _, kp, hp = model(torch.as_tensor(k, dtype=torch.float32)[:, None])
    return kp[:, 0].numpy(), hp[:, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--out", default="results/metrics.json")
    args = ap.parse_args()

    k, h = load_raw(args.data)
    s = make_splits(k, h, normalise=True)
    raw = make_splits(k, h, normalise=False)
    out = {"dataset": describe(k, h), "split_sizes": {"train": len(s.k_train), "val": len(s.k_val), "test": len(s.k_test)}}

    # ---- EDCNN (128-D, normalised units, trained on the train split only) ----
    edcnn = load_edcnn(f"{args.weights}/edcnn_128d.pth")
    res = {"params": count_parameters(edcnn), "latent_dim": 128, "trained_on": "train split (4,140)", "splits": {}}
    for name, kk, hh in [("train", s.k_train, s.h_train), ("val", s.k_val, s.h_val), ("test", s.k_test, s.h_test)]:
        kp, hp = predict_edcnn(edcnn, kk)
        res["splits"][name] = {
            "K_normalised": field_metrics(kk, kp),
            "H_normalised": field_metrics(hh, hp),
            "K_physical": field_metrics(s.k_scaler.inverse(kk), s.k_scaler.inverse(kp)),
            "H_physical_m": field_metrics(s.h_scaler.inverse(hh), s.h_scaler.inverse(hp)),
        }
    out["edcnn_128d"] = res

    # ---- DualDecoderCNN (64-D, physical units, trained on all 5,175 samples) ----
    dual = load_dual_decoder(f"{args.weights}/dual_decoder_64d.pth")
    res = {"params": count_parameters(dual), "latent_dim": 64,
           "trained_on": "all 5,175 samples (no hold-out); metrics are in-sample", "splits": {}}
    for name, kk, hh in [("all", k, h), ("test_indices", raw.k_test, raw.h_test)]:
        kp, hp = predict_dual(dual, kk)
        res["splits"][name] = {"K_physical": field_metrics(kk, kp), "H_physical_m": field_metrics(hh, hp)}
    out["dual_decoder_64d"] = res

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))

    t = out["edcnn_128d"]["splits"]["test"]
    a = out["dual_decoder_64d"]["splits"]["all"]
    print(f"EDCNN-128 test : K R2 {t['K_normalised']['r2']:.4f} | H R2 {t['H_normalised']['r2']:.4f} "
          f"| H RMSE {t['H_physical_m']['rmse']:.4f} m")
    print(f"Dual-64  all   : K R2 {a['K_physical']['r2']:.4f} | H R2 {a['H_physical_m']['r2']:.4f} "
          f"| H RMSE {a['H_physical_m']['rmse']:.4f} m")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
