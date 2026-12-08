"""Train the EDCNN surrogate.

Loss = alpha * MSE(K_hat, K) + beta * MSE(H_hat, H), with alpha = 1, beta = 5
(the forward-head branch is weighted up because the heads are what the
inverse step has to match). Adam (lr 1e-3), batch 32, ReduceLROnPlateau
(factor 0.5, patience 50) on validation loss, up to 1,000 epochs, stopping
early if the validation head MSE reaches 1e-5 (the target set by the
supervisor). The checkpoint with the lowest validation loss is kept.

    python -m gwsurrogate.train --data data --epochs 1000 --out weights/edcnn_retrained.pth
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from .data import load_raw, loaders, make_splits
from .models import EDCNN


def train_edcnn(
    data_dir="data",
    epochs: int = 1000,
    alpha: float = 1.0,
    beta: float = 5.0,
    lr: float = 1e-3,
    batch_size: int = 32,
    target_h_mse: float = 1e-5,
    out: str | Path = "weights/edcnn_retrained.pth",
    seed: int = 0,
    log_every: int = 25,
):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k, h = load_raw(data_dir)
    splits = make_splits(k, h)
    train_dl, val_dl, _ = loaders(splits, batch_size)

    model = EDCNN(h_output_size=tuple(h.shape[1:])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=50)
    mse = nn.MSELoss()

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    hist = {"train_loss": [], "val_loss": [], "val_h_mse": []}
    best = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for kb, hb in train_dl:
            kb, hb = kb.to(device), hb.to(device)
            opt.zero_grad()
            kp, hp = model(kb)
            loss = alpha * mse(kp, kb) + beta * mse(hp, hb)
            loss.backward()
            opt.step()
            tot += loss.item()
        train_loss = tot / len(train_dl)

        model.eval()
        vl = vh = 0.0
        with torch.no_grad():
            for kb, hb in val_dl:
                kb, hb = kb.to(device), hb.to(device)
                kp, hp = model(kb)
                lh = mse(hp, hb)
                vl += (alpha * mse(kp, kb) + beta * lh).item()
                vh += lh.item()
        val_loss, val_h = vl / len(val_dl), vh / len(val_dl)
        sched.step(val_loss)

        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        hist["val_h_mse"].append(val_h)
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), out)
        if epoch == 1 or epoch % log_every == 0:
            print(f"epoch {epoch:4d} | train {train_loss:.6f} | val {val_loss:.6f} | val H-MSE {val_h:.2e} "
                  f"| lr {opt.param_groups[0]['lr']:.1e}")
        if val_h <= target_h_mse:
            print(f"target H-MSE {target_h_mse} reached at epoch {epoch}")
            break

    out.with_suffix(".history.json").write_text(json.dumps(hist))
    return model, hist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--out", default="weights/edcnn_retrained.pth")
    args = ap.parse_args()
    train_edcnn(args.data, epochs=args.epochs, beta=args.beta, out=args.out)


if __name__ == "__main__":
    main()
