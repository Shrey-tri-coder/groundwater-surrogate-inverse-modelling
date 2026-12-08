"""Dataset loading, normalisation and the fixed train / validation / test split.

The Monte Carlo dataset (5,175 samples) is produced by the lab's meshfree RBF
groundwater-flow solver; see ``data/README.md`` for how to obtain it, or use
``gwsurrogate.simulate`` to generate a comparable synthetic set yourself.

Files expected in ``data_dir``:

* ``Problem1-k_fields_HR_.npy``  (N, 31, 31)  hydraulic conductivity K
* ``Problem1-heads_HR_.npy``     (N, 16, 16)  hydraulic head H [m]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

K_FILE = "Problem1-k_fields_HR_.npy"
H_FILE = "Problem1-heads_HR_.npy"
SEED = 42


def load_raw(data_dir: str | Path = "data") -> tuple[np.ndarray, np.ndarray]:
    data_dir = Path(data_dir)
    k = np.load(data_dir / K_FILE)
    h = np.load(data_dir / H_FILE)
    if len(k) != len(h):
        raise ValueError(f"K has {len(k)} samples but H has {len(h)}")
    return k, h


@dataclass
class MinMax:
    """Global min-max scaler (one min / max over the whole array)."""

    lo: float
    hi: float

    @classmethod
    def fit(cls, x: np.ndarray) -> "MinMax":
        return cls(float(np.min(x)), float(np.max(x)))

    def transform(self, x):
        return (x - self.lo) / (self.hi - self.lo)

    def inverse(self, x):
        return x * (self.hi - self.lo) + self.lo

    @property
    def span(self) -> float:
        return self.hi - self.lo


@dataclass
class Splits:
    k_train: np.ndarray
    h_train: np.ndarray
    k_val: np.ndarray
    h_val: np.ndarray
    k_test: np.ndarray
    h_test: np.ndarray
    k_scaler: MinMax
    h_scaler: MinMax


def make_splits(k: np.ndarray, h: np.ndarray, normalise: bool = True, seed: int = SEED) -> Splits:
    """80 / 10 / 10 split, identical to the one used to train ``weights/edcnn_128d.pth``.

    With 5,175 samples this gives 4,140 / 517 / 518.
    """
    k_scaler, h_scaler = MinMax.fit(k), MinMax.fit(h)
    if normalise:
        k, h = k_scaler.transform(k), h_scaler.transform(h)
    k_tr, k_tmp, h_tr, h_tmp = train_test_split(k, h, test_size=0.2, random_state=seed)
    k_va, k_te, h_va, h_te = train_test_split(k_tmp, h_tmp, test_size=0.5, random_state=seed)
    return Splits(k_tr, h_tr, k_va, h_va, k_te, h_te, k_scaler, h_scaler)


class FieldPairs(Dataset):
    """(K, H) pairs as float32 tensors with a channel axis: (1, 31, 31), (1, 16, 16)."""

    def __init__(self, k: np.ndarray, h: np.ndarray):
        self.k = torch.as_tensor(k, dtype=torch.float32).unsqueeze(1)
        self.h = torch.as_tensor(h, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.k)

    def __getitem__(self, idx):
        return self.k[idx], self.h[idx]


def loaders(splits: Splits, batch_size: int = 32) -> tuple[DataLoader, DataLoader, DataLoader]:
    return (
        DataLoader(FieldPairs(splits.k_train, splits.h_train), batch_size=batch_size, shuffle=True),
        DataLoader(FieldPairs(splits.k_val, splits.h_val), batch_size=batch_size),
        DataLoader(FieldPairs(splits.k_test, splits.h_test), batch_size=batch_size),
    )


def describe(k: np.ndarray, h: np.ndarray) -> dict:
    """Summary statistics reported in the README."""

    def stats(x):
        return {
            "shape": list(x.shape),
            "min": float(x.min()),
            "max": float(x.max()),
            "mean": float(x.mean()),
            "std": float(x.std()),
            "has_nan": bool(np.isnan(x).any()),
            "has_inf": bool(np.isinf(x).any()),
        }

    return {"K": stats(k), "H": stats(h)}
