"""Stand-alone synthetic data generator (finite differences).

The results in this repository were obtained on the lab's dataset, generated
with Prof. Aatish Anshuman's meshfree radial-basis-function (RBF) solver,
which is not redistributed here. This module is an independent, simpler
re-implementation of the same problem so that the pipeline can be run end to
end without that dataset:

* domain 600 m x 600 m, 31 x 31 nodes (dx = dy = 20 m)
* steady state  d/dx(T dh/dx) + d/dy(T dh/dy) = q,  T = 10 K
* h = 10 m on the left edge, h = 9 m on the right edge, no-flow top / bottom
* three pumping wells at (100, 450), (300, 115), (500, 400) m with rates
  1000, 5000, 2000 (divided by the cell area)
* K: FFT Gaussian random field with power-law spectrum |k|^(-3.5/2),
  scaled x500 + 100; fields with any K <= 0 are rejected
* heads are down-sampled 31x31 -> 16x16 with cubic spline zoom

It uses a 5-point finite-volume stencil with harmonic-mean face
transmissivities instead of RBF operators, so heads agree with the lab data
in character (gradient, well drawdowns) but not to solver precision.

    python -m gwsurrogate.simulate --n 500 --out data/synthetic
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import zoom

L = 600.0
N = 31
DX = L / (N - 1)
WELLS_XY = [(100.0, 450.0), (300.0, 115.0), (500.0, 400.0)]
WELL_Q = np.array([1000.0, 5000.0, 2000.0])
H_LEFT, H_RIGHT = 10.0, 9.0


def gaussian_random_field(seed: int, n: int = N, alpha: float = 3.5, scale: float = 500.0, mean: float = 100.0):
    """FFT Gaussian random field indexed [ix, iy]."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(f, f, indexing="ij")
    kmag = np.hypot(kx, ky)
    amp = np.zeros_like(kmag)
    amp[kmag > 0] = kmag[kmag > 0] ** (-alpha / 2)
    noise = np.fft.fft2(rng.standard_normal((n, n)))
    return np.fft.ifft2(noise * amp).real * scale + mean


def _harmonic(a, b):
    return 2 * a * b / (a + b)


def solve_heads(k: np.ndarray) -> np.ndarray:
    """Steady-state heads (31x31, indexed [ix, iy]) for a K field."""
    n = k.shape[0]
    t = 10.0 * k
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []
    rhs = np.zeros(n * n)

    wells = {(int(round(x / DX)), int(round(y / DX))): q / (DX * DX) for (x, y), q in zip(WELLS_XY, WELL_Q)}

    for i in range(n):
        for j in range(n):
            p = idx[i, j]
            if i == 0 or i == n - 1:  # Dirichlet: left / right
                rows.append(p); cols.append(p); vals.append(1.0)
                rhs[p] = H_LEFT if i == 0 else H_RIGHT
                continue
            diag = 0.0
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if jj < 0 or jj >= n:  # no-flow top / bottom: no flux through the edge
                    continue
                c = _harmonic(t[i, j], t[ii, jj]) / DX**2
                rows.append(p); cols.append(idx[ii, jj]); vals.append(c)
                diag -= c
            rows.append(p); cols.append(p); vals.append(diag)
            rhs[p] = wells.get((i, j), 0.0)

    a = sp.csr_matrix((vals, (rows, cols)), shape=(n * n, n * n))
    return spla.spsolve(a, rhs).reshape(n, n)


def generate(n_samples: int, seed0: int = 0, max_tries: int = 100_000):
    ks, hs = [], []
    seed = seed0
    while len(ks) < n_samples and seed < seed0 + max_tries:
        k = gaussian_random_field(seed)
        seed += 1
        if np.any(k <= 0):
            continue
        h = solve_heads(k)
        ks.append(k)
        hs.append(zoom(h, 0.5))
    return np.stack(ks), np.stack(hs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = ap.parse_args()
    k, h = generate(args.n, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "Problem1-k_fields_HR_.npy", k)
    np.save(args.out / "Problem1-heads_HR_.npy", h)
    print(f"saved {len(k)} samples to {args.out}  K{k.shape}  H{h.shape}")
    print(f"K mean {k.mean():.1f} std {k.std():.1f} | H min {h.min():.2f} max {h.max():.2f} mean {h.mean():.3f}")


if __name__ == "__main__":
    main()
