"""Fast checks that run without the lab dataset (pytest -q)."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gwsurrogate.inverse import VARIANTS, PSOConfig, gradient_inversion, latent_stats, pso_inversion  # noqa: E402
from gwsurrogate.metrics import field_metrics  # noqa: E402
from gwsurrogate.models import EDCNN, DualDecoderCNN, count_parameters, load_dual_decoder, load_edcnn  # noqa: E402
from gwsurrogate.simulate import generate  # noqa: E402


def test_shapes_and_parameter_counts():
    k = torch.rand(4, 1, 31, 31)
    kh, hh = EDCNN()(k)
    assert kh.shape == (4, 1, 31, 31) and hh.shape == (4, 1, 16, 16)
    z, kh, hh = DualDecoderCNN()(k)
    assert z.shape == (4, 64) and kh.shape == (4, 1, 31, 31) and hh.shape == (4, 1, 16, 16)
    assert count_parameters(EDCNN()) == 478_210
    assert count_parameters(DualDecoderCNN()) == 304_818


def test_released_checkpoints_load():
    load_edcnn(str(ROOT / "weights/edcnn_128d.pth"))
    load_dual_decoder(str(ROOT / "weights/dual_decoder_64d.pth"))


def test_simulator_physics():
    k, h = generate(3, seed0=0)
    assert k.shape == (3, 31, 31) and h.shape == (3, 16, 16)
    assert (k > 0).all()
    assert np.allclose(h[:, 0, :], 10.0) and np.allclose(h[:, -1, :], 9.0)  # Dirichlet edges
    assert h.min() < 9.0  # pumping wells draw the head below the right boundary


def test_inversion_runs_and_fits():
    torch.manual_seed(0)
    model = EDCNN().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    k = torch.rand(64, 1, 31, 31)
    z_mean, z_std = latent_stats(model.encode, k)
    with torch.no_grad():
        h_obs = model.decode_h(z_mean[None] + 0.5 * z_std[None])
    for v in VARIANTS:
        r = pso_inversion(model.decode_h, model.decode_k, h_obs, z_mean, z_std, PSOConfig(variant=v, n_particles=20, iters=30, stage1_iters=10))
        assert r.k_est.shape == (31, 31) and np.isfinite(r.h_mse)
    r = gradient_inversion(model.decode_h, model.decode_k, h_obs, 128, steps=200, z0=z_mean[None])
    assert r.history[-1] < r.history[0]


def test_metrics():
    t = np.arange(10.0)
    assert field_metrics(t, t)["r2"] == 1.0
    assert abs(field_metrics(t, np.full(10, t.mean()))["r2"]) < 1e-12
