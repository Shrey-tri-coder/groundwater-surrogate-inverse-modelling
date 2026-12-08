"""Latent-space inverse modelling: estimate K from observed heads H.

The trained surrogate is frozen. We search the latent vector z so that
``decode_h(z)`` reproduces the observed head field, then report
``decode_k(z)`` as the conductivity estimate.

Two families of search are implemented, mirroring the internship work:

1. ``gradient_inversion`` - Adam on z through the differentiable H decoder.
2. ``pso_inversion``      - Particle Swarm Optimisation over z, in four
   variants that were developed one after another:

   =================  ======================================================
   ``unconstrained``  Particles start at N(0, 2^2), no prior, no bounds.
                      Fits H, but drifts into regions where the sigmoid K
                      decoder saturates -> blocky 0/1 fields (K R^2 << 0).
   ``regularized``    Particles start from the encoder's latent
                      distribution (mean / std over the training set); a
                      Mahalanobis-style prior penalty lambda*||(z-mu)/sigma||^2
                      with fixed lambda = 0.05; positions clipped to mu+-3 sigma;
                      inertia decays 0.9 -> 0.4.
   ``annealed``       As ``regularized`` but lambda anneals 0.05 -> 0.0005.
   ``two_stage``      Stage 1 (120 it): lambda = 0.05, w = 0.7 to anchor the
                      swarm on the latent manifold. Hand-off: personal / global
                      bests are re-scored and velocities re-kicked. Stage 2
                      (180 it): lambda = 0.001, w = 0.6 to chase the H match.
   =================  ======================================================

Every variant drives the head misfit to ~1e-5 (normalised units) while the
recovered K stays close to uncorrelated with the truth: many K fields map to
practically the same H. That non-identifiability is the main finding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch

Decoder = Callable[[torch.Tensor], torch.Tensor]


@dataclass
class InversionResult:
    z: torch.Tensor
    k_est: np.ndarray
    h_fit: np.ndarray
    h_mse: float
    history: list[float] = field(default_factory=list)


# --------------------------------------------------------------------------
# Gradient-based search
# --------------------------------------------------------------------------
def gradient_inversion(
    decode_h: Decoder,
    decode_k: Decoder,
    h_obs: torch.Tensor,
    latent_dim: int,
    steps: int = 1500,
    lr: float = 0.01,
    z0: torch.Tensor | None = None,
    seed: int | None = 0,
) -> InversionResult:
    """Adam on z, minimising MSE(decode_h(z), h_obs). ``h_obs``: (1, 1, 16, 16)."""
    if seed is not None:
        torch.manual_seed(seed)
    device = h_obs.device
    z = (z0.clone() if z0 is not None else torch.randn(1, latent_dim, device=device)).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    history = []
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.mean((decode_h(z) - h_obs) ** 2)
        loss.backward()
        opt.step()
        history.append(loss.item())
    with torch.no_grad():
        h_fit = decode_h(z)
        k_est = decode_k(z)
        h_mse = torch.mean((h_fit - h_obs) ** 2).item()
    return InversionResult(z.detach(), k_est.squeeze().cpu().numpy(), h_fit.squeeze().cpu().numpy(), h_mse, history)


# --------------------------------------------------------------------------
# Particle Swarm Optimisation
# --------------------------------------------------------------------------
@dataclass
class PSOConfig:
    variant: str = "two_stage"  # unconstrained | regularized | annealed | two_stage
    n_particles: int = 150
    iters: int = 300
    c1: float = 1.5
    c2: float = 1.5
    # regularized / annealed
    w_start: float = 0.9
    w_end: float = 0.4
    lambda_start: float = 0.05
    lambda_end: float = 0.0005
    clip_sigma: float = 3.0
    # unconstrained
    w_const: float = 0.7
    init_scale: float = 2.0
    # two_stage
    stage1_iters: int = 120
    w1: float = 0.7
    w2: float = 0.6
    lambda_stage1: float = 0.05
    lambda_stage2: float = 0.001
    kick_std: float = 0.75

    def schedule(self, it: int) -> tuple[float, float]:
        """(inertia w, prior weight lambda) at iteration ``it``."""
        frac = it / max(self.iters - 1, 1)
        if self.variant == "unconstrained":
            return self.w_const, 0.0
        if self.variant == "regularized":
            return self.w_start - (self.w_start - self.w_end) * frac, self.lambda_start
        if self.variant == "annealed":
            return (
                self.w_start - (self.w_start - self.w_end) * frac,
                self.lambda_start - (self.lambda_start - self.lambda_end) * frac,
            )
        if self.variant == "two_stage":
            return (self.w1, self.lambda_stage1) if it < self.stage1_iters else (self.w2, self.lambda_stage2)
        raise ValueError(f"unknown PSO variant {self.variant!r}")


VARIANTS = ("unconstrained", "regularized", "annealed", "two_stage")


@torch.no_grad()
def pso_inversion(
    decode_h: Decoder,
    decode_k: Decoder,
    h_obs: torch.Tensor,
    z_mean: torch.Tensor,
    z_std: torch.Tensor,
    cfg: PSOConfig | None = None,
    seed: int | None = 0,
) -> InversionResult:
    """PSO over the latent space. ``z_mean`` / ``z_std``: encoder statistics on the training set."""
    cfg = cfg or PSOConfig()
    if seed is not None:
        torch.manual_seed(seed)
    device = h_obs.device
    n, d = cfg.n_particles, z_mean.numel()
    target = h_obs.expand(n, -1, -1, -1)
    constrained = cfg.variant != "unconstrained"

    if constrained:
        pos = z_mean + z_std * torch.randn(n, d, device=device)
        lo, hi = z_mean - cfg.clip_sigma * z_std, z_mean + cfg.clip_sigma * z_std
    else:
        pos = cfg.init_scale * torch.randn(n, d, device=device)
    vel = torch.zeros_like(pos)

    def score(p: torch.Tensor, lam: float) -> torch.Tensor:
        s = torch.mean((decode_h(p) - target) ** 2, dim=(1, 2, 3))
        if lam > 0:
            s = s + lam * torch.mean(((p - z_mean) / z_std) ** 2, dim=1)
        return s

    pbest, pbest_s = pos.clone(), torch.full((n,), float("inf"), device=device)
    gbest, gbest_s = pos[0].clone(), float("inf")
    history = []

    for it in range(cfg.iters):
        w, lam = cfg.schedule(it)

        if cfg.variant == "two_stage" and it == cfg.stage1_iters:
            # Hand-off: forget stage-1 memory (scored under the old lambda) and kick.
            pbest_s = score(pos, lam)
            pbest = pos.clone()
            i = int(torch.argmin(pbest_s))
            gbest, gbest_s = pbest[i].clone(), pbest_s[i].item()
            vel = torch.randn_like(vel) * cfg.kick_std * z_std

        s = score(pos, lam)
        better = s < pbest_s
        pbest_s[better] = s[better]
        pbest[better] = pos[better]
        i = int(torch.argmin(pbest_s))
        if pbest_s[i].item() < gbest_s:
            gbest, gbest_s = pbest[i].clone(), pbest_s[i].item()

        r1, r2 = torch.rand_like(pos), torch.rand_like(pos)
        vel = w * vel + cfg.c1 * r1 * (pbest - pos) + cfg.c2 * r2 * (gbest - pos)
        pos = pos + vel
        if constrained:
            pos = torch.clamp(pos, lo, hi)

        history.append(torch.mean((decode_h(gbest[None]) - h_obs) ** 2).item())

    z = gbest[None]
    h_fit, k_est = decode_h(z), decode_k(z)
    return InversionResult(
        z, k_est.squeeze().cpu().numpy(), h_fit.squeeze().cpu().numpy(),
        torch.mean((h_fit - h_obs) ** 2).item(), history,
    )


@torch.no_grad()
def latent_stats(encode: Callable[[torch.Tensor], torch.Tensor], k_train: torch.Tensor, batch: int = 256):
    """Per-dimension mean and std of the encoder output over the training set."""
    zs = torch.cat([encode(k_train[i : i + batch]) for i in range(0, len(k_train), batch)])
    return zs.mean(0), zs.std(0).clamp(min=1e-4)
