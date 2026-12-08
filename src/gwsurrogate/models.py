"""Neural surrogates for steady-state groundwater flow.

Two encoder / dual-decoder architectures were built during the internship.
Both map a hydraulic-conductivity field K to a latent vector z, and decode z
twice: once back to K (autoencoder branch) and once to the hydraulic-head
field H (forward-surrogate branch). Sharing z is what makes inverse modelling
possible: search z so that decoder_h(z) matches observed heads, then read the
conductivity estimate from decoder_k(z).

* ``EDCNN``          - 128-D latent, max-pool encoder, sigmoid decoders,
                       trained on min-max normalised data with a held-out
                       test split. 478,210 parameters.
* ``DualDecoderCNN`` - 64-D latent, strided-conv encoder with BatchNorm and
                       LeakyReLU, trained on raw (physical-unit) data.
                       304,818 parameters.

Layer names match the original training code, so the released checkpoints in
``weights/`` load with ``load_state_dict`` directly.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

K_SHAPE = (31, 31)
H_SHAPE = (16, 16)


# --------------------------------------------------------------------------
# EDCNN (128-D latent)
# --------------------------------------------------------------------------
class Encoder(nn.Module):
    """31x31 K field -> 128-D latent vector."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 31 -> 15
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 15 -> 7
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 7 * 7, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.flatten(self.encoder(x)))


class _UpDecoder(nn.Module):
    """Latent -> (32, s, s) -> two 2x transposed convs -> sigmoid -> resize."""

    def __init__(self, seed_size: int, output_size: tuple[int, int], latent_dim: int = 128):
        super().__init__()
        self.seed_size = seed_size
        self.output_size = tuple(output_size)
        self.fc = nn.Linear(latent_dim, 32 * seed_size * seed_size)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=2, stride=2),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(-1, 32, self.seed_size, self.seed_size)
        x = self.decoder(x)
        return F.interpolate(x, size=self.output_size, mode="bilinear", align_corners=False)


class KDecoder(_UpDecoder):
    """128-D latent -> 31x31 K (7 -> 28 -> bilinear 31)."""

    def __init__(self, latent_dim: int = 128):
        super().__init__(seed_size=7, output_size=K_SHAPE, latent_dim=latent_dim)


class HDecoder(_UpDecoder):
    """128-D latent -> 16x16 H (4 -> 16)."""

    def __init__(self, output_size: tuple[int, int] = H_SHAPE, latent_dim: int = 128):
        super().__init__(seed_size=4, output_size=output_size, latent_dim=latent_dim)


class EDCNN(nn.Module):
    """Encoder-dual-decoder CNN with a 128-D latent space.

    Expects min-max normalised K in [0, 1] of shape (N, 1, 31, 31) and
    returns ``(k_hat, h_hat)`` with shapes (N, 1, 31, 31) and (N, 1, 16, 16),
    both in normalised units.
    """

    latent_dim = 128

    def __init__(self, h_output_size: tuple[int, int] = H_SHAPE):
        super().__init__()
        self.encoder = Encoder(self.latent_dim)
        self.decoder_k = KDecoder(self.latent_dim)
        self.decoder_h = HDecoder(h_output_size, self.latent_dim)

    def encode(self, k: torch.Tensor) -> torch.Tensor:
        return self.encoder(k)

    def decode_k(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder_k(z)

    def decode_h(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder_h(z)

    def forward(self, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(k)
        return self.decoder_k(z), self.decoder_h(z)


# --------------------------------------------------------------------------
# DualDecoderCNN (64-D latent)
# --------------------------------------------------------------------------
class DualDecoderCNN(nn.Module):
    """Encoder-dual-decoder CNN with a 64-D latent space.

    K is replicate-padded from 31x31 to 32x32 so that three stride-2 convs
    give a clean 4x4 bottleneck; the K decoder output is cropped back to
    31x31. Works in physical units (K in m/day-like units, H in metres).
    ``forward`` returns ``(z, k_hat, h_hat)``.
    """

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 8 -> 4
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, latent_dim),
        )
        self.decoder_k = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 8
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 16
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),  # 32
        )
        self.decoder_h = nn.Sequential(
            nn.Linear(latent_dim, 64 * 4 * 4),
            nn.ReLU(),
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 8
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 16
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, stride=1, padding=1),  # 16
        )

    def encode(self, k: torch.Tensor) -> torch.Tensor:
        return self.encoder(F.pad(k, (0, 1, 0, 1), mode="replicate"))

    def decode_k(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder_k(z)[:, :, : K_SHAPE[0], : K_SHAPE[1]]

    def decode_h(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder_h(z)

    def forward(self, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(k)
        return z, self.decode_k(z), self.decode_h(z)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_edcnn(path: str, device: str | torch.device = "cpu") -> EDCNN:
    model = EDCNN()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


def load_dual_decoder(path: str, device: str | torch.device = "cpu") -> DualDecoderCNN:
    model = DualDecoderCNN()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
