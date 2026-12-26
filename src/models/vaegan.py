"""VAE-GAN for 64x64 RGB images in [0, 1] (Milestone 2, step 4), written from scratch.

Three networks are trained together: the encoder and the decoder of a VAE, and a
discriminator that learns to tell TRAIN images from images made by the decoder.

Two sizes of encoder and decoder are available:
  "m1"        the unchanged Milestone 1 VAE (src/models/vae.py)
  "residual"  deeper residual networks; the code z also enters every decoder block
Two discriminators:
  "dcgan"     the network of slide 32: four 4x4 convolutions with stride 2, one linear layer
  "residual"  residual blocks, spectral normalisation and a minibatch-spread channel

Nothing here is pretrained.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from src.models.vae import VAE

PIXELS = 3 * 64 * 64  # colour values of one image; the loss is written per colour value


# ---------------------------------------------------------------- encoder and decoder

class DownBlock(nn.Module):
    """Residual block that halves the size: skip path + two 3x3 convolutions."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.BatchNorm2d(c_in), nn.ReLU(), nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(), nn.Conv2d(c_out, c_out, 3, 1, 1), nn.AvgPool2d(2))
        self.skip = nn.Sequential(nn.AvgPool2d(2), nn.Conv2d(c_in, c_out, 1))

    def forward(self, x):
        return self.main(x) + self.skip(x)


class ResidualEncoder(nn.Module):
    """64 -> 32 -> 16 -> 8 -> 4; outputs the mean and the log-variance of every latent number."""

    def __init__(self, latent_dim: int, ch: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, ch, 3, 1, 1), DownBlock(ch, ch * 2), DownBlock(ch * 2, ch * 4),
            DownBlock(ch * 4, ch * 8), DownBlock(ch * 8, ch * 16), nn.BatchNorm2d(ch * 16), nn.ReLU())
        self.fc_mu = nn.Linear(ch * 16 * 16, latent_dim)
        self.fc_logvar = nn.Linear(ch * 16 * 16, latent_dim)

    def forward(self, x):
        h = self.conv(x * 2 - 1).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h).clamp(-12, 6)


class CodeNorm(nn.Module):
    """Batch normalisation whose scale and shift are computed from the code z."""

    def __init__(self, channels: int, latent_dim: int):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels, affine=False)
        self.scale, self.shift = nn.Linear(latent_dim, channels), nn.Linear(latent_dim, channels)
        for layer in (self.scale, self.shift):  # starts as a plain batch normalisation
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, z):
        return self.norm(x) * (1 + self.scale(z)[:, :, None, None]) + self.shift(z)[:, :, None, None]


class UpBlock(nn.Module):
    """Residual block that doubles the size."""

    def __init__(self, c_in: int, c_out: int, latent_dim: int):
        super().__init__()
        self.norm1, self.conv1 = CodeNorm(c_in, latent_dim), nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False)
        self.norm2, self.conv2 = CodeNorm(c_out, latent_dim), nn.Conv2d(c_out, c_out, 3, 1, 1)
        self.skip = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x, z):
        h = F.interpolate(F.relu(self.norm1(x, z)), scale_factor=2, mode="nearest")
        h = self.conv2(F.relu(self.norm2(self.conv1(h), z)))
        return h + self.skip(F.interpolate(x, scale_factor=2, mode="nearest"))


class ResidualDecoder(nn.Module):
    """Code -> 4x4 -> 8 -> 16 -> 32 -> 64 x 64 image in [0, 1]."""

    def __init__(self, latent_dim: int, ch: int = 32):
        super().__init__()
        self.ch = ch
        self.fc = nn.Linear(latent_dim, ch * 16 * 16)
        self.blocks = nn.ModuleList([
            UpBlock(ch * 16, ch * 8, latent_dim), UpBlock(ch * 8, ch * 4, latent_dim),
            UpBlock(ch * 4, ch * 2, latent_dim), UpBlock(ch * 2, ch, latent_dim)])
        self.out = nn.Sequential(nn.BatchNorm2d(ch), nn.ReLU(), nn.Conv2d(ch, 3, 3, 1, 1), nn.Sigmoid())

    def forward(self, z):
        h = self.fc(z).view(-1, self.ch * 16, 4, 4)
        for block in self.blocks:
            h = block(h, z)
        return self.out(h)


def build_vae(model_cfg: dict) -> VAE:
    """The encoder-decoder pair named by `architecture` (default: the Milestone 1 VAE)."""
    latent_dim = int(model_cfg["latent_dim"])
    architecture = model_cfg.get("architecture", "m1")
    vae = VAE(latent_dim)
    if architecture == "residual":
        ch = int(model_cfg.get("channels", 32))
        vae.encoder, vae.decoder = ResidualEncoder(latent_dim, ch), ResidualDecoder(latent_dim, ch)
    elif architecture != "m1":
        raise ValueError(f"unknown architecture '{architecture}'; choose 'm1' or 'residual'")
    return vae


# ---------------------------------------------------------------- discriminators

class DCGANDiscriminator(nn.Module):
    """Slide 32: conv 4x4 stride 2 with LeakyReLU, 64 -> 32 -> 16 -> 8 -> 4, then one number.

    The output is the logit; P(real) is its sigmoid. `spectral` limits how fast the output
    can change, which keeps the discriminator from becoming too strong.
    """

    def __init__(self, spectral: bool = False, ch: int = 64):
        super().__init__()
        wrap = spectral_norm if spectral else (lambda layer: layer)
        sizes = [3, ch, ch * 2, ch * 4, ch * 8]
        self.blocks = nn.ModuleList(
            nn.Sequential(wrap(nn.Conv2d(a, b, 4, 2, 1)), nn.LeakyReLU(0.2)) for a, b in zip(sizes, sizes[1:]))
        self.head = wrap(nn.Linear(ch * 8 * 16, 1))

    def forward(self, x):
        """Return the logits (B,) and the features of every block."""
        features, h = [], x * 2 - 1
        for block in self.blocks:
            h = block(h)
            features.append(h)
        return self.head(h.flatten(1)).squeeze(1), features


class JudgeBlock(nn.Module):
    """Residual block without batch normalisation, with optional spectral normalisation."""

    def __init__(self, c_in: int, c_out: int, wrap, down: bool = True, first: bool = False):
        super().__init__()
        self.first, self.down = first, down
        self.conv1 = wrap(nn.Conv2d(c_in, c_out, 3, 1, 1))
        self.conv2 = wrap(nn.Conv2d(c_out, c_out, 3, 1, 1))
        self.skip = wrap(nn.Conv2d(c_in, c_out, 1))

    def forward(self, x):
        h = x if self.first else F.leaky_relu(x, 0.2)
        h = self.conv2(F.leaky_relu(self.conv1(h), 0.2))
        out = h + self.skip(x)
        return F.avg_pool2d(out, 2) if self.down else out


class ResidualDiscriminator(nn.Module):
    """Residual network. One extra channel holds the spread of the
    features over a small group of images: a collapsed generator has a small spread, so the
    discriminator can see mode collapse and punish it."""

    def __init__(self, ch: int = 32, group: int = 4, spectral: bool = True):
        super().__init__()
        wrap = spectral_norm if spectral else (lambda layer: layer)
        self.group = group
        self.blocks = nn.ModuleList([
            JudgeBlock(3, ch, wrap, first=True), JudgeBlock(ch, ch * 2, wrap), JudgeBlock(ch * 2, ch * 4, wrap),
            JudgeBlock(ch * 4, ch * 8, wrap)])
        self.last = JudgeBlock(ch * 8 + 1, ch * 16, wrap, down=False)
        self.head = wrap(nn.Linear(ch * 16, 1))

    def _spread(self, h):
        b, c, height, width = h.shape
        g = self.group if b % self.group == 0 else b
        # Neighbours form a group, so a batch of real images is never mixed with generated ones.
        s = h.view(-1, g, c, height, width).float()
        s = (s.var(dim=1, unbiased=False) + 1e-8).sqrt().mean(dim=(1, 2, 3))  # one value per group
        return s.repeat_interleave(g).view(b, 1, 1, 1).expand(b, 1, height, width).to(h.dtype)

    def forward(self, x):
        features, h = [], x * 2 - 1
        for block in self.blocks:
            h = block(h)
            features.append(h)
        h = F.leaky_relu(self.last(torch.cat([h, self._spread(h)], dim=1)), 0.2)
        return self.head(h.sum(dim=(2, 3))).squeeze(1), features


def build_discriminator(cfg: dict) -> nn.Module:
    name = cfg["architecture"]
    if name == "dcgan":
        return DCGANDiscriminator(spectral=bool(cfg.get("spectral_norm", False)))
    if name == "residual":
        return ResidualDiscriminator(int(cfg.get("channels", 32)), spectral=bool(cfg.get("spectral_norm", True)))
    raise ValueError(f"unknown discriminator '{name}'; choose 'dcgan' or 'residual'")


# ---------------------------------------------------------------- codes of new images

class RunningGaussian(nn.Module):
    """Mean and covariance of the latest mean codes, kept up to date during training.

    Step 3 makes new images from a Gaussian fitted to the TRAIN codes. With this class the
    discriminator judges images made in the same way, and not images from N(0, I), which is
    not where the codes lie.
    """

    def __init__(self, latent_dim: int, decay: float = 0.99, refresh: int = 25):
        super().__init__()
        self.decay, self.refresh = decay, refresh
        self.register_buffer("mean", torch.zeros(latent_dim, dtype=torch.float64))
        self.register_buffer("second", torch.eye(latent_dim, dtype=torch.float64))
        self.register_buffer("cholesky", torch.eye(latent_dim, dtype=torch.float64))
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(self, codes: torch.Tensor) -> None:
        x = codes.detach().double()
        self.mean.lerp_(x.mean(0), 1 - self.decay)
        self.second.lerp_(x.T @ x / len(x), 1 - self.decay)
        self.updates += 1
        if int(self.updates) % self.refresh == 0:
            covariance = self.second - torch.outer(self.mean, self.mean)
            small = 1e-4 * covariance.diagonal().mean() * torch.eye(len(covariance), device=x.device, dtype=x.dtype)
            factor, info = torch.linalg.cholesky_ex(covariance + small)
            if int(info) == 0:  # otherwise the last valid factor stays
                self.cholesky.copy_(factor)

    @torch.no_grad()
    def sample(self, n: int) -> torch.Tensor:
        eps = torch.randn(n, len(self.mean), device=self.mean.device, dtype=torch.float64)
        return (self.mean + eps @ self.cholesky.T).float()


# ---------------------------------------------------------------- augmentation and losses

def draw_augmentation(n: int, device, strength: str = "full") -> dict:
    """Random numbers of one differentiable augmentation per image (Zhao et al., 2020).

    "light"   keeps the shifts, uses 40 % of the colour changes and leaves the cutout out;
    "colour"  is "light" without the shifts.
    Random shifts make the discriminator slow to learn, colour changes do not
    (results/tables/vaegan_discriminator_check.csv).
    """
    if strength not in ("full", "light", "colour"):
        raise ValueError(f"unknown augmentation strength '{strength}'; choose 'full', 'light' or 'colour'")
    reach = 0 if strength == "colour" else 8
    k = 1.0 if strength == "full" else 0.4
    unit = lambda: 2 * torch.rand(n, 1, 1, 1, device=device) - 1  # noqa: E731  uniform in [-1, 1]
    cutout = torch.randint(0, 65, (n, 2), device=device)
    return {"brightness": 0.5 * k * unit(), "saturation": 1 + k * unit(), "contrast": 1 + 0.5 * k * unit(),
            "shift": torch.randint(-reach, reach + 1, (n, 2), device=device),
            "cutout": cutout if strength == "full" else torch.full_like(cutout, 500)}  # 500: outside the image


def augment(x: torch.Tensor, t: dict | None) -> torch.Tensor:
    """Colour change, shift by up to 8 pixels and (full strength) a 31 x 31 cutout, on images in [0, 1].

    The discriminator only ever sees augmented images, real ones and generated ones alike, so
    it cannot memorise the 11,700 TRAIN images. The gradient passes through to the decoder.
    """
    if t is None:
        return x
    x = x * 2 - 1
    n, _, h, w = x.shape
    x = x + t["brightness"]
    x = (x - x.mean(1, keepdim=True)) * t["saturation"] + x.mean(1, keepdim=True)
    x = (x - x.mean((1, 2, 3), keepdim=True)) * t["contrast"] + x.mean((1, 2, 3), keepdim=True)
    rows = torch.arange(h, device=x.device).view(1, h, 1)
    cols = torch.arange(w, device=x.device).view(1, 1, w)
    source_r = (rows + t["shift"][:, 0].view(n, 1, 1)).clamp(-1, h) + 1  # +1: zero border
    source_c = (cols + t["shift"][:, 1].view(n, 1, 1)).clamp(-1, w) + 1
    x = F.pad(x, (1, 1, 1, 1))[torch.arange(n, device=x.device).view(n, 1, 1), :, source_r, source_c]
    x = x.permute(0, 3, 1, 2).contiguous()
    centre_r, centre_c = t["cutout"][:, 0].view(n, 1, 1), t["cutout"][:, 1].view(n, 1, 1)
    hole = ((rows - centre_r).abs() < h // 4) & ((cols - centre_c).abs() < w // 4)
    return (x * (~hole).unsqueeze(1).to(x.dtype) + 1) / 2


def discriminator_loss(kind: str, real, rebuilt, new) -> torch.Tensor:
    """Error in separating real from generated logits; rebuilds and new images count half each."""
    if kind == "bce":
        return F.softplus(-real).mean() + 0.5 * (F.softplus(rebuilt).mean() + F.softplus(new).mean())
    if kind == "hinge":
        return F.relu(1 - real).mean() + 0.5 * (F.relu(1 + rebuilt).mean() + F.relu(1 + new).mean())
    raise ValueError(f"unknown adversarial loss '{kind}'; choose 'bce' or 'hinge'")


def adversarial_loss(kind: str, rebuilt, new) -> torch.Tensor:
    """What the decoder is trained for: the discriminator should call its images real."""
    if kind == "bce":  # the non-saturating form: -log P(real)
        return 0.5 * (F.softplus(-rebuilt).mean() + F.softplus(-new).mean())
    if kind == "hinge":
        return -0.5 * (rebuilt.mean() + new.mean())
    raise ValueError(f"unknown adversarial loss '{kind}'; choose 'bce' or 'hinge'")


def r1_penalty(disc: nn.Module, real: torch.Tensor) -> torch.Tensor:
    """Squared length of the gradient of the logit at real images (Mescheder et al., 2018).

    A discriminator that changes steeply around the TRAIN images is punished. This stops it from
    winning too early without limiting every layer, as spectral normalisation does.
    """
    real = real.detach().requires_grad_(True)
    gradient, = torch.autograd.grad(disc(real)[0].sum(), real, create_graph=True)
    return gradient.square().sum(dim=(1, 2, 3)).mean()


def feature_loss(real_features, rebuilt_features) -> torch.Tensor:
    """Mean absolute difference between the discriminator features of an image and its rebuild
    (the learned similarity of Larsen et al., 2016). The discriminator is trained from scratch."""
    return sum((a.detach() - b).abs().mean() for a, b in zip(real_features, rebuilt_features)) / len(real_features)
