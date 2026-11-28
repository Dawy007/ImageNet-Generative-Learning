"""VAL metrics for the six VAE runs (Table 1.2). The SAME reconstruction metric
(MSE per pixel on [0,1] images) is used for every run so runs are comparable."""
from __future__ import annotations

import torch

from src.models.vae import kl_per_dim

ACTIVE_THRESHOLD = 0.01


@torch.no_grad()
def evaluate_vae(
    model,
    x,
    sigma2: float,
    batch_size: int = 256,
    seed: int = 0,
    reconstruction_likelihood: str = "gaussian",
    laplace_scale: float = 1.0,
) -> dict:
    """x: float tensor (N,3,64,64) in [0,1] on the model's device.

    Reports pixel MSE, the configured likelihood's reconstruction term, KL,
    its beta=1 negative ELBO (up to constants), active units, and KL per dim.
    A fixed seed makes the sampled-z reconstruction repeatable.
    """
    was_training = model.training
    model.eval()
    mus, sse, absolute_error, kls, n = [], 0.0, 0.0, [], 0
    gen_devices = [x.device] if x.device.type == "cuda" else []
    with torch.random.fork_rng(devices=gen_devices):
        torch.manual_seed(seed)
        for i in range(0, x.shape[0], batch_size):
            xb = x[i:i + batch_size]
            mu, logvar = model.encode(xb)
            z = model.reparameterize(mu, logvar)
            xh = model.decode(z)
            sse += (xh - xb).pow(2).sum().item()
            absolute_error += (xh - xb).abs().sum().item()
            kls.append(kl_per_dim(mu, logvar).cpu())
            mus.append(mu.cpu())
            n += xb.shape[0]
    if was_training:
        model.train()
    mu_all = torch.cat(mus)
    kl_dim = torch.cat(kls).mean(0)  # mean KL per latent dimension, nats
    n_pix = x.shape[1] * x.shape[2] * x.shape[3]
    mse_pp = sse / (n * n_pix)
    if reconstruction_likelihood == "gaussian":
        recon = sse / n / (2.0 * sigma2)
    elif reconstruction_likelihood == "laplace":
        if laplace_scale <= 0:
            raise ValueError("laplace_scale must be positive")
        recon = absolute_error / n / laplace_scale
    elif reconstruction_likelihood == "mse":
        recon = sse / n
    else:
        raise ValueError(
            "reconstruction_likelihood must be 'gaussian', 'laplace', or 'mse'"
        )
    kl = kl_dim.sum().item()
    active = int((mu_all.var(dim=0, unbiased=False) > ACTIVE_THRESHOLD).sum().item())
    return {
        "mse_per_pixel": mse_pp, "recon": recon, "kl": kl,
        "neg_elbo": recon + kl,  # beta = 1
        "active_units": active, "kl_per_dim": kl_dim.tolist(),
    }
