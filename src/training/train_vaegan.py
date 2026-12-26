"""Milestone 2, step 4: train the VAE together with a discriminator (VAE-GAN).

    python -m src.training.train_vaegan --config configs/vaegan/<run>.yaml

One training step has two turns on the same batch of TRAIN images:

  turn 1  the discriminator learns to separate real images from rebuilds and from new images
          (codes from N(0, I), or from the running Gaussian of the codes: `new_codes`);
  turn 2  its weights are frozen, and the encoder and the decoder are updated.

Loss of the encoder and the decoder, for one colour value (12,288 per image):

  [ reconstruction + beta * KL ] / 12,288  +  lambda_adv * adversarial  +  lambda_feat * feature

The bracket is exactly the Milestone 1 loss (Gaussian likelihood). No pretrained network is used
in any loss. InceptionV3 is used only to measure FID, which never produces a gradient.

The weights that are evaluated and kept are a running average (EMA) of the trained weights. The
checkpoint with the lowest FID against TRAIN is kept as <run>_best.pt. VAL is used for the
reconstruction error only, and TEST is never loaded here.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.dataset import load_npz, to_tensor
from src.models.latent_gaussian import fit_gaussian
from src.models.metrics import evaluate_vae
from src.models.vae import vae_loss
from src.models.vaegan import (
    PIXELS, RunningGaussian, adversarial_loss, augment, build_discriminator, build_vae, discriminator_loss,
    draw_augmentation, feature_loss, r1_penalty,
)
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.predictions import require_filled_predictions
from src.utils.run_record import RunRecord
from src.utils.test_gate import sha256_file


class TrainFid:
    """FID against TRAIN with torch-fidelity. The TRAIN features are stored once; the name of the
    store contains a hash of the images, so another dataset can never reuse them."""

    def __init__(self, x_train: np.ndarray, cache: str = "data/cache/fidelity", cuda: bool = True):
        self.reference, self.cache, self.cuda = x_train, cache, cuda
        self.name = "train_" + hashlib.sha256(x_train.tobytes()).hexdigest()[:16]
        Path(cache).mkdir(parents=True, exist_ok=True)

    def __call__(self, images: np.ndarray, kid: bool = False) -> dict:
        from torch_fidelity import calculate_metrics

        from src.evaluation.generation import _UInt8Images
        m = calculate_metrics(
            input1=_UInt8Images(images), input2=_UInt8Images(self.reference), input2_cache_name=self.name,
            cache_root=self.cache, fid=True, kid=kid, kid_subset_size=1000, cuda=self.cuda, batch_size=128,
            save_cpu_ram=True, verbose=False)
        out = {"fid": float(m["frechet_inception_distance"])}
        if kid:
            out.update(kid=float(m["kernel_inception_distance_mean"]), kid_std=float(m["kernel_inception_distance_std"]))
        return out


def rate_factor(step: int, steps: int, decay_from: float) -> float:
    """1 until `decay_from` (a share of all steps), then a straight line down to 0.05 at the end."""
    start = decay_from * steps
    return 1.0 if step < start else 1.0 - 0.95 * (step - start) / max(1.0, steps - start)


@torch.no_grad()
def update_average(average: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for a, p in zip(average.parameters(), model.parameters()):
        a.lerp_(p, 1 - decay)
    for a, b in zip(average.buffers(), model.buffers()):  # batch-normalisation statistics
        a.copy_(b)


@torch.no_grad()
def to_uint8(vae, codes: torch.Tensor, device, batch: int = 250) -> np.ndarray:
    return torch.cat([vae.decode(c.to(device)).float().mul(255).round().byte().permute(0, 2, 3, 1).cpu()
                      for c in codes.split(batch)]).numpy()


@torch.no_grad()
def spread_of(images: np.ndarray, n: int = 256) -> float:
    """Mean pixel RMSE between different images. A collapsed generator gives a value near 0."""
    x = torch.from_numpy(images[:n]).float().flatten(1) / 255
    d = torch.cdist(x, x) / x.shape[1] ** 0.5
    return float(d.sum() / (len(x) * (len(x) - 1)))


def evaluate(vae, x_train: torch.Tensor, x_val: torch.Tensor, cfg: dict, fid: TrainFid | None, seed: int) -> tuple[dict, np.ndarray]:
    """VAL reconstruction, and FID of new images from the Gaussian fitted to the TRAIN codes."""
    device = x_train.device
    val = evaluate_vae(vae, x_val, float(cfg["objective"]["sigma2"]), seed=int(cfg["seed"]))
    with torch.no_grad():
        val["mean_code_mse"] = sum((vae.decode(vae.encode(b)[0]) - b).square().sum().item()
                                   for b in x_val.split(250)) / x_val.numel()
        codes = torch.cat([vae.encode(b)[0] for b in x_train.split(250)]).float().cpu().numpy()
    gaussian = fit_gaussian(codes, "full")
    n = int(cfg["evaluation"]["fid_samples"])
    images = to_uint8(vae, gaussian.sample(n, torch.Generator().manual_seed(seed)), device)
    val.pop("kl_per_dim")
    val["sample_spread"] = spread_of(images)
    if fid is not None:
        val["fid_fitted_gaussian"] = fid(images)["fid"]
    return val, images


def save_weights(path: Path, vae, step: int, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": vae.state_dict(), "step": step, "metrics": metrics}, tmp)
    tmp.replace(path)


def train(cfg: dict, data=None, device: str | None = None, use_fid: bool = True) -> dict:
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed, run_id = int(cfg["seed"]), cfg["run_name"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    objective, adv, tr, ev, out = (cfg[k] for k in ("objective", "adversarial", "training", "evaluation", "output"))
    data = data or load_npz(cfg["data_file"])
    x_uint8 = data.split("train")[0]
    x_train, x_val = to_tensor(x_uint8, device), to_tensor(data.split("val")[0], device)
    fid = TrainFid(x_uint8, cuda=device.type == "cuda") if use_fid else None

    vae = build_vae(cfg["model"]).to(device)
    if cfg["model"].get("start_from"):
        start = torch.load(cfg["model"]["start_from"], map_location=device, weights_only=False)
        vae.load_state_dict(start["model"])
    use_gan = bool(adv["enabled"])
    disc = build_discriminator(adv["discriminator"]).to(device) if use_gan else torch.nn.Identity()
    vae, disc = vae.to(memory_format=torch.channels_last), disc.to(memory_format=torch.channels_last)  # faster
    average = copy.deepcopy(vae).requires_grad_(False).eval()
    betas = tuple(tr["betas"])
    opt_vae = torch.optim.Adam(vae.parameters(), lr=float(tr["learning_rate"]), betas=betas, fused=device.type == "cuda")
    opt_disc = torch.optim.Adam(disc.parameters(), lr=float(tr["discriminator_learning_rate"]), betas=betas,
                                fused=device.type == "cuda") if use_gan else None
    new_codes = adv.get("new_codes", "prior")
    if new_codes not in ("prior", "fitted"):
        raise ValueError("adversarial.new_codes must be 'prior' or 'fitted'")
    parts = {"vae": vae, "average": average, "disc": disc}
    if new_codes == "fitted":
        parts["codes"] = RunningGaussian(vae.latent_dim).to(device)
    everything = torch.nn.ModuleDict(parts)

    checkpoints = Path(out["checkpoint_dir"])
    last, best_path = checkpoints / f"{run_id}_last.pt", checkpoints / f"{run_id}_best.pt"
    record = RunRecord(out["run_record_dir"], run_id, config=cfg, seed=seed, kind="vae_gan" if use_gan else "vae_control")
    record.data["config"] = cfg  # a resumed run may have a larger step budget
    record.data["parameters"] = {
        "encoder": sum(p.numel() for p in vae.encoder.parameters()),
        "decoder": sum(p.numel() for p in vae.decoder.parameters()),
        "discriminator": sum(p.numel() for p in disc.parameters())}
    step, history, snapshots, best = 0, [], [], float("inf")
    if last.exists():
        info = load_checkpoint(last, everything, opt_vae, map_location=device)
        step, extra = info["step"], info["extra"]
        history, snapshots, best = extra["history"], extra["snapshots"], extra["best"]
        if use_gan:
            opt_disc.load_state_dict(extra["opt_disc"])
        print(f"resumed {run_id} from step {step}", flush=True)

    steps, batch, n = int(tr["max_steps"]), int(tr["batch_size"]), len(x_train)
    per_epoch = n // batch  # the incomplete last batch of an epoch is left out
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if device.type == "cuda" and tr.get("amp", True) \
        else contextlib.nullcontext
    kind, w_adv, w_feat = adv["loss"], float(adv["lambda_adv"]), float(adv["lambda_feature"])
    beta, sigma2, use_augment = float(objective["beta"]), float(objective["sigma2"]), bool(adv["augment"])
    strength, d_steps = adv.get("augment_strength", "full"), int(tr.get("discriminator_steps", 1))
    r1_gamma, r1_every = float(adv.get("r1_gamma", 0)), int(adv.get("r1_every", 16))
    last_penalty = torch.zeros((), device=device)
    decay, sums, count = float(tr["ema_decay"]), {}, 0
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()

    def log(**values):
        for key, value in values.items():
            sums[key] = sums.get(key, 0.0) + value.detach().float()

    vae.train()
    disc.train()
    started = time.time()
    try:
        while step < steps:
            factor = rate_factor(step, steps, float(tr.get("decay_from", 1.0)))
            for optimizer, key in ((opt_vae, "learning_rate"), (opt_disc, "discriminator_learning_rate")):
                if optimizer is not None:
                    optimizer.param_groups[0]["lr"] = float(tr[key]) * factor
            epoch, number = divmod(step, per_epoch)
            order = torch.randperm(n, generator=torch.Generator().manual_seed(seed * 100003 + epoch))
            x = x_train[order[number * batch:(number + 1) * batch].to(device)].contiguous(memory_format=torch.channels_last)
            if tr["horizontal_flip"]:
                x = torch.where(torch.rand(batch, 1, 1, 1, device=device) < 0.5, x.flip(-1), x)

            with amp():
                mu, logvar = vae.encode(x)
            mu, logvar = mu.float(), logvar.float()
            z = vae.reparameterize(mu, logvar)
            if use_gan:  # rebuilds and new images share one batch, so they share its statistics
                if new_codes == "fitted":
                    everything["codes"].update(mu)
                    z_new = everything["codes"].sample(batch)
                else:
                    z_new = torch.randn_like(z)
                with amp():
                    made = vae.decode(torch.cat([z, z_new])).float()
                rebuilt, new = made[:batch], made[batch:]
            else:
                with amp():
                    rebuilt = vae.decode(z).float()

            if use_gan:  # ---- turn 1: the discriminator, once or several times
                for turn in range(d_steps):
                    if turn == 0:
                        real, fake = x, made.detach()
                    else:  # further steps see other TRAIN images and freshly generated images
                        real = x_train[torch.randint(0, n, (batch,), device=device)].contiguous(memory_format=torch.channels_last)
                        with torch.no_grad(), amp():
                            other = vae.reparameterize(*(v.float() for v in vae.encode(real)))
                            fake = vae.decode(torch.cat([other, torch.randn_like(other)])).float()
                    t = [draw_augmentation(batch, device, strength) if use_augment else None for _ in range(3)]
                    with amp():
                        logits, _ = disc(torch.cat([augment(real, t[0]), augment(fake[:batch], t[1]), augment(fake[batch:], t[2])]))
                    real_l, rebuilt_l, new_l = logits.float().split(batch)
                    loss_d = discriminator_loss(kind, real_l, rebuilt_l, new_l)
                    opt_disc.zero_grad(set_to_none=True)
                    loss_d.backward()
                    if r1_gamma > 0 and turn == 0 and step % r1_every == 0:  # every few steps, with a weight that makes up for it
                        penalty = r1_penalty(disc, augment(real, t[0]))
                        (0.5 * r1_gamma * r1_every * penalty).backward()
                        last_penalty = penalty.detach()
                    opt_disc.step()
                log(r1=last_penalty, d_loss=loss_d, p_real=torch.sigmoid(real_l).mean(), p_rebuilt=torch.sigmoid(rebuilt_l).mean(),
                    p_new=torch.sigmoid(new_l).mean(),
                    d_accuracy=((real_l > 0).float().mean() + 0.5 * ((rebuilt_l < 0).float().mean() + (new_l < 0).float().mean())) / 2)

            # ---- turn 2: the encoder and the decoder
            _, recon, kl = vae_loss(rebuilt, x, mu, logvar, beta, sigma2)
            loss = (recon + beta * kl) / PIXELS
            if use_gan:
                disc.requires_grad_(False)
                t_new = draw_augmentation(batch, device, strength) if use_augment else None
                t_pair = draw_augmentation(batch, device, strength) if use_augment else None  # same for image and rebuild
                with amp():
                    logits, features = disc(torch.cat([augment(rebuilt, t_pair), augment(new, t_new)]))
                    with torch.no_grad():
                        _, target = disc(augment(x, t_pair))
                logits = logits.float()
                loss_a = adversarial_loss(kind, logits[:batch], logits[batch:])
                loss_f = feature_loss([f.float() for f in target], [f[:batch].float() for f in features])
                loss = loss + w_adv * loss_a + w_feat * loss_f
                disc.requires_grad_(True)
                log(adversarial=loss_a, feature=loss_f)
            opt_vae.zero_grad(set_to_none=True)
            loss.backward()
            opt_vae.step()
            log(recon=recon, kl=kl)
            step += 1
            count += 1
            update_average(average, vae, min(decay, (1 + step) / (10 + step)))

            if step % int(ev["every_steps"]) == 0 or step == steps:
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {step}")
                record.add_time(time.time() - started)  # evaluation is not counted as training time
                metrics, images = evaluate(average, x_train, x_val, cfg, fid, seed * 1000 + 1)
                history.append({"step": step, **{k: float(v) / count for k, v in sums.items()},
                                **{f"val_{k}" if k in ("mse_per_pixel", "mean_code_mse", "recon", "kl", "neg_elbo", "active_units")
                                   else k: v for k, v in metrics.items()}})
                if use_gan:  # memorising discriminator: VAL images get a much lower P(real) than TRAIN images
                    with torch.no_grad(), amp():
                        t_val = draw_augmentation(len(x_val), device, strength) if use_augment else None
                        logits = torch.cat([disc(b)[0] for b in augment(x_val, t_val).split(batch)])
                    history[-1]["p_val"] = float(torch.sigmoid(logits.float()).mean())
                sums, count = {}, 0
                snapshots.append(images[:8])
                score = metrics.get("fid_fitted_gaussian", metrics["neg_elbo"])
                if score < best:
                    best = score
                    save_weights(best_path, average, step, metrics)
                save_checkpoint(last, everything, opt_vae, step, extra={
                    "history": history, "snapshots": snapshots, "best": best,
                    "opt_disc": opt_disc.state_dict() if use_gan else None}, epoch=step // per_epoch)
                record.data["history"] = history
                if device.type == "cuda":
                    record.set_peak_mem(torch.cuda.max_memory_allocated() / 2**20)
                record.save()
                h = history[-1]
                print(f"[{run_id}] {step}/{steps} " + " ".join(
                    f"{k}={h[k]:.4g}" for k in ("fid_fitted_gaussian", "val_mean_code_mse", "val_kl", "sample_spread", "d_loss",
                                                "d_accuracy", "adversarial", "feature") if k in h)
                    + f" time={record.data['train_time_s']:.0f}s", flush=True)
                started = time.time()
    except BaseException as error:
        record.data["error"] = repr(error)
        record.data["history"] = history
        record.finish("interrupted" if isinstance(error, KeyboardInterrupt) else "failed")
        raise

    # Final numbers: of the kept checkpoint, not of the last step.
    state = torch.load(best_path, map_location=device, weights_only=False)
    record.update_metrics({**state["metrics"], "best_step": state["step"], "training_steps": step})
    record.data["history"] = history
    record.data["checkpoint_sha256"] = {best_path.name: sha256_file(best_path)}
    train_time = record.data["train_time_s"]
    record.finish("finished")
    record.data["train_time_s"] = train_time
    record.save()
    np.savez_compressed(checkpoints / f"{run_id}_snapshots.npz", images=np.stack(snapshots), steps=[h["step"] for h in history])
    return record.data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--no-fid", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.max_steps:
        cfg["training"]["max_steps"] = args.max_steps
    require_filled_predictions("results/predictions.md", ("Discriminator",))
    record = train(cfg, use_fid=not args.no_fid)
    print(json.dumps({k: v for k, v in record["metrics"].items()}, indent=1))


if __name__ == "__main__":
    main()
