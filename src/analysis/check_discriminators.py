"""Step 4 diagnosis: how fast does a discriminator learn when the generator stands still?

    python -m src.analysis.check_discriminators --run vaegan_t6_r1

New discriminators are trained for 250 steps on TRAIN images against images of one frozen decoder.
The table results/tables/vaegan_discriminator_check.csv holds the share of correct answers at the
start and at the end (50 % is guessing). It explains why trials 5 and 6 failed.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
import yaml

from src.analysis.generate_images import load_vae
from src.data.dataset import load_npz, to_tensor
from src.models.vaegan import augment, build_discriminator, discriminator_loss, draw_augmentation

VARIANTS = (("residual", False, 2e-4, "full", "bce"), ("residual", True, 2e-4, "full", "hinge"), ("dcgan", True, 2e-4, "full", "hinge"),
            ("dcgan", False, 2e-4, "full", "bce"), ("residual", True, 8e-4, "full", "hinge"), ("dcgan", True, 8e-4, "full", "hinge"),
            ("residual", True, 2e-4, "light", "hinge"), ("dcgan", True, 2e-4, "light", "hinge"),
            ("residual", True, 2e-4, "colour", "hinge"), ("dcgan", True, 2e-4, "colour", "hinge"))


def learning_speed(vae, x_train, architecture, spectral, lr, strength, loss, steps=250, batch=64) -> tuple[float, float]:
    device = x_train.device
    torch.manual_seed(0)
    disc = build_discriminator({"architecture": architecture, "spectral_norm": spectral}).to(device)
    optimizer = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.0, 0.99))
    correct = []
    for _ in range(steps):
        real = x_train[torch.randint(0, len(x_train), (batch,), device=device)]
        with torch.no_grad():
            made = vae.decode(torch.randn(batch, vae.latent_dim, device=device))
        a, _ = disc(augment(real, draw_augmentation(batch, device, strength)))
        b, _ = disc(augment(made, draw_augmentation(batch, device, strength)))
        value = discriminator_loss(loss, a, b, b)
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        correct.append(float(((a > 0).float().mean() + (b < 0).float().mean()) / 2))
    return sum(correct[:50]) / 50, sum(correct[-50:]) / 50


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="vaegan_t6_r1", help="the frozen generator")
    parser.add_argument("--data", default=yaml.safe_load(Path("configs/generation.yaml").read_text())["data_file"])
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = json.loads(Path(f"results/runs/{args.run}.json").read_text())
    vae = load_vae(run, "checkpoints/vaegan", device)
    x_train = to_tensor(load_npz(args.data).split("train")[0], device)
    rows = []
    for v in VARIANTS:
        first, last = learning_speed(vae, x_train, *v)
        rows.append(dict(zip(("discriminator", "spectral_norm", "learning_rate", "augmentation", "loss"), v),
                         accuracy_steps_1_50=round(first, 3), accuracy_steps_201_250=round(last, 3)))
        print(rows[-1], flush=True)
    with open("results/tables/vaegan_discriminator_check.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
