"""Block diagrams of the step 4 networks. Sizes and parameter counts are read from the networks.

    python -m src.visualization.architectures
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from src.models.vae import VAE
from src.models.vaegan import DCGANDiscriminator, ResidualDiscriminator, build_vae
from src.visualization.generation import INK, MUTED, _save

NAVY, BLUE_FILL, ORANGE, ORANGE_FILL, GREEN, GREEN_FILL, GREY_FILL = (
    "#1f3864", "#e3ebf6", "#c4511b", "#fbeae1", "#1f7a53", "#e2f2ea", "#eeeeec")


def count(module) -> int:
    return sum(p.numel() for p in module.parameters())


def box(ax, x, y, w, h, text, edge=NAVY, fill=BLUE_FILL, size=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", ec=edge, fc=fill, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.35)


def arrow(ax, a, b, colour=INK, style="-", curve=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=colour, lw=1.4, ls=style,
                                 connectionstyle=f"arc3,rad={curve}", shrinkA=2, shrinkB=2))


def canvas(width, height):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def overview(vae, disc, path):
    """The three networks, the two sources of generated images and the four loss terms."""
    fig, ax = canvas(12, 4.9)
    box(ax, 0.1, 2.9, 1.2, 0.9, "TRAIN image\n64 x 64 x 3", MUTED, GREY_FILL)
    ax.add_patch(Polygon([(1.8, 2.5), (1.8, 4.2), (3.3, 3.8), (3.3, 2.9)], ec=NAVY, fc=BLUE_FILL, lw=1.4))
    ax.text(2.5, 3.35, f"Encoder\n{count(vae.encoder) / 1e6:.1f} M", ha="center", va="center", fontsize=9, color=INK)
    box(ax, 3.75, 2.95, 1.25, 0.8, "mean, variance\n256 + 256")
    box(ax, 3.75, 1.2, 1.25, 0.95, "Gaussian fitted\nto the codes\nz = m + L eps", ORANGE, ORANGE_FILL, 8)
    ax.add_patch(Polygon([(5.6, 2.45), (5.6, 3.05), (7.1, 3.6), (7.1, 1.9)], ec=NAVY, fc=BLUE_FILL, lw=1.4))
    ax.text(6.4, 2.75, f"Decoder\n{count(vae.decoder) / 1e6:.1f} M", ha="center", va="center", fontsize=9, color=INK)
    box(ax, 7.6, 3.05, 1.2, 0.65, "rebuild")
    box(ax, 7.6, 1.75, 1.2, 0.65, "new image", ORANGE, ORANGE_FILL)
    box(ax, 9.75, 2.1, 1.9, 1.3, f"Discriminator\n{count(disc) / 1e6:.1f} M\nreal or generated?", GREEN, GREEN_FILL, 9)
    arrow(ax, (1.3, 3.35), (1.8, 3.35))
    arrow(ax, (3.3, 3.35), (3.75, 3.35))
    arrow(ax, (4.37, 2.95), (4.37, 2.15), MUTED, "--")
    arrow(ax, (5.0, 3.3), (5.6, 2.85))
    arrow(ax, (5.0, 1.7), (5.6, 2.6), ORANGE)
    arrow(ax, (7.1, 3.1), (7.6, 3.37))
    arrow(ax, (7.1, 2.4), (7.6, 2.08), ORANGE)
    arrow(ax, (8.8, 3.37), (9.75, 3.0))
    arrow(ax, (8.8, 2.08), (9.75, 2.5), ORANGE)
    ax.text(9.3, 2.75, "augment", ha="center", fontsize=7.5, color=MUTED, style="italic")
    ax.plot([0.7, 0.7, 10.7], [3.8, 4.6, 4.6], color=GREEN, lw=1.4)
    arrow(ax, (10.7, 4.6), (10.7, 3.4), GREEN)
    ax.text(5.6, 4.67, "real TRAIN images", fontsize=8, color=GREEN, ha="center")
    ax.text(0.1, 0.62, "Turn 1, discriminator:   error in separating real from generated (hinge loss)", fontsize=9, color=GREEN)
    ax.text(0.1, 0.22, "Turn 2, encoder and decoder:   [ reconstruction + beta KL ] / 12,288   +   lambda_adv x adversarial   +   lambda_feat x feature",
            fontsize=9, color=NAVY)
    _save(fig, path)


def chain(blocks, title, path, edge=NAVY, fill=BLUE_FILL):
    """A row of (size, operation, channels); the block height follows the image size."""
    fig, ax = canvas(12, 3.1)
    width = 12 / len(blocks)
    size_text, gap = (8, 0.38) if len(blocks) < 9 else (6.6, 0.26)
    for i, (size, name, note) in enumerate(blocks):
        h = 0.75 + 1.0 * min(1.0, size / 64)
        x = i * width + 0.08
        box(ax, x, 1.45 - h / 2, width - gap, h, name, edge if note != "in" else MUTED, fill if note != "in" else GREY_FILL, size_text)
        if i:
            arrow(ax, (x - gap + 0.06, 1.45), (x, 1.45))
        if note != "in":
            ax.text(x + (width - gap) / 2, 0.28, note, ha="center", va="center", fontsize=size_text, color=MUTED)
    ax.text(0.08, 2.85, title + "  (numbers below: weights of each part)", fontsize=10.5, color=INK, weight="bold")
    _save(fig, path)


def residual_blocks(path):
    fig, ax = canvas(12, 3.6)
    parts = (("Encoder block (halves the size)", ["BN, ReLU", "conv 3x3", "BN, ReLU", "conv 3x3", "average\npool"], "average pool, conv 1x1", NAVY, BLUE_FILL, 2.35),
             ("Decoder block (doubles the size)", ["BN scaled\nby z, ReLU", "upsample,\nconv 3x3", "BN scaled\nby z, ReLU", "conv 3x3"], "upsample, conv 1x1", ORANGE, ORANGE_FILL, 1.2),
             ("Discriminator block (halves the size)", ["LeakyReLU", "SN conv\n3x3", "LeakyReLU", "SN conv\n3x3"], "SN conv 1x1", GREEN, GREEN_FILL, 0.05))
    for title, names, skip, edge, fill, y in parts:
        ax.text(0.1, y + 0.45, title.replace(" (", "\n("), fontsize=9, color=INK, va="center", weight="bold")
        x = 3.3
        ax.plot([2.95, 2.95, 3.0], [y + 0.32, y + 1.0, y + 1.0], color=edge, lw=1.3)
        for name in names:
            box(ax, x, y, 1.2, 0.64, name, edge, fill, 7.8)
            arrow(ax, (x - 0.35, y + 0.32), (x, y + 0.32))
            x += 1.5
        ax.plot([3.0, x], [y + 1.0, y + 1.0], color=edge, lw=1.3)
        arrow(ax, (x, y + 1.0), (x, y + 0.45), edge)
        ax.text((3.0 + x) / 2, y + 0.98, f"  skip path: {skip}  ", fontsize=7.8, color=edge, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.5))
        arrow(ax, (x - 0.3, y + 0.32), (x - 0.1, y + 0.32))
        ax.text(x, y + 0.32, "+", fontsize=13, ha="center", va="center", color=INK, weight="bold")
        end = "average pool" if "Disc" in title else "output"
        arrow(ax, (x + 0.12, y + 0.32), (x + 0.5, y + 0.32))
        ax.text(x + 0.55, y + 0.32, end, fontsize=8, va="center", color=INK)
    _save(fig, path)


def main() -> None:
    out = Path("results/figures")
    vae, disc, slide, m1 = build_vae({"latent_dim": 256, "architecture": "residual"}), ResidualDiscriminator(), DCGANDiscriminator(), VAE(256)
    overview(vae, disc, out / "m2_vaegan_overview.png")
    n = lambda m: f"{count(m):,}"  # noqa: E731
    d = [slide.blocks[i] for i in range(4)]
    chain([(64, "image\n64 x 64 x 3", "in")] + [(s, f"conv 4x4\nstride 2\nLeakyReLU\n{s} x {s} x {c}", n(b)) for s, c, b in zip((32, 16, 8, 4), (64, 128, 256, 512), d)]
          + [(4, "flatten\n8,192", ""), (4, "linear\n1 logit", n(slide.head)), (4, "sigmoid\nP(real)", "")],
          f"Discriminator of slide 32 (trials 1 to 4): {count(slide):,} weights, trained from scratch", out / "m2_discriminator_slide.png", GREEN, GREEN_FILL)
    b = disc.blocks
    chain([(64, "image\n64 x 64 x 3", "in")] + [(s, f"residual block\n{s} x {s} x {c}", n(k)) for s, c, k in zip((32, 16, 8, 4), (32, 64, 128, 256), b)]
          + [(4, "spread\nchannel +\nres. block\n4 x 4 x 512", n(disc.last)), (4, "sum over\npositions\n512", ""), (4, "linear\n1 logit", n(disc.head))],
          f"Residual discriminator: {count(disc):,} weights, spectral normalisation, trained from scratch", out / "m2_discriminator_residual.png", GREEN, GREEN_FILL)
    e, g = vae.encoder, vae.decoder
    chain([(64, "image\n64 x 64 x 3", "in"), (64, "conv 3x3\n64 x 64 x 32", n(e.conv[0]))] + [(s, f"residual block\n{s} x {s} x {c}", n(e.conv[i + 1])) for i, (s, c) in enumerate(zip((32, 16, 8, 4), (64, 128, 256, 512)))]
          + [(4, "two linear layers\nmean 256\nlog-variance 256", f"{count(e.fc_mu) + count(e.fc_logvar):,}")],
          f"Residual encoder: {count(e):,} weights, trained from scratch", out / "m2_residual_encoder.png")
    chain([(4, "code z\n256", "in"), (4, "linear\n4 x 4 x 512", n(g.fc))] + [(s, f"residual block\n+ z\n{s} x {s} x {c}", n(k)) for s, c, k in zip((8, 16, 32, 64), (256, 128, 64, 32), g.blocks)]
          + [(64, "BN, ReLU\nconv 3x3\nsigmoid\n64 x 64 x 3", n(g.out))],
          f"Residual decoder: {count(g):,} weights, trained from scratch", out / "m2_residual_decoder.png", ORANGE, ORANGE_FILL)
    chain([(64, "image\n64x64x3", "in")] + [(s, f"conv 4x4\nstride 2, BN\nLeakyReLU\n{s} x {s} x {c}", n(m1.encoder.conv[i])) for i, (s, c) in enumerate(zip((32, 16, 8, 4), (32, 64, 128, 256)))]
          + [(4, "mean 256\nlog-var\n256", f"{count(m1.encoder.fc_mu) * 2:,}"), (4, "code z\nlinear\n4,096", n(m1.decoder.fc))]
          + [(s, f"transposed\nconv 4x4\n{s} x {s} x {c}", f"{sum(p.numel() for j in idx for p in m1.decoder.deconv[j].parameters()):,}") for s, c, idx in ((8, 128, [0]), (16, 64, [1]), (32, 32, [2]), (64, 3, [3]))],
          f"Milestone 1 VAE: {count(m1):,} weights", out / "m2_vae_m1_block_diagram.png")
    residual_blocks(out / "m2_residual_blocks.png")


if __name__ == "__main__":
    main()
