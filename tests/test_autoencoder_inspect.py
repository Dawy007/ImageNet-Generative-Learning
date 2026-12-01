"""Checks for step 3: traversals and interpolations of the autoencoder."""
import numpy as np
import pytest
import torch

from src.analysis.autoencoder_inspect import (
    decode_all,
    encode_all,
    interpolation_latents,
    number_statistics,
    pick_numbers,
    plot_interpolation,
    plot_traversal,
    traversal_latents,
    traversal_values,
)
from src.models.autoencoder import Autoencoder


def test_pick_numbers_returns_the_most_varying_columns():
    rng = np.random.default_rng(0)
    latents = rng.normal(size=(200, 6)) * np.array([0.1, 3.0, 0.5, 5.0, 0.2, 1.0])
    assert pick_numbers(latents, 3) == [3, 1, 5]


def test_number_statistics_reports_the_share_inside_the_limit():
    latents = np.array([[0.0], [2.0], [4.0], [-6.0]])
    row = number_statistics(latents, [0], limit=3.0)[0]
    assert row["number"] == 0
    assert row["share_within_limit"] == pytest.approx(0.5)  # 0.0 and 2.0 are inside +-3
    assert row["min"] == -6.0 and row["max"] == 4.0


def test_traversal_changes_only_the_chosen_number():
    z0 = np.arange(8, dtype=np.float32)
    values = np.linspace(-3, 3, 7)
    rows = traversal_latents(z0, 5, values)
    assert rows.shape == (7, 8)
    assert np.allclose(rows[:, 5], values)
    others = [i for i in range(8) if i != 5]
    assert np.allclose(rows[:, others], z0[others])  # every other number is untouched
    assert z0[5] == 5  # the original latent vector is not modified


def test_traversal_values_absolute_and_in_standard_deviations():
    values, labels = traversal_values(own_value=1.8, std=2.0, span=3.0, steps=7, unit="absolute")
    assert np.allclose(values, [-3, -2, -1, 0, 1, 2, 3])
    assert labels[0] == "-3.0" and labels[-1] == "+3.0"
    values, labels = traversal_values(own_value=1.8, std=2.0, span=3.0, steps=7, unit="std")
    assert values[3] == pytest.approx(1.8)  # the middle step is the picture's own value
    assert values[0] == pytest.approx(1.8 - 6.0) and values[-1] == pytest.approx(1.8 + 6.0)
    with pytest.raises(ValueError):
        traversal_values(0.0, 1.0, 3.0, 7, "other")


def test_interpolation_follows_one_minus_t_a_plus_t_b():
    za = np.array([-0.57, 1.0, 2.0], dtype=np.float32)
    zb = np.array([-0.92, 3.0, -2.0], dtype=np.float32)
    mixes = interpolation_latents(za, zb, np.array([0.0, 0.33, 0.5, 1.0]))
    assert np.allclose(mixes[0], za)  # t = 0 is picture A
    assert np.allclose(mixes[-1], zb)  # t = 1 is picture B
    assert np.allclose(mixes[2], (za + zb) / 2)
    assert mixes[1, 0] == pytest.approx(0.67 * -0.57 + 0.33 * -0.92, abs=1e-6)  # the slide's example


def test_encode_decode_shapes_and_range():
    model = Autoencoder(16)
    x = torch.rand(10, 3, 64, 64)
    latents = encode_all(model, x, batch_size=4)
    assert latents.shape == (10, 16)
    pictures = decode_all(model, latents, "cpu")
    assert pictures.shape == (10, 64, 64, 3)
    assert pictures.min() >= 0.0 and pictures.max() <= 1.0


def test_the_two_figures_are_written(tmp_path):
    model = Autoencoder(16)
    z = np.random.default_rng(1).normal(size=(3, 16)).astype(np.float32)
    decoded = decode_all(model, traversal_latents(z[0], 2, np.linspace(-3, 3, 7)), "cpu")
    picture = decode_all(model, z[:1], "cpu")[0]
    traversal = tmp_path / "traversal.png"
    plot_traversal(traversal, "title", picture, picture, np.stack([decoded, decoded]),
                   ["number 2", "number 5"], [["a"] * 7, ["b"] * 7])
    assert traversal.stat().st_size > 0

    ts = np.linspace(0, 1, 5)
    rows = np.stack([decode_all(model, interpolation_latents(z[0], z[1], ts), "cpu")] * 2)
    for crossfade in (rows, None):
        figure = tmp_path / "interpolation.png"
        plot_interpolation(figure, "title", ts, ["A \u2192 B", "C \u2192 D"], rows, crossfade)
        assert figure.stat().st_size > 0
