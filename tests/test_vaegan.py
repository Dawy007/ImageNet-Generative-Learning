"""Tests of the VAE-GAN networks, losses and training loop (Milestone 2, step 4)."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.data.dataset import Data
from src.models.vae import VAE
from src.models.vaegan import (
    DCGANDiscriminator, ResidualDiscriminator, RunningGaussian, adversarial_loss, augment, build_discriminator, build_vae,
    discriminator_loss, draw_augmentation, feature_loss, r1_penalty,
)
from src.training.train_vaegan import rate_factor, spread_of, train, update_average


def test_slide_discriminator_has_the_layers_of_slide_32():
    d = DCGANDiscriminator()
    logits, features = d(torch.rand(2, 3, 64, 64))
    assert logits.shape == (2,)
    assert [tuple(f.shape[1:]) for f in features] == [(64, 32, 32), (128, 16, 16), (256, 8, 8), (512, 4, 4)]
    assert sum(p.numel() for n, p in d.named_parameters() if n.endswith("weight")) == 3072 + 131072 + 524288 + 2097152 + 8192


@pytest.mark.parametrize("architecture", ["m1", "residual"])
def test_vae_shapes_and_range(architecture):
    vae = build_vae({"latent_dim": 16, "architecture": architecture, "channels": 8})
    image, mu, logvar = vae(torch.rand(4, 3, 64, 64))
    assert image.shape == (4, 3, 64, 64) and mu.shape == logvar.shape == (4, 16)
    assert 0 <= image.min() and image.max() <= 1


def test_m1_architecture_is_the_milestone_1_network():
    assert build_vae({"latent_dim": 16}).state_dict().keys() == VAE(16).state_dict().keys()


def test_unknown_names_are_refused():
    with pytest.raises(ValueError):
        build_vae({"latent_dim": 4, "architecture": "x"})
    with pytest.raises(ValueError):
        build_discriminator({"architecture": "x"})
    with pytest.raises(ValueError):
        discriminator_loss("x", *torch.zeros(3, 2))
    with pytest.raises(ValueError):
        adversarial_loss("x", *torch.zeros(2, 2))


def test_minibatch_spread_does_not_mix_real_and_generated():
    d = ResidualDiscriminator(ch=8, group=4)
    h = torch.cat([torch.randn(4, 64, 4, 4), torch.ones(4, 64, 4, 4)])  # the second group is collapsed
    s = d._spread(h)[:, 0, 0, 0]
    assert s[:4].min() > 0.5 and s[4:].max() < 1e-3


def test_losses_match_their_formulas():
    real, rebuilt, new = torch.tensor([2.0, 0.0]), torch.tensor([-2.0, 0.0]), torch.tensor([1.0, -3.0])
    ones, zeros = torch.ones(2), torch.zeros(2)
    bce = F.binary_cross_entropy_with_logits
    assert discriminator_loss("bce", real, rebuilt, new).item() == pytest.approx(
        (bce(real, ones) + 0.5 * (bce(rebuilt, zeros) + bce(new, zeros))).item(), rel=1e-5)
    assert adversarial_loss("bce", rebuilt, new).item() == pytest.approx(
        (0.5 * (bce(rebuilt, ones) + bce(new, ones))).item(), rel=1e-5)
    assert discriminator_loss("hinge", real, rebuilt, new).item() == pytest.approx(0.5 + 0.5 * (0.5 + 1.0))
    assert adversarial_loss("hinge", rebuilt, new).item() == pytest.approx(1.0)
    same = [torch.rand(2, 3)]
    assert feature_loss(same, same).item() == 0


def test_light_augmentation_has_no_cutout_and_smaller_colour_changes():
    t = draw_augmentation(500, "cpu", "light")
    assert t["brightness"].abs().max() <= 0.2 and (t["saturation"] - 1).abs().max() <= 0.4 and (t["contrast"] - 1).abs().max() <= 0.2
    grey = {**t, "brightness": 0 * t["brightness"], "contrast": 0 * t["contrast"] + 1, "shift": 0 * t["shift"]}
    assert torch.allclose(augment(torch.full((500, 3, 64, 64), 0.7), grey), torch.tensor(0.7), atol=1e-5)
    assert not draw_augmentation(50, "cpu", "colour")["shift"].any()
    with pytest.raises(ValueError):
        draw_augmentation(2, "cpu", "x")


@pytest.mark.parametrize("strength", ["full", "light", "colour"])
def test_augment_is_paired_differentiable_and_can_be_switched_off(strength):
    x = torch.rand(3, 3, 64, 64, requires_grad=True)
    t = draw_augmentation(3, "cpu", strength)
    assert torch.equal(augment(x, t), augment(x, t))
    augment(x, t).sum().backward()
    assert x.grad.abs().sum() > 0
    assert augment(x, None) is x


def test_augment_without_change_returns_the_image():
    x = torch.rand(2, 3, 64, 64)
    t = {"brightness": torch.zeros(2, 1, 1, 1), "saturation": torch.ones(2, 1, 1, 1), "contrast": torch.ones(2, 1, 1, 1),
         "shift": torch.zeros(2, 2, dtype=torch.long), "cutout": torch.full((2, 2), 500)}
    assert torch.allclose(augment(x, t), x, atol=1e-5)
    t["shift"][:, 1] = 3  # moves the content three columns to the left
    assert torch.allclose(augment(x, t)[:, :, :, :-3], x[:, :, :, 3:], atol=1e-5)


def test_spread_detects_collapse():
    assert spread_of(np.full((8, 64, 64, 3), 100, np.uint8)) == pytest.approx(0, abs=1e-6)
    assert spread_of(np.random.default_rng(0).integers(0, 255, (8, 64, 64, 3), dtype=np.uint8)) > 0.3


def test_average_follows_the_model():
    a, b = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    expected = 0.9 * a.weight + 0.1 * b.weight
    update_average(a, b, 0.9)
    assert torch.allclose(a.weight, expected)


def _config(tmp_path, enabled=True, steps=4):
    return {"run_name": "tiny", "seed": 1, "data_file": "", "model": {"latent_dim": 4, "architecture": "m1"},
            "objective": {"sigma2": 0.1, "beta": 1.0},
            "adversarial": {"enabled": enabled, "loss": "hinge", "lambda_adv": 0.1, "lambda_feature": 1.0, "augment": True,
                            "discriminator": {"architecture": "dcgan", "spectral_norm": True}},
            "training": {"max_steps": steps, "batch_size": 4, "learning_rate": 2e-4, "discriminator_learning_rate": 2e-4,
                         "betas": [0.0, 0.99], "ema_decay": 0.9, "horizontal_flip": True},
            "evaluation": {"every_steps": 2, "fid_samples": 8},
            "output": {"checkpoint_dir": str(tmp_path / "c"), "run_record_dir": str(tmp_path / "r")}}


@pytest.fixture
def tiny_data():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 255, (16, 64, 64, 3), dtype=np.uint8)
    return Data(images, np.zeros(16, int), images[:0], np.zeros(0, int), np.arange(12), np.arange(12, 16), np.arange(2))


@pytest.mark.parametrize("enabled", [True, False])
def test_training_writes_record_and_weights(tmp_path, tiny_data, enabled):
    record = train(_config(tmp_path, enabled), tiny_data, "cpu", use_fid=False)
    saved = json.loads((tmp_path / "r" / "tiny.json").read_text())
    assert saved["status"] == "finished" and saved["kind"] == ("vae_gan" if enabled else "vae_control")
    assert [h["step"] for h in record["history"]] == [2, 4]
    assert (tmp_path / "c" / "tiny_best.pt").exists()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))])
def test_resume_gives_the_same_weights_as_one_session(tmp_path, tiny_data, device):
    train(_config(tmp_path / "a", steps=4), tiny_data, device, use_fid=False)
    train(_config(tmp_path / "b", steps=2), tiny_data, device, use_fid=False)
    train(_config(tmp_path / "b", steps=4), tiny_data, device, use_fid=False)
    one, two = (torch.load(tmp_path / k / "c" / "tiny_last.pt", weights_only=False, map_location="cpu")["model"] for k in "ab")
    tolerance = 1e-6 if device == "cpu" else 2e-3  # GPU kernels are not exactly repeatable
    assert all(torch.allclose(one[k].float(), two[k].float(), atol=tolerance) for k in one)


def test_running_gaussian_learns_mean_and_covariance():
    torch.manual_seed(0)
    mix = torch.tensor([[1.0, 0.0], [0.8, 0.5]])
    g = RunningGaussian(2, decay=0.98, refresh=5)
    for _ in range(400):
        g.update(torch.randn(256, 2) @ mix.T + torch.tensor([3.0, -1.0]))
    x = g.sample(20000)
    assert torch.allclose(x.mean(0), torch.tensor([3.0, -1.0]), atol=0.1)
    assert torch.allclose(torch.cov(x.T), mix @ mix.T, atol=0.12)


def test_training_with_fitted_codes(tmp_path, tiny_data):
    cfg = _config(tmp_path)
    cfg["adversarial"]["new_codes"] = "fitted"
    assert train(cfg, tiny_data, "cpu", use_fid=False)["status"] == "finished"


def test_r1_penalty_of_a_linear_judge_is_its_squared_weight():
    class Linear(torch.nn.Module):
        def forward(self, x):
            return 2 * x.sum(dim=(1, 2, 3)), []
    assert r1_penalty(Linear(), torch.rand(3, 1, 4, 4)).item() == pytest.approx(4 * 16)


def test_several_discriminator_steps(tmp_path, tiny_data):
    cfg = _config(tmp_path)
    cfg["training"]["discriminator_steps"] = 2
    assert train(cfg, tiny_data, "cpu", use_fid=False)["status"] == "finished"


def test_training_with_r1_and_no_spectral_normalisation(tmp_path, tiny_data):
    cfg = _config(tmp_path)
    cfg["adversarial"].update(loss="bce", r1_gamma=1.0, r1_every=2, discriminator={"architecture": "residual", "channels": 4, "spectral_norm": False})
    record = train(cfg, tiny_data, "cpu", use_fid=False)
    assert record["status"] == "finished" and record["history"][-1]["r1"] > 0


def test_learning_rate_fades_out_only_after_the_chosen_share():
    assert rate_factor(49, 100, 0.5) == 1 and rate_factor(75, 100, 0.5) == pytest.approx(0.525) and rate_factor(100, 100, 0.5) == pytest.approx(0.05)
    assert rate_factor(99, 100, 1.0) == 1
