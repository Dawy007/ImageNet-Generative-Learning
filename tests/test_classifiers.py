import pytest
import torch

from src.models.classification import (
    EncoderClassifier,
    LatentProbe,
    augment_images,
    standardize_features,
)
from src.models.vae import VAE
from src.training.train_classifiers import classification_metrics, encode_means


def test_latent_probe_shapes_and_parameter_counts():
    """Verify output shapes and exact parameter counts for linear and MLP probes."""
    features = torch.randn(8, 128)

    linear = LatentProbe(latent_dim=128, num_classes=10)
    out_linear = linear(features)
    assert out_linear.shape == (8, 10)
    assert sum(p.numel() for p in linear.parameters()) == 128 * 10 + 10

    mlp = LatentProbe(latent_dim=128, num_classes=10, hidden_dim=64)
    out_mlp = mlp(features)
    assert out_mlp.shape == (8, 10)
    assert sum(p.numel() for p in mlp.parameters()) == (128 * 64 + 64) + (64 * 10 + 10)


def test_encoder_classifier_from_vae_vs_scratch():
    """Ensure fine-tuned classifier loads VAE encoder weights while baseline starts fresh."""
    vae = VAE(latent_dim=32)
    vae_state = {k: v.detach().clone() for k, v in vae.encoder.state_dict().items()}

    fine_tuned = EncoderClassifier(latent_dim=32, num_classes=10, encoder_state=vae_state)
    supervised = EncoderClassifier(latent_dim=32, num_classes=10, encoder_state=None)

    for key in vae_state:
        assert torch.equal(fine_tuned.encoder.state_dict()[key], vae_state[key])

    images = torch.rand(4, 3, 64, 64)
    assert fine_tuned(images).shape == (4, 10)
    assert supervised(images).shape == (4, 10)
    
def test_frozen_probe_does_not_modify_vae_encoder():
    """Confirm training a probe on encoded means leaves VAE encoder weights untouched."""
    vae = VAE(latent_dim=16)
    vae.eval()
    before = {k: v.detach().clone() for k, v in vae.encoder.state_dict().items()}

    images = torch.rand(6, 3, 64, 64)
    labels = torch.tensor([0, 1, 2, 3, 4, 5])
    features = encode_means(vae, images, batch_size=3)

    probe = LatentProbe(latent_dim=16, num_classes=10)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2)
    loss = torch.nn.functional.cross_entropy(probe(features), labels)
    loss.backward()
    opt.step()

    for key, val in vae.encoder.state_dict().items():
        assert torch.equal(val, before[key])


def test_standardize_features_uses_train_stats_only():
    """Check feature standardization uses TRAIN mean/std only with zero VAL leakage."""
    torch.manual_seed(42)
    train_f = torch.randn(50, 8) * 5.0 + 12.0
    val_a = torch.randn(10, 8)
    val_b = torch.randn(10, 8) * 1000.0 - 500.0

    train_norm_a, val_norm_a = standardize_features(train_f, val_a)
    train_norm_b, _ = standardize_features(train_f, val_b)

    assert torch.allclose(train_norm_a, train_norm_b)
    assert torch.allclose(train_norm_a.mean(dim=0), torch.zeros(8), atol=1e-5)
    assert torch.allclose(train_norm_a.std(dim=0, unbiased=False), torch.ones(8), atol=1e-5)
    assert val_norm_a.shape == (10, 8)


def test_augment_images_and_metrics():
    """Verify image augmentation keeps [0, 1] pixel bounds and metrics compute accurately."""
    images = torch.rand(8, 3, 64, 64)
    aug = augment_images(images)
    assert aug.shape == images.shape
    assert aug.min() >= 0.0 and aug.max() <= 1.0

    logits = torch.eye(4) * 10.0
    labels = torch.tensor([0, 1, 2, 3])
    metrics = classification_metrics(logits, labels, classes=4)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)