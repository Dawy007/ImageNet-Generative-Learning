import numpy as np
import pytest
import torch

from src.data.dataset import Data
from src.models.autoencoder import Autoencoder
from src.models.classification import (
    EncoderClassifier,
    LatentProbe,
    augment_images,
    standardize_features,
)
from src.training.train_classifiers import classification_metrics, encode_means, run_one


def test_latent_probe_shapes_and_parameter_counts():
    """Verify output shapes and exact parameter counts for linear and MLP probes."""
    features = torch.randn(8, 256)

    linear = LatentProbe(latent_dim=256, num_classes=10)
    out_linear = linear(features)
    assert out_linear.shape == (8, 10)
    assert sum(p.numel() for p in linear.parameters()) == 256 * 10 + 10

    mlp = LatentProbe(latent_dim=256, num_classes=10, hidden_dim=64)
    out_mlp = mlp(features)
    assert out_mlp.shape == (8, 10)
    assert sum(p.numel() for p in mlp.parameters()) == (256 * 64 + 64) + (64 * 10 + 10)


def test_encoder_classifier_from_autoencoder_vs_scratch():
    """Ensure fine-tuned classifier loads autoencoder encoder weights while baseline starts fresh."""
    ae = Autoencoder(latent_dim=32)
    ae_state = {k: v.detach().clone() for k, v in ae.encoder.state_dict().items()}

    fine_tuned = EncoderClassifier(latent_dim=32, num_classes=10, encoder_state=ae_state)
    supervised = EncoderClassifier(latent_dim=32, num_classes=10, encoder_state=None)

    for key in ae_state:
        assert torch.equal(fine_tuned.encoder.state_dict()[key], ae_state[key])

    images = torch.rand(4, 3, 64, 64)
    assert fine_tuned(images).shape == (4, 10)
    assert supervised(images).shape == (4, 10)


def test_frozen_probe_does_not_modify_autoencoder_encoder():
    """Confirm training a probe on encoded vectors leaves autoencoder encoder weights untouched."""
    ae = Autoencoder(latent_dim=16)
    ae.eval()
    before = {k: v.detach().clone() for k, v in ae.encoder.state_dict().items()}

    images = torch.rand(6, 3, 64, 64)
    labels = torch.tensor([0, 1, 2, 3, 4, 5])
    features = encode_means(ae, images, batch_size=3)

    probe = LatentProbe(latent_dim=16, num_classes=10)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2)
    loss = torch.nn.functional.cross_entropy(probe(features), labels)
    loss.backward()
    opt.step()

    for key, val in ae.encoder.state_dict().items():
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


def test_run_one_skip_test_keeps_test_gate_untouched(tmp_path):
    """Ensure hyperparameter trials with skip_test=True record VAL metrics without touching TEST."""
    rng = np.random.default_rng(0)
    x_pool = rng.integers(0, 256, size=(24, 64, 64, 3), dtype=np.uint8)
    y_pool = np.tile(np.arange(4, dtype=np.int64), 6)
    x_test = rng.integers(0, 256, size=(8, 64, 64, 3), dtype=np.uint8)
    y_test = np.tile(np.arange(4, dtype=np.int64), 2)
    data = Data(
        x_trainval=x_pool,
        y_trainval=y_pool,
        x_test=x_test,
        y_test=y_test,
        train_idx=np.arange(16, dtype=np.int64),
        val_idx=np.arange(16, 24, dtype=np.int64),
        label10_idx=np.arange(4, dtype=np.int64),
    )

    device = torch.device("cpu")
    ae = Autoencoder(latent_dim=16).to(device)
    ae.eval()
    ae_state = {k: v.detach().clone() for k, v in ae.encoder.state_dict().items()}

    train_images = torch.rand(16, 3, 64, 64)
    train_labels = torch.as_tensor(y_pool[:16], dtype=torch.long)
    val_images = torch.rand(8, 3, 64, 64)
    val_labels = torch.as_tensor(y_pool[16:], dtype=torch.long)
    test_images = torch.rand(8, 3, 64, 64)
    test_labels = torch.as_tensor(y_test, dtype=torch.long)

    train_features = encode_means(ae, train_images, batch_size=8)
    val_features = encode_means(ae, val_images, batch_size=8)
    test_eval_file = tmp_path / "test_evals.json"
    cfg = {
        "num_classes": 4,
        "training": {
            "max_steps": 4,
            "batch_size": 8,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "validation_every_steps": 2,
            "early_stopping_patience": 3,
            "checkpoint_every_steps": 4,
        },
        "output": {
            "run_record_dir": str(tmp_path / "runs"),
            "checkpoint_dir": str(tmp_path / "ckpts"),
            "test_eval_file": str(test_eval_file),
        },
    }

    result = run_one(
        name="mlp_trial_h32",
        kind="mlp_probe",
        seed=473,
        train_fraction=100.0,
        cfg=cfg,
        data=data,
        device=device,
        latent_dim=16,
        vae_state=ae_state,
        vae_model=ae,
        train_images=train_images,
        train_labels=train_labels,
        val_images=val_images,
        val_labels=val_labels,
        test_images=test_images,
        test_labels=test_labels,
        train_features=train_features,
        val_features=val_features,
        skip_test=True,
        hidden_dim=32,
    )

    assert result["status"] == "finished"
    assert "val_macro_f1" in result["metrics"]
    assert "test_macro_f1" not in result["metrics"]
    assert not test_eval_file.exists()
    assert result["metrics"]["parameters"] == (16 * 32 + 32) + (32 * 4 + 4)
