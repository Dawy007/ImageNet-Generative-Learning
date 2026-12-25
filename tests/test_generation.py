import csv
import json

import numpy as np
import pytest
import torch
import yaml

import src.analysis.generate_images as step3
from src.data.dataset import Data, to_tensor
from src.evaluation.generation import agreement, nearest_images
from src.models.classification import EncoderClassifier
from src.models.latent_gaussian import fit_class_gaussians, fit_gaussian
from src.models.metrics import evaluate_vae
from src.models.vae import VAE


def _codes(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.array([[2.0, 0, 0], [1.0, 0.5, 0], [-0.5, 0.3, 1.0]])
    return rng.standard_normal((n, 3)) @ a.T + np.array([3.0, -2.0, 5.0])


def test_samples_follow_the_fitted_mean_and_covariance():
    codes = _codes()
    g = fit_gaussian(codes, "full")
    assert np.allclose(g.cholesky @ g.cholesky.T, np.cov(codes, rowvar=False))
    assert np.allclose(g.cholesky, np.tril(g.cholesky)) and g.jitter == 0
    z = g.sample(50000, torch.Generator().manual_seed(1)).numpy()
    assert np.allclose(z.mean(0), codes.mean(0), atol=0.05)
    assert np.allclose(np.cov(z, rowvar=False), np.cov(codes, rowvar=False), atol=0.1)


def test_sampling_is_reproducible_and_changes_with_the_seed():
    g = fit_gaussian(_codes(500))
    draw = lambda seed: g.sample(5, torch.Generator().manual_seed(seed))
    assert torch.equal(draw(1), draw(1))
    assert not torch.equal(draw(1), draw(2))


def test_covariance_choices():
    few = np.random.default_rng(0).standard_normal((20, 50))
    with pytest.raises(ValueError, match="more codes"):
        fit_gaussian(few, "full")
    shrunk = fit_gaussian(few, "ledoit_wolf")
    assert 0 < shrunk.shrinkage <= 1
    diagonal = fit_gaussian(few, "diagonal").covariance
    assert np.count_nonzero(diagonal - np.diag(np.diag(diagonal))) == 0
    with pytest.raises(ValueError, match="unknown covariance"):
        fit_gaussian(few, "tied")


def test_latent_number_that_never_varies_is_handled():
    codes = _codes(500)
    codes[:, 1] = 4.0
    g = fit_gaussian(codes, "full")
    z = g.sample(100, torch.Generator().manual_seed(0))
    assert g.jitter > 0 and torch.allclose(z[:, 1], torch.tensor(4.0), atol=0.01)


def test_class_gaussians_use_only_their_own_class():
    codes = np.concatenate([_codes(200), _codes(200) + 100])
    labels = np.repeat([0, 1], 200)
    first, second = fit_class_gaussians(codes, labels, 2)
    assert np.allclose(first.mean, codes[:200].mean(0))
    assert np.allclose(second.mean, codes[200:].mean(0))


def test_agreement_overall_and_per_class():
    total, shares = agreement(np.array([0, 1, 1, 1]), np.array([0, 0, 1, 1]), 2)
    assert total == 0.75 and shares == [0.5, 1.0]


def test_nearest_image_finds_copies_and_matches_brute_force():
    rng = np.random.default_rng(0)
    reference = rng.integers(0, 256, (40, 64, 64, 3), dtype=np.uint8)
    queries = np.concatenate([reference[[7]], rng.integers(0, 256, (5, 64, 64, 3), dtype=np.uint8)])
    index, distance = nearest_images(queries, reference, chunk=4)
    assert index[0] == 7 and distance[0] == 0
    brute = np.sqrt((((queries[:, None] / 255.0) - (reference[None] / 255.0)) ** 2).mean(axis=(2, 3, 4)))
    assert np.array_equal(index, brute.argmin(1))
    assert np.allclose(distance, brute.min(1), atol=1e-5)


def test_codes_are_the_posterior_means():
    vae = VAE(8).eval()
    images = np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    x = to_tensor(images)
    mu, _ = vae.encode(x)
    assert torch.allclose(step3.encode(vae, images, "cpu", batch_size=2), mu, atol=1e-6)
    assert np.isclose(step3.mean_code_mse(vae, x, batch_size=2), (vae.decode(mu) - x).square().mean().item())


def test_only_vvae_runs_are_accepted():
    with pytest.raises(ValueError, match="not a VAE"):
        step3.load_vae({"run_id": "ae_z256", "kind": "autoencoder"}, ".", "cpu")


@pytest.fixture()
def project(tmp_path):
    """Untrained networks and random images: checks the workflow, not image quality."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 256, (120, 64, 64, 3), dtype=np.uint8), np.tile(np.arange(10), 12)
    # TEST is None: any use of it would crash.
    data = Data(x, y, None, None, np.arange(100), np.arange(100, 120), np.arange(10))
    model, judge = VAE(8).eval(), EncoderClassifier(8, 10)
    checkpoints, vae_runs = tmp_path / "ckpt", tmp_path / "vae_runs"
    checkpoints.mkdir()
    vae_runs.mkdir()
    torch.save({"model": model.state_dict()}, checkpoints / "vae_tiny_last.pt")
    torch.save({"model": judge.state_dict()}, checkpoints / "judge.pt")
    val = to_tensor(data.split("val")[0])
    metrics = {"mse_per_pixel": evaluate_vae(model, val, 0.1, seed=473)["mse_per_pixel"]}
    (vae_runs / "vae_tiny.json").write_text(json.dumps({
        "run_id": "vae_tiny", "kind": "vae", "seed": 473, "train_time_s": 12.5, "metrics": metrics,
        "config": {"model": {"latent_dim": 8}, "objective": {"sigma2": 0.1}}}))
    cfg = yaml.safe_load(open("configs/generation.yaml", encoding="utf-8"))
    cfg["vae"] = {"run_id": "vae_tiny", "run_record_dir": str(vae_runs), "checkpoint_dir": str(checkpoints)}
    cfg["classifier"].update(run_id="judge", builder="src.models.classification:EncoderClassifier",
                             kwargs={"latent_dim": 8, "num_classes": 10},
                             checkpoint=str(checkpoints / "judge.pt"), sha256=None)
    cfg["quality_metrics"]["generated_images_per_model"] = 50
    cfg["figures"] = {"grid_samples": 16, "samples_per_class": 3}
    cfg["output"] = {k: str(tmp_path / k) for k in ("run_record_dir", "tables_dir", "figures_dir")}
    return cfg, data, tmp_path


def test_workflow_writes_record_table_and_figures(project, monkeypatch):
    cfg, data, root = project
    seen = {}

    def fake_fid(sets, reference, batch_size, cuda):
        seen.update(sets={k: v.copy() for k, v in sets.items()}, reference=reference)
        return {name: 1.0 for name in sets}

    monkeypatch.setattr(step3, "fid_against_reference", fake_fid)
    first = step3.run(cfg, data=data, device="cpu")
    images = seen["sets"]
    assert np.array_equal(seen["reference"], data.split("train")[0])
    assert all(v.shape == (50, 64, 64, 3) and v.dtype == np.uint8 for v in images.values())
    second = step3.run(cfg, data=data, device="cpu")
    assert first == second and np.array_equal(images["class_conditional"], seen["sets"]["class_conditional"])

    record = json.loads((root / "run_record_dir" / "generation_vae_tiny.json").read_text())
    assert record["status"] == "finished" and set(record["checkpoint_sha256"]) == {"vae_tiny", "judge"}
    with (root / "tables_dir" / "table_2_3_generation.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["generator"] == "vae_tiny" and rows[0]["training_time_s"] == "12.5"
    assert len(list((root / "figures_dir").glob("*.png"))) == 4


def test_wrong_checkpoints_are_refused_and_recorded(project):
    cfg, data, root = project
    cfg["classifier"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        step3.run(cfg, data=data, device="cpu", skip_fid=True)
    cfg["classifier"]["sha256"] = None
    data.x_trainval = data.x_trainval // 4  # different pictures than the record was made with
    with pytest.raises(ValueError, match="not the one used"):
        step3.run(cfg, data=data, device="cpu", skip_fid=True)
    assert json.loads((root / "run_record_dir" / "generation_vae_tiny.json").read_text())["status"] == "failed"
