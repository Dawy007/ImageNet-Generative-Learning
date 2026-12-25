"""Unit and end-to-end tests for Milestone 2 Step 1 from-scratch Vision Transformer (ViT64)."""
from __future__ import annotations

import csv
import json
import numpy as np
import torch
import yaml

from src.models.vit_classifier import MultiHeadSelfAttention, ViT64
from src.training.run_vit_study import VIT_TRIALS, run_vit_study


def test_mhsa_and_vit64_shapes_and_param_budget():
    """Confirm ViT64 patchifies 64x64 images into 64 patches, outputs (B, 10), and stays ~2.2M params."""
    mhsa = MultiHeadSelfAttention(embed_dim=192, num_heads=6)
    tokens = torch.randn(2, 65, 192)
    assert mhsa(tokens).shape == (2, 65, 192)

    model = ViT64(num_classes=10, dropout=0.1)
    params = sum(p.numel() for p in model.parameters())
    assert 1_500_000 < params < 3_000_000

    x = torch.rand(4, 3, 64, 64)
    assert model(x).shape == (4, 10)
    assert len(VIT_TRIALS) <= 4


def test_run_vit_study_end_to_end_tiny(tmp_path):
    """Run all 4 VAL trials + 1 final TEST-gated evaluation on a tiny dataset and verify exports."""
    rng = np.random.default_rng(31)
    npz_path = tmp_path / "tiny_vit.npz"
    np.savez(
        npz_path,
        x_trainval=rng.integers(0, 256, size=(24, 64, 64, 3), dtype=np.uint8),
        y_trainval=np.tile(np.arange(3, dtype=np.int64), 8),
        x_test=rng.integers(0, 256, size=(6, 64, 64, 3), dtype=np.uint8),
        y_test=np.tile(np.arange(3, dtype=np.int64), 2),
        train_idx=np.arange(18, dtype=np.int64),
        val_idx=np.arange(18, 24, dtype=np.int64),
        label10_idx=np.arange(6, dtype=np.int64),
    )

    cfg_path = tmp_path / "cls.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "seed": 473,
            "num_classes": 3,
            "training": {
                "max_steps": 2,
                "batch_size": 6,
                "learning_rate": 1e-3,
                "weight_decay": 1e-2,
                "validation_every_steps": 1,
                "early_stopping_patience": 3,
                "checkpoint_every_steps": 2,
                "device": "cpu",
            },
        }),
        encoding="utf-8",
    )

    summary = run_vit_study(
        config_path=str(cfg_path),
        data_path=str(npz_path),
        runs_dir=str(tmp_path / "runs"),
        checkpoints_dir=str(tmp_path / "ckpts"),
        test_eval_file=str(tmp_path / "test_evals.json"),
        trials_ledger_path=str(tmp_path / "trials.json"),
        output_dir=str(tmp_path / "out"),
        skip_prediction_check=True,
    )

    assert "test_macro_f1" in summary["final_metrics"]
    trials_csv = tmp_path / "out" / "tables" / "m2_vit_trials.csv"
    assert trials_csv.exists()
    with trials_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert sum(1 for r in rows if r["selected"] == "True") == 1

    assert (tmp_path / "out" / "tables" / "m2_vit_summary.csv").exists()
    assert (tmp_path / "out" / "figures" / "m2_vit_curves.png").exists()
    assert (tmp_path / "out" / "figures" / "m2_vit_block_diagram.png").exists()

    test_log = json.loads((tmp_path / "test_evals.json").read_text(encoding="utf-8"))
    assert len(test_log) == 1
