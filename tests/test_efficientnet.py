"""Unit and end-to-end tests for Milestone 2 Step 1 from-scratch EfficientNet64."""
from __future__ import annotations

import csv
import json
import numpy as np
import torch
import yaml

from src.models.efficient_classifier import EfficientNet64, MBConvBlock
from src.training.run_efficientnet_study import EFFICIENTNET_TRIALS, run_efficientnet_study


def test_mbconv_block_skip_and_downsample():
    """Verify MBConvBlock applies skip connection when stride=1 & channels match, and downsamples when stride=2."""
    b_skip = MBConvBlock(24, 24, stride=1, expand_ratio=4)
    assert b_skip.use_skip is True
    x = torch.randn(2, 24, 32, 32)
    assert b_skip(x).shape == (2, 24, 32, 32)

    b_down = MBConvBlock(24, 32, stride=2, expand_ratio=4)
    assert b_down.use_skip is False
    assert b_down(x).shape == (2, 32, 16, 16)


def test_efficientnet64_shape_and_param_budget():
    """Confirm EfficientNet64 outputs (B, 10) for 64x64 inputs and stays compact (~0.5M-1.5M params)."""
    model = EfficientNet64(num_classes=10, dropout=0.2)
    params = sum(p.numel() for p in model.parameters())
    assert 400_000 < params < 1_500_000

    x = torch.rand(4, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (4, 10)
    assert len(EFFICIENTNET_TRIALS) <= 4


def test_run_efficientnet_study_end_to_end_tiny(tmp_path):
    """Run all 4 VAL trials + 1 final TEST-gated evaluation on a tiny dataset and verify all exports."""
    rng = np.random.default_rng(23)
    npz_path = tmp_path / "tiny_eff.npz"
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
                "weight_decay": 1e-4,
                "validation_every_steps": 1,
                "early_stopping_patience": 3,
                "checkpoint_every_steps": 2,
                "device": "cpu",
            },
        }),
        encoding="utf-8",
    )

    summary = run_efficientnet_study(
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
    trials_csv = tmp_path / "out" / "tables" / "m2_efficientnet_trials.csv"
    assert trials_csv.exists()
    with trials_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert sum(1 for r in rows if r["selected"] == "True") == 1

    assert (tmp_path / "out" / "tables" / "m2_efficientnet_summary.csv").exists()
    assert (tmp_path / "out" / "figures" / "m2_efficientnet_curves.png").exists()
    assert (tmp_path / "out" / "figures" / "m2_efficientnet_block_diagram.png").exists()

    # Confirm TEST gate evaluated only the single final winning model
    test_log = json.loads((tmp_path / "test_evals.json").read_text(encoding="utf-8"))
    assert len(test_log) == 1
