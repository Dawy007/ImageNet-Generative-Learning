"""Unit and end-to-end tests for Milestone 2 Step 1 from-scratch ResNet64."""
from __future__ import annotations

import csv
import json
import numpy as np
import torch
import yaml

from src.models.resnet_classifier import ResNet64, ResidualBlock
from src.training.run_resnet_study import RESNET_TRIALS, run_resnet_study


def test_residual_block_and_resnet64_param_budget():
    """Verify ResidualBlock identity/projection skips and ResNet64 ~2.8M param budget."""
    b_id = ResidualBlock(32, 32, stride=1)
    assert isinstance(b_id.shortcut, torch.nn.Identity)
    x = torch.randn(2, 32, 32, 32)
    assert b_id(x).shape == (2, 32, 32, 32)

    b_down = ResidualBlock(32, 64, stride=2)
    assert not isinstance(b_down.shortcut, torch.nn.Identity)
    assert b_down(x).shape == (2, 64, 16, 16)

    model = ResNet64(num_classes=10, dropout=0.0)
    params = sum(p.numel() for p in model.parameters())
    assert 2_500_000 < params < 3_100_000

    imgs = torch.rand(4, 3, 64, 64)
    assert model(imgs).shape == (4, 10)
    assert len(RESNET_TRIALS) <= 4


def test_run_resnet_study_end_to_end_tiny(tmp_path):
    """Run all 4 VAL trials + 1 final TEST-gated evaluation on a tiny dataset and verify exports."""
    rng = np.random.default_rng(41)
    npz_path = tmp_path / "tiny_res.npz"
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

    summary = run_resnet_study(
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
    trials_csv = tmp_path / "out" / "tables" / "m2_resnet_trials.csv"
    assert trials_csv.exists()
    with trials_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert sum(1 for r in rows if r["selected"] == "True") == 1

    assert (tmp_path / "out" / "tables" / "m2_resnet_summary.csv").exists()
    assert (tmp_path / "out" / "figures" / "m2_resnet_curves.png").exists()
    assert (tmp_path / "out" / "figures" / "m2_resnet_block_diagram.png").exists()

    test_log = json.loads((tmp_path / "test_evals.json").read_text(encoding="utf-8"))
    assert len(test_log) == 1
