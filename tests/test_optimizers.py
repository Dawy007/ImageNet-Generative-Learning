"""Unit and end-to-end tests for Milestone 2 Step 2 (CustomAdamW and 5-optimizer study)."""
from __future__ import annotations

import csv
import json
import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

from src.training.custom_adamw import CustomAdamW, verify_against_pytorch
from src.training.run_optimizer_study import (
    build_optimizer,
    run_optimizer_study,
    steps_to_90pct_val_accuracy,
)


def test_custom_adamw_matches_pytorch_step_by_step(tmp_path):
    """Verify CustomAdamW matches torch.optim.AdamW within floating-point rounding over 60 steps."""
    table_out = tmp_path / "adamw_verify.csv"
    fig_out = tmp_path / "adamw_verify.png"
    res = verify_against_pytorch(
        steps=60,
        lr=1e-2,
        weight_decay=1e-2,
        seed=473,
        table_out=table_out,
        figure_out=fig_out,
    )
    assert res["max_abs_diff_all_params"] < 1e-6
    assert abs(res["final_library_loss"] - res["final_own_loss"]) < 1e-6
    assert table_out.exists()
    assert fig_out.exists()


def test_custom_adamw_zero_weight_decay_and_none_grad():
    """Ensure CustomAdamW handles zero weight decay and parameters with grad=None."""
    torch.manual_seed(7)
    p1_lib = nn.Parameter(torch.randn(4, 4))
    p2_lib = nn.Parameter(torch.randn(4))
    p1_own = nn.Parameter(p1_lib.detach().clone())
    p2_own = nn.Parameter(p2_lib.detach().clone())

    opt_lib = torch.optim.AdamW([p1_lib, p2_lib], lr=5e-3, weight_decay=0.0)
    opt_own = CustomAdamW([p1_own, p2_own], lr=5e-3, weight_decay=0.0)

    # Only p1 receives a gradient; p2.grad remains None
    for _ in range(10):
        g = torch.randn_like(p1_lib)
        p1_lib.grad = g.clone()
        p1_own.grad = g.clone()
        p2_lib.grad = None
        p2_own.grad = None
        opt_lib.step()
        opt_own.step()

    assert torch.allclose(p1_lib, p1_own, atol=1e-6)
    assert torch.equal(p2_lib, p2_own)


def test_build_all_five_optimizers():
    """Confirm all five required Milestone 2 optimizers construct cleanly."""
    model = nn.Linear(8, 3)
    sgd = build_optimizer("sgd_nesterov", model.parameters(), lr=0.03, opt_kwargs={"momentum": 0.9, "nesterov": True})
    assert isinstance(sgd, torch.optim.SGD)
    assert sgd.defaults["nesterov"] is True
    assert sgd.defaults["momentum"] == pytest.approx(0.9)

    assert isinstance(build_optimizer("rmsprop", model.parameters(), lr=3e-4, opt_kwargs={}), torch.optim.RMSprop)
    assert isinstance(build_optimizer("adam", model.parameters(), lr=1e-3, opt_kwargs={}), torch.optim.Adam)
    assert isinstance(build_optimizer("nadam", model.parameters(), lr=1e-3, opt_kwargs={}), torch.optim.NAdam)
    assert isinstance(build_optimizer("adamw", model.parameters(), lr=1e-3, opt_kwargs={}), torch.optim.AdamW)

    with pytest.raises(ValueError):
        build_optimizer("unknown_opt", model.parameters(), lr=1e-3, opt_kwargs={})


def test_steps_to_90pct_val_accuracy():
    """Verify earliest step reaching >= 90% of best VAL accuracy is returned."""
    history = [
        {"step": 250, "val_accuracy": 0.40},
        {"step": 500, "val_accuracy": 0.55},
        {"step": 750, "val_accuracy": 0.60},
    ]
    # 90% of 0.60 = 0.54 -> first reached at step 500 (0.55)
    assert steps_to_90pct_val_accuracy(history, 0.60) == 500
    assert steps_to_90pct_val_accuracy([], 0.60) is None


def test_run_optimizer_study_end_to_end_tiny(tmp_path):
    """Run full 5x3=15 grid + 2 extra seeds + one-time TEST gate on a tiny synthetic dataset."""
    rng = np.random.default_rng(19)
    npz_path = tmp_path / "tiny_m2.npz"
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

    cfg_path = tmp_path / "m2_opt.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "seed": 473,
            "repeat_seeds": [473, 474, 475],
            "num_classes": 3,
            "training": {
                "max_steps": 2,
                "batch_size": 6,
                "weight_decay": 1e-4,
                "validation_every_steps": 1,
                "early_stopping_patience": 3,
                "checkpoint_every_steps": 2,
                "device": "cpu",
            },
            "optimizers": {
                "sgd_nesterov": {"display_name": "SGD + Nesterov", "learning_rates": [0.01, 0.03, 0.1], "kwargs": {"momentum": 0.9, "nesterov": True}},
                "rmsprop": {"display_name": "RMSprop", "learning_rates": [1e-4, 3e-4, 1e-3], "kwargs": {}},
                "adam": {"display_name": "Adam", "learning_rates": [3e-4, 1e-3, 3e-3], "kwargs": {}},
                "nadam": {"display_name": "NAdam", "learning_rates": [3e-4, 1e-3, 3e-3], "kwargs": {}},
                "adamw": {"display_name": "AdamW", "learning_rates": [3e-4, 1e-3, 3e-3], "kwargs": {"weight_decay": 1e-4}},
            },
            "output": {
                "run_record_dir": str(tmp_path / "runs"),
                "checkpoint_dir": str(tmp_path / "ckpts"),
                "test_eval_file": str(tmp_path / "test_evals.json"),
            },
        }),
        encoding="utf-8",
    )

    def tiny_cnn(num_classes: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=4, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, num_classes),
        )

    summary = run_optimizer_study(
        config_path=str(cfg_path),
        data_path=str(npz_path),
        model_name="tiny_cnn",
        model_builder=tiny_cnn,
        runs_dir=str(tmp_path / "runs"),
        checkpoints_dir=str(tmp_path / "ckpts"),
        test_eval_file=str(tmp_path / "test_evals.json"),
        output_dir=str(tmp_path / "out"),
        skip_prediction_check=True,
    )

    assert "test_macro_f1" in summary
    grid_csv = tmp_path / "out" / "tables" / "m2_optimizer_grid_15runs.csv"
    t22_csv = tmp_path / "out" / "tables" / "table_2_2_optimizers.csv"
    fig_png = tmp_path / "out" / "figures" / "m2_optimizer_study.png"
    assert grid_csv.exists() and t22_csv.exists() and fig_png.exists()

    with grid_csv.open(encoding="utf-8") as f:
        grid_rows = list(csv.DictReader(f))
    assert len(grid_rows) == 15

    with t22_csv.open(encoding="utf-8") as f:
        t22_rows = list(csv.DictReader(f))
    assert len(t22_rows) == 5
    winners = [r for r in t22_rows if r["is_best_overall"] == "True"]
    assert len(winners) == 1
    assert winners[0]["test_macro_f1"] != ""
    assert winners[0]["val_macro_f1_std"] != ""

    # Confirm TEST gate recorded ONLY the single best seed run
    test_log = json.loads((tmp_path / "test_evals.json").read_text(encoding="utf-8"))
    assert len(test_log) == 1
