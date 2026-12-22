"""From-scratch implementation of the AdamW optimizer and PyTorch equivalence check.

Implements the decoupled weight-decay AdamW update rule (Loshchilov & Hutter, 2019)
in plain PyTorch tensor operations and verifies step-by-step agreement against
`torch.optim.AdamW` on a small neural network problem.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomAdamW:
    """Minimal, readable from-scratch AdamW optimizer matching `torch.optim.AdamW`."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        # Per-parameter state: step counter t, first moment m, second moment v
        self.state: dict[int, dict[str, torch.Tensor | int]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients on all tracked parameters before the next backward pass."""
        for param in self.params:
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        """Apply one decoupled AdamW update step to every parameter with a gradient."""
        for param in self.params:
            grad = param.grad
            if grad is None:
                continue

            pid = id(param)
            if pid not in self.state:
                self.state[pid] = {
                    "step": 0,
                    "exp_avg": torch.zeros_like(param),
                    "exp_avg_sq": torch.zeros_like(param),
                }

            st = self.state[pid]
            st["step"] = int(st["step"]) + 1
            t = int(st["step"])
            m = st["exp_avg"]
            v = st["exp_avg_sq"]

            # 1. Decoupled weight decay directly shrinks weights before the Adam step
            if self.weight_decay != 0.0:
                param.mul_(1.0 - self.lr * self.weight_decay)

            # 2. Update exponential moving averages of gradient (m) and squared gradient (v)
            m.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)

            # 3. Bias correction for zero-initialized moments
            bias_correction1 = 1.0 - self.beta1 ** t
            bias_correction2 = 1.0 - self.beta2 ** t
            step_size = self.lr / bias_correction1
            denom = (v.sqrt() / math.sqrt(bias_correction2)).add_(self.eps)

            # 4. Update parameter in place
            param.addcdiv_(m, denom, value=-step_size)


def verify_against_pytorch(
    *,
    steps: int = 60,
    lr: float = 1e-2,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    seed: int = 473,
    table_out: Path | None = None,
    figure_out: Path | None = None,
) -> dict:
    """Compare `CustomAdamW` against `torch.optim.AdamW` step by step on a small MLP."""
    torch.manual_seed(seed)
    x = torch.randn(32, 16)
    y = torch.randint(0, 5, (32,))

    model_lib = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 5),
    )
    model_own = copy.deepcopy(model_lib)

    opt_lib = torch.optim.AdamW(
        model_lib.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
    )
    opt_own = CustomAdamW(
        model_own.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
    )

    rows: list[dict] = []
    max_diff_all = 0.0

    for step in range(1, steps + 1):
        opt_lib.zero_grad(set_to_none=True)
        loss_lib = F.cross_entropy(model_lib(x), y)
        loss_lib.backward()
        opt_lib.step()

        opt_own.zero_grad(set_to_none=True)
        loss_own = F.cross_entropy(model_own(x), y)
        loss_own.backward()
        opt_own.step()

        # Track one representative weight (layer 0, [0, 0]) and max diff across all weights
        w_lib = float(model_lib[0].weight[0, 0].item())
        w_own = float(model_own[0].weight[0, 0].item())
        step_max_diff = max(
            float((p_l - p_o).abs().max().item())
            for p_l, p_o in zip(model_lib.parameters(), model_own.parameters())
        )
        max_diff_all = max(max_diff_all, step_max_diff)
        rows.append({
            "step": step,
            "library_weight": round(w_lib, 8),
            "own_weight": round(w_own, 8),
            "tracked_abs_diff": abs(w_lib - w_own),
            "max_abs_diff_all_params": step_max_diff,
            "library_loss": round(float(loss_lib.item()), 8),
            "own_loss": round(float(loss_own.item()), 8),
        })

    if table_out is not None:
        table_out.parent.mkdir(parents=True, exist_ok=True)
        with table_out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if figure_out is not None:
        figure_out.parent.mkdir(parents=True, exist_ok=True)
        step_axis = [r["step"] for r in rows]
        lib_vals = [r["library_weight"] for r in rows]
        own_vals = [r["own_weight"] for r in rows]
        diffs_scaled = [r["max_abs_diff_all_params"] * 1e7 for r in rows]

        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(8.5, 6.2), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex=True
        )
        ax1.plot(step_axis, lib_vals, color="#1f2937", linewidth=2.6, label="library torch.optim.AdamW")
        ax1.plot(step_axis, own_vals, color="#d95f02", linewidth=1.8, linestyle="--", label="own CustomAdamW")
        ax1.set_ylabel("Tracked weight value")
        ax1.set_title("From-Scratch AdamW vs PyTorch torch.optim.AdamW (60 steps)")
        ax1.legend(loc="best", fontsize=9.5)
        ax1.grid(alpha=0.25)

        ax2.plot(step_axis, diffs_scaled, color="#1b9e77", linewidth=1.6)
        ax2.set_xlabel("Training step")
        ax2.set_ylabel("Max |diff| (×1e-7)")
        ax2.set_title(f"Maximum absolute difference across all weights (peak = {max_diff_all:.2e})", fontsize=10)
        ax2.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(figure_out, dpi=180, bbox_inches="tight")
        plt.close(fig)

    return {
        "steps": steps,
        "max_abs_diff_all_params": max_diff_all,
        "final_library_loss": rows[-1]["library_loss"],
        "final_own_loss": rows[-1]["own_loss"],
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=473)
    parser.add_argument("--table-out", default="results/tables/m2_adamw_verification.csv")
    parser.add_argument("--figure-out", default="results/figures/m2_adamw_verification.png")
    args = parser.parse_args()

    result = verify_against_pytorch(
        steps=args.steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        table_out=Path(args.table_out),
        figure_out=Path(args.figure_out),
    )
    print(
        f"AdamW verification complete ({result['steps']} steps): "
        f"max_abs_diff={result['max_abs_diff_all_params']:.3e}, "
        f"final_loss_lib={result['final_library_loss']:.6f}, "
        f"final_loss_own={result['final_own_loss']:.6f}"
    )


if __name__ == "__main__":
    main()
