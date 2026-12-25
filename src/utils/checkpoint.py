"""Resumable checkpoints. Colab sessions end without warning, so save everything
needed to continue exactly: model, optimiser, RNG states, step. Write to Google
Drive and resume automatically.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch


def save_checkpoint(
    path,
    model,
    optimizer,
    step: int,
    extra: dict | None = None,
    scheduler=None,
    epoch: int | None = None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "step": step,
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a killed session never leaves a half-written file


def load_checkpoint(path, model, optimizer=None, scheduler=None, map_location="cpu") -> dict:
    """Restore state in place and return {'step', 'extra'}."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng_cpu"].cpu())
    if state.get("rng_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["rng_cuda"]])  # map_location may have moved them
    return {"step": state["step"], "extra": state["extra"]}
