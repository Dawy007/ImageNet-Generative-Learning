"""One small JSON per training run in results/runs/. Every run writes one, including
failed and abandoned ones. A run resumed in a later session updates the SAME file
and adds up its training time. Generate all tables from these files.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def git_user() -> str:
    try:
        return subprocess.check_output(["git", "config", "user.name"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


class RunRecord:
    """Usage:
        rec = RunRecord(runs_dir, "vae_z128_b1_wu0", config=cfg, seed=0)
        ... train ...
        rec.add_time(seconds); rec.update_metrics({...}); rec.finish("finished")
    """

    def __init__(self, runs_dir, run_id: str, config: dict, seed: int, kind: str = "vae"):
        self.path = Path(runs_dir) / f"{run_id}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():  # resumed run: keep accumulated time and metrics
            self.data = json.loads(self.path.read_text())
            self.data["sessions"] = self.data.get("sessions", 1) + 1
            self.data["status"] = "running"
        else:
            self.data = {
                "run_id": run_id, "kind": kind, "member": git_user(), "commit": git_commit(),
                "config": config, "seed": seed, "gpu": gpu_name(),
                "train_time_s": 0.0, "peak_gpu_mem_mb": 0.0, "status": "running",
                "sessions": 1, "metrics": {},
            }
        self._t0 = time.time()
        self.save()

    def add_time(self, seconds: float | None = None):
        """Add elapsed wall time of this session (call at checkpoints and at the end)."""
        now = time.time()
        self.data["train_time_s"] = round(self.data["train_time_s"] + (now - self._t0 if seconds is None else seconds), 3)
        self._t0 = now
        self.save()

    def update_metrics(self, metrics: dict):
        self.data["metrics"].update(metrics)
        self.save()

    def set_peak_mem(self, mb: float):
        self.data["peak_gpu_mem_mb"] = max(self.data["peak_gpu_mem_mb"], round(mb, 1))
        self.save()

    def finish(self, status: str = "finished"):
        self.add_time()
        self.data["status"] = status
        self.save()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)


def load_all_runs(runs_dir) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob("*.json"))]
