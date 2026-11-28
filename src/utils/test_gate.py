"""TEST gate: each final model is evaluated on TEST exactly once.

`evaluate_test_once(model_id, ckpt_path, fn)` hashes the checkpoint, refuses a second
TEST evaluation of the same model_id, runs `fn()` (which returns a metrics dict), and
records the result and hash in results/test_evals.json. Never call TEST code elsewhere.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class TestAlreadyUsed(RuntimeError):
    __test__ = False  # not a pytest class


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def evaluate_test_once(model_id: str, ckpt_path, fn, log_path="results/test_evals.json"):
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(p.read_text()) if p.exists() else {}
    if model_id in log:
        raise TestAlreadyUsed(f"{model_id} was already evaluated on TEST (sha256 {log[model_id]['sha256'][:12]}...)")
    digest = sha256_file(ckpt_path)
    metrics = fn()
    log[model_id] = {"sha256": digest, "metrics": metrics}
    p.write_text(json.dumps(log, indent=2))
    return metrics
