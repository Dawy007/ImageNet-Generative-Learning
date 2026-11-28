"""Hyperparameter-trial ledger. The brief allows at most 8 trials per model, all at
100 % of the labels. Seed repeats are NOT trials and are logged separately.

Call `register_trial(model, trial_id, config)` before launching a tuning run; it
refuses the ninth distinct trial. Re-registering the same trial_id is a no-op, so a
resumed run does not use up a trial.
"""
from __future__ import annotations

import json
from pathlib import Path

MAX_TRIALS = 8


class TrialLimitExceeded(RuntimeError):
    pass


def register_trial(model: str, trial_id: str, config: dict, path="results/trials.json", max_trials: int = MAX_TRIALS):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ledger = json.loads(p.read_text()) if p.exists() else {}
    trials = ledger.setdefault(model, {})
    if trial_id in trials:
        return len(trials)
    if len(trials) >= max_trials:
        raise TrialLimitExceeded(f"{model} already used {max_trials} trials: {sorted(trials)}")
    trials[trial_id] = config
    p.write_text(json.dumps(ledger, indent=2))
    return len(trials)


def trials_used(model: str, path="results/trials.json") -> int:
    p = Path(path)
    return len(json.loads(p.read_text()).get(model, {})) if p.exists() else 0
