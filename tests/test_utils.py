import json

import pytest
import torch

from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.ledger import TrialLimitExceeded, register_trial, trials_used
from src.utils.run_record import RunRecord
from src.utils.test_gate import TestAlreadyUsed, evaluate_test_once


def test_ledger_refuses_ninth_trial_but_allows_reregistering(tmp_path):
    p = tmp_path / "trials.json"
    for i in range(8):
        register_trial("resnet", f"t{i}", {"lr": i}, path=p)
    assert trials_used("resnet", path=p) == 8
    assert register_trial("resnet", "t3", {"lr": 3}, path=p) == 8  # resumed run, no new trial
    with pytest.raises(TrialLimitExceeded):
        register_trial("resnet", "t8", {"lr": 8}, path=p)
    register_trial("vit", "t0", {}, path=p)  # limits are per model
    assert trials_used("vit", path=p) == 1


def test_test_gate_allows_one_evaluation_per_model(tmp_path):
    ck = tmp_path / "m.pt"
    ck.write_bytes(b"weights")
    log = tmp_path / "evals.json"
    calls = []
    out = evaluate_test_once("clf_a", ck, lambda: calls.append(1) or {"acc": 0.5}, log_path=log)
    assert out == {"acc": 0.5}
    with pytest.raises(TestAlreadyUsed):
        evaluate_test_once("clf_a", ck, lambda: calls.append(1) or {"acc": 0.9}, log_path=log)
    assert len(calls) == 1  # the second TEST pass never ran
    rec = json.loads(log.read_text())["clf_a"]
    assert len(rec["sha256"]) == 64
    evaluate_test_once("clf_b", ck, lambda: {"acc": 0.1}, log_path=log)  # other models are fine


def test_run_record_resume_accumulates_time_and_sessions(tmp_path):
    r = RunRecord(tmp_path, "run1", config={"a": 1}, seed=0)
    r.add_time(10.0)
    r.update_metrics({"acc": 0.5})
    r2 = RunRecord(tmp_path, "run1", config={"a": 1}, seed=0)  # resumed in a later session
    r2.add_time(5.0)
    r2.finish("finished")
    d = json.loads((tmp_path / "run1.json").read_text())
    assert d["sessions"] == 2 and d["status"] == "finished"
    assert d["train_time_s"] >= 15.0 and d["metrics"]["acc"] == 0.5
    for k in ("run_id", "member", "commit", "config", "seed", "gpu", "train_time_s", "peak_gpu_mem_mb"):
        assert k in d


def test_checkpoint_roundtrip_restores_everything(tmp_path):
    torch.manual_seed(0)
    m = torch.nn.Linear(4, 2)
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    m(torch.randn(3, 4)).sum().backward()
    opt.step()
    path = tmp_path / "c.pt"
    save_checkpoint(path, m, opt, step=7, extra={"history": [1, 2]})
    expected_rand = torch.rand(3)  # next random numbers after saving
    torch.rand(100)  # disturb the RNG
    m2 = torch.nn.Linear(4, 2)
    opt2 = torch.optim.Adam(m2.parameters(), lr=0.1)
    info = load_checkpoint(path, m2, opt2)
    assert info["step"] == 7 and info["extra"]["history"] == [1, 2]
    assert torch.equal(m.weight, m2.weight)
    assert opt2.state_dict()["state"].keys() == opt.state_dict()["state"].keys()
    assert torch.equal(torch.rand(3), expected_rand)  # RNG state restored
    assert not list(tmp_path.glob("*.tmp"))
