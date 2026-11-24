import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DA = Path(__file__).resolve().parents[1] / "output" / "data-analysis"
spec = importlib.util.spec_from_file_location("eval_predictors", DA / "eval_predictors.py")
EP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EP)


def write_batches(path: Path, n_batches: int, sigma_b: float, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for b in range(n_batches):
        rows = []
        for p in range(32):
            u = rng.normal(0, sigma_b)
            for s in range(8):
                n = int(np.exp(8.6 + u + rng.normal(0, 0.3)))
                rows.append({"split": "profiling", "batch_id": b, "prompt_id": p, "sample_id": s, "dataset_index": p,
                             "prompt_tokens": 100, "length": min(max(n, 1), 16384),
                             "finish_reason": "length" if n >= 16384 else "stop"})
        pd.DataFrame(rows).to_csv(path / f"profiling-batch{b:02d}.csv", index=False)


def test_auc_and_rank_scores():
    assert EP.auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])) == 0.75
    assert EP.auc(np.array([0.5, 0.5, 0.5]), np.array([True, False, False])) == 0.5      # ties: half credit
    assert np.isnan(EP.auc(np.array([0.1, 0.2]), np.array([True, True])))
    rho, area = EP.rank_scores(np.array([5.0, 5.0, 5.0]), np.array([0.2, 0.2, 0.2]), np.array([1, 9, 9]), 9)
    assert np.isnan(rho) and area == 0.5                                                 # no rank information
    rho, area = EP.rank_scores(np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2, 0.9]), np.array([10, 20, 30]), 30)
    assert rho == 1.0 and area == 1.0


def test_snapshot_marks_finished_responses():
    v = EP.snapshot(np.array([0, 0, 1]), np.array([100, 900, 8192]), 500, 8192)
    assert v.generated.tolist() == [100, 500, 500]
    assert (v.status == EP.FINISHED).tolist() == [True, False, False]


def test_end_to_end_group_information_helps_when_groups_differ(tmp_path):
    write_batches(tmp_path, n_batches=3, sigma_b=0.6)
    out = subprocess.run([sys.executable, str(DA / "eval_predictors.py"), "--lengths", str(tmp_path),
                          "--out", str(tmp_path / "eval.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    d = json.loads((tmp_path / "eval.json").read_text())
    assert d["prompts"] == 96 and d["batches"] == [0, 1, 2] and len(d["models"]) == 4
    start = d["scores"]["0"]
    # nothing is known at the start: no rank information for anyone, and both censored predictors agree
    assert start["group_aware"]["auc"] == 0.5 and start["group_aware"]["folds_with_rank_information"] == 0
    assert start["group_aware"]["brier"] == start["group_blind"]["brier"]
    late = d["scores"]["4096"]
    assert late["group_aware"]["spearman"] > 0.4 and late["group_aware"]["auc"] > 0.7
    assert late["group_aware"]["brier"] < min(late["group_blind"]["brier"], late["seer_max"]["brier"])
    assert late["group_aware"]["mae_tokens"] < late["group_blind"]["mae_tokens"]
    assert sum(c["n"] for c in late["group_aware"]["calibration_fifths"]) == late["group_aware"]["n"]


def test_refuses_evaluation_data(tmp_path):
    write_batches(tmp_path, n_batches=1, sigma_b=0.5)
    f = tmp_path / "profiling-batch00.csv"
    f.write_text(f.read_text().replace("profiling,", "evaluation,"))
    out = subprocess.run([sys.executable, str(DA / "eval_predictors.py"), "--lengths", str(tmp_path),
                          "--out", str(tmp_path / "eval.json")], capture_output=True, text=True)
    assert out.returncode != 0 and "only profiling data" in out.stderr
