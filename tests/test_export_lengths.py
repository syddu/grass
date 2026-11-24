import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

DA = Path(__file__).resolve().parents[1] / "output" / "data-analysis"


def write_trace(path: Path, split: str, batch: int, seed: int = 0, drop_last: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(32):
        for s in range(8):
            n = int(rng.integers(5, 60))
            rows.append({"split": split, "batch_id": batch, "prompt_id": p, "sample_id": s, "dataset_index": 1000 + p,
                         "seed": 7, "prompt_tokens": 90 + p, "token_ids": list(range(n)), "logprobs": [-0.1] * n,
                         "finish_reason": "stop", "token_cap": 16384})
    df = pd.DataFrame(rows[:-1] if drop_last else rows)
    df.to_parquet(path / f"{split}-batch{batch:02d}-16k.parquet", index=False)
    return df


def run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(DA / script), *args], capture_output=True, text=True)


def test_export_roundtrip_and_stats_from_length_tables(tmp_path):
    pytest.importorskip("pyarrow")
    traces, out = tmp_path / "traces", tmp_path / "lengths"
    traces.mkdir()
    dfs = [write_trace(traces, "profiling", b, seed=b) for b in range(2)]
    (traces / "timing.jsonl").write_text('{"split": "profiling", "batch_id": 1, "seconds": 3.0}\n')
    r = run("export_lengths.py", "--traces", str(traces), "--split", "profiling", "--out", str(out))
    assert r.returncode == 0, r.stderr
    got = pd.read_csv(out / "profiling-batch01.csv")
    assert len(got) == 256
    want = dfs[1].assign(length=dfs[1]["token_ids"].map(len))
    merged = got.merge(want, on=["batch_id", "prompt_id", "sample_id"], suffixes=("", "_w"))
    assert (merged["length"] == merged["length_w"]).all() and (merged["prompt_tokens"] == merged["prompt_tokens_w"]).all()
    assert (out / "profiling-batch01.timing.json").exists() and not (out / "profiling-batch00.timing.json").exists()

    # the statistics script gives the same answer from the length tables as from the traces
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert run("workload_stats.py", "--traces", str(traces), "--out", str(a)).returncode == 0
    assert run("workload_stats.py", "--lengths", str(out), "--out", str(b)).returncode == 0
    assert a.read_text() == b.read_text()


def test_export_refuses_evaluation_before_freeze_and_incomplete_batches(tmp_path):
    pytest.importorskip("pyarrow")
    traces = tmp_path / "traces"
    traces.mkdir()
    write_trace(traces, "evaluation", 0)
    r = run("export_lengths.py", "--traces", str(traces), "--split", "evaluation", "--out", str(tmp_path / "o"))
    assert r.returncode != 0 and "freeze" in r.stderr
    write_trace(traces, "profiling", 0, drop_last=True)
    r = run("export_lengths.py", "--traces", str(traces), "--split", "profiling", "--out", str(tmp_path / "o"))
    assert r.returncode != 0 and "expected 32 prompts" in r.stderr
