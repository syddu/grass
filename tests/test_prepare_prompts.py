import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "prepare_prompts", Path(__file__).parents[1] / "output/data-analysis/prepare_prompts.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def test_dedupe_keeps_first_and_handles_chat_format():
    df = pd.DataFrame({"prompt": [
        [{"role": "user", "content": "a"}], [{"role": "user", "content": "b"}],
        [{"role": "user", "content": "a"}], "c"]})
    out = pp.dedupe(df)
    assert list(out.prompt_text) == ["a", "b", "c"]
    assert list(out.dataset_index) == [0, 1, 2]


def test_sample_batches_disjoint_and_deterministic():
    a = pp.sample_batches(5000)
    b = pp.sample_batches(5000)
    assert a["profiling"].shape == (10, 32) and a["evaluation"].shape == (20, 32)
    allidx = np.concatenate([a["profiling"].ravel(), a["evaluation"].ravel()])
    assert len(set(allidx.tolist())) == 960
    assert (a["evaluation"] == b["evaluation"]).all()


def test_sample_batches_needs_enough_rows():
    with pytest.raises(ValueError):
        pp.sample_batches(959)


def test_split_records():
    df = pp.dedupe(pd.DataFrame({"prompt": [f"q{i}" for i in range(1000)]}))
    idx = pp.sample_batches(len(df))
    recs = pp.split_records(df, idx["profiling"], "profiling")
    assert len(recs) == 320
    assert recs[33]["batch_id"] == 1 and recs[33]["prompt_id"] == 1
    assert recs[0]["prompt_text"] == f"q{recs[0]['dataset_index']}"
