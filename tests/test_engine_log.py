"""Reduction of the engine's iteration log and the cost fit, on synthetic logs with known costs."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grass import engine_log as EL
from grass.engine_cost import FEATURES, design, fit_engine_cost

ROOT = Path(__file__).resolve().parents[1]
FORK_LOG = ROOT / "output" / "code" / "SparseSpec" / "serve" / "scheduler" / "iter_log.py"
CAPTURED = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640]
COEF = {"forwards": 5e-3, "idle": 3e-4, "q_exec": 20e-6, "kv_dense": 0.15e-6, "kv_draft": 0.4e-6,
        "qkv_extra": 0.03e-6, "moved": 9e-6, "request_iters": 4e-6}
LOG_COLUMNS = (["t_start", "t_admit", "t_prepare", "t_forward", "t_update", "t_end", "forward"]
               + ["n_active", "n_pending", "n_offloaded", "n_completed"]
               + [f"{kind}_{s}" for kind in ("n", "q", "kv", "qkv") for s in EL.STATES]
               + ["kv_full_active", "gpu_free_pages", "cpu_free_pages"]
               + ["graph_total", "graph_captured", "graph_padded", "spec_proposed", "spec_accepted"])


def synthetic_log(n_req: int, iters: int, k: int, async_cpu: bool = True, prompt: int = 120,
                  move_every: int = 0, seed: int = 0) -> tuple[dict, dict]:
    """A toy engine whose iteration times follow ``COEF`` exactly.

    ``k = 0`` is plain decoding. Otherwise each request cycles through k draft steps, one verify
    step of k + 1 tokens and one step without work, with the phases spread over the requests.
    Every ``move_every`` iterations 500 KV tokens are offloaded and later restored.
    """
    rng = np.random.default_rng(seed)
    c = {name: np.zeros(iters) for name in LOG_COLUMNS}
    ctx = np.full(n_req, float(prompt))
    off = np.arange(n_req) % (k + 2) if k else np.zeros(n_req, dtype=int)
    cpu_free, total, captured, padded = 10_000.0, 0.0, 0.0, 0.0
    gpu_time = np.zeros(iters)
    for j in range(iters):
        if k:
            phase = (j + off) % (k + 2)
            state = np.where(phase < k, 1, np.where(phase == k, 2, 3))
            q = np.where(state == 1, 1.0, np.where(state == 2, k + 1.0, 0.0))
            kv = np.where(state == 1, np.maximum(192.0, np.ceil(0.05 * ctx)), np.where(state == 2, ctx, 0.0))
            ctx = ctx + np.where(state == 2, rng.integers(1, k + 2, n_req), 0)
        else:
            state, q, kv = np.zeros(n_req, dtype=int), np.ones(n_req), ctx.copy()
            ctx = ctx + 1
        for i, s in enumerate(EL.STATES):
            m = state == i
            c[f"n_{s}"][j], c[f"q_{s}"][j] = m.sum(), q[m].sum()
            c[f"kv_{s}"][j], c[f"qkv_{s}"][j] = kv[m].sum(), (q[m] * kv[m]).sum()
        moved = 0.0
        if move_every and j % move_every == move_every // 2:
            moved = 500.0
            cpu_free += -500.0 if (j // move_every) % 2 == 0 else 500.0
        qt = q.sum()
        q_exec = float(EL.padded_size(np.array([qt]), CAPTURED)[0])
        c["forward"][j] = float(qt > 0)
        c["n_active"][j], c["kv_full_active"][j] = n_req, ctx.sum()
        c["gpu_free_pages"][j], c["cpu_free_pages"][j] = 1e6 - ctx.sum(), cpu_free
        c["graph_total"][j], c["graph_captured"][j], c["graph_padded"][j] = total, captured, padded
        total += qt
        if q_exec != qt or qt in CAPTURED:
            captured, padded = captured + qt, padded + (q_exec - qt)
        kv_dense = c["kv_normal"][j] + c["kv_verify"][j]
        gpu_time[j] = (COEF["forwards"] * (qt > 0) + COEF["idle"] * (qt == 0) + COEF["q_exec"] * q_exec
                       + COEF["kv_dense"] * kv_dense + COEF["kv_draft"] * c["kv_draft"][j]
                       + COEF["qkv_extra"] * ((c["qkv_normal"][j] - c["kv_normal"][j])
                                              + (c["qkv_verify"][j] - c["kv_verify"][j]))
                       + COEF["moved"] * moved + COEF["request_iters"] * n_req)
    # asynchronous engine: the work of iteration j is paid for in the loop of iteration j + 1
    loop = np.concatenate([[1e-4], gpu_time[:-1]]) if async_cpu else gpu_time
    c["t_end"] = np.cumsum(loop)
    c["t_start"] = c["t_end"] - loop
    for name, frac in (("t_admit", 0.1), ("t_prepare", 0.2), ("t_forward", 0.8), ("t_update", 0.95)):
        c[name] = c["t_start"] + frac * loop
    meta = {"page_size": 1, "captured_bsz": CAPTURED, "kv_capacity_pages": 1_000_000,
            "args": {"async_cpu": async_cpu}}
    return c, meta


def as_columns(table: np.ndarray) -> dict:
    return {name: table[:, i] for i, name in enumerate(EL.WINDOW_COLUMNS)}


def stack(tables: list[np.ndarray]) -> dict:
    return as_columns(np.concatenate(tables))


def test_padded_size_follows_the_engine_rule():
    q = np.array([0, 1, 3, 33, 64, 65, 129, 600, 641, 1000])
    assert EL.padded_size(q, CAPTURED).tolist() == [0, 1, 4, 64, 64, 128, 256, 640, 641, 1000]
    # a pass is padded only while the padding is less than the pass itself
    assert EL.padded_size(np.array([5]), [1, 16]).tolist() == [5]
    assert EL.padded_size(np.array([9]), [1, 16]).tolist() == [16]
    assert EL.padded_size(np.array([7.0]), []).tolist() == [7.0]


def test_per_iteration_times_counters_and_moves():
    cols, meta = synthetic_log(n_req=24, iters=300, k=6, move_every=50)
    it = EL.per_iteration(cols, meta)
    n = 300
    assert all(len(v) == n - 1 for v in it.values())
    assert it["seconds"].sum() == pytest.approx(cols["t_end"][n - 2] - cols["t_start"][0])
    assert it["seconds_next"].sum() == pytest.approx(cols["t_end"][n - 1] - cols["t_end"][0])
    stages = sum(it[s] for s in ("s_admit", "s_prepare", "s_forward", "s_update", "s_tail"))
    assert np.allclose(stages, it["seconds"])
    q = sum(cols[f"q_{s}"] for s in EL.STATES)[: n - 1]
    assert np.array_equal(it["q_total"], q)
    assert np.array_equal(it["q_exec"], EL.padded_size(q, CAPTURED))
    assert it["q_eager"].sum() == 0
    assert it["offload_tokens"].sum() == 1500 and it["restore_tokens"].sum() == 1500   # iterations 25..275
    assert EL.padding_check(cols, meta)["iterations_differing"] == 0


def test_eager_passes_are_not_counted_as_padded():
    cols, meta = synthetic_log(n_req=700, iters=20, k=0)   # 700 query tokens: above the largest graph
    it = EL.per_iteration(cols, meta)
    assert np.all(it["q_exec"] == 700) and np.all(it["q_eager"] == 700)


def test_per_iteration_refuses_inconsistent_counters():
    cols, meta = synthetic_log(n_req=8, iters=50, k=0)
    cols["graph_total"] = cols["graph_total"] * 2
    with pytest.raises(ValueError, match="disagree"):
        EL.per_iteration(cols, meta)
    with pytest.raises(ValueError):
        EL.per_iteration({k: v[:1] for k, v in cols.items()}, meta)


def test_windows_add_up_to_the_run():
    cols, meta = synthetic_log(n_req=24, iters=300, k=4, move_every=40)
    table = EL.windows(cols, meta, size=64)
    t = as_columns(table)
    it = EL.per_iteration(cols, meta)
    assert t["iterations"].tolist() == [64, 64, 64, 64, 43]           # 299 iterations kept
    assert t["iter_lo"].tolist() == [0, 64, 128, 192, 256] and t["iter_hi"][-1] == 299
    for name in EL.SUM_COLUMNS:
        assert t[name].sum() == pytest.approx(it[name].sum()), name
    assert t["completed_last"].tolist() == [0] * 5 and t["active_mean"].tolist() == [24] * 5
    assert t["t_end_last"][-1] == pytest.approx(cols["t_end"][298])
    with pytest.raises(ValueError):
        EL.windows(cols, meta, size=0)


def test_csv_roundtrip(tmp_path):
    cols, meta = synthetic_log(n_req=8, iters=200, k=2)
    table = EL.windows(cols, meta, size=64)
    EL.write_csv(tmp_path / "sub" / "run.csv", table, {"run": "grid-b008-k02", "gpu": "l40s"})
    lines = (tmp_path / "sub" / "run.csv").read_text().splitlines()
    assert lines[0].split(",") == ["run", "gpu"] + EL.WINDOW_COLUMNS and len(lines) == 1 + len(table)
    back = np.array([[float(x) for x in line.split(",")[2:]] for line in lines[1:]])
    assert np.allclose(back, table, rtol=1e-6)
    assert lines[1].startswith("grid-b008-k02,l40s,0,0,64,64,")


def grid_tables(async_cpu: bool = True) -> list[np.ndarray]:
    tables = []
    for b in (1, 4, 16, 32, 48, 96, 128):
        for k in (0, 2, 6, 10):
            cols, meta = synthetic_log(n_req=b, iters=700, k=k, async_cpu=async_cpu,
                                       move_every=90 if (b, k) in ((48, 6), (96, 0), (16, 2)) else 0, seed=b + k)
            tables.append(EL.windows(cols, meta, size=64))
    return tables


def test_fit_recovers_the_costs_of_the_toy_engine():
    t = stack(grid_tables())
    assert np.linalg.matrix_rank(design(t) / design(t).max(axis=0)) == len(FEATURES)
    m = fit_engine_cost(t, "seconds_next", gpu="toy", source="test")
    for f in FEATURES:
        assert m.coef[f] == pytest.approx(COEF[f], rel=2e-3), f
    assert m.heldout_median_abs_rel_error < 1e-4
    assert m.verify_read_factor == pytest.approx(COEF["qkv_extra"] / COEF["kv_dense"], rel=5e-3)
    assert np.allclose(m.predict(t), t["seconds_next"], rtol=1e-3)


def test_the_time_column_matters_for_an_asynchronous_engine():
    """Windows of the toy engine's own loop times fit worse than the times one iteration later."""
    t = stack(grid_tables())
    right = fit_engine_cost(t, "seconds_next", gpu="toy", source="test")
    wrong = fit_engine_cost(t, "seconds", gpu="toy", source="test")
    assert right.heldout_median_abs_rel_error < wrong.heldout_median_abs_rel_error
    t_sync = stack(grid_tables(async_cpu=False))
    sync = fit_engine_cost(t_sync, "seconds", gpu="toy", source="test")
    assert sync.heldout_median_abs_rel_error < 1e-4


def test_fit_needs_enough_windows_and_json_has_the_factor(tmp_path):
    cols, meta = synthetic_log(n_req=8, iters=200, k=2)
    with pytest.raises(ValueError, match="usable windows"):
        fit_engine_cost(as_columns(EL.windows(cols, meta)), "seconds_next", gpu="toy", source="test")
    m = fit_engine_cost(stack(grid_tables()), "seconds_next", gpu="toy", source="test")
    m.to_json(tmp_path / "m.json")
    d = json.loads((tmp_path / "m.json").read_text())
    assert set(d["coef"]) == set(FEATURES) and d["verify_read_factor"] == pytest.approx(m.verify_read_factor)


@pytest.mark.skipif(not FORK_LOG.exists(), reason="engine submodule not checked out")
def test_the_engine_side_log_is_readable_by_the_reduction(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("iter_log", FORK_LOG)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert list(mod.COLUMNS) == LOG_COLUMNS            # the toy log above has the engine's columns

    sums = mod.state_sums(np.array([0, 1, 1, 2, 3]), np.array([1, 1, 1, 7, 0]), np.array([900, 192, 200, 1000, 0]))
    assert sums.tolist() == [1, 2, 1, 1,  1, 2, 7, 0,  900, 392, 1000, 0,  900, 392, 7000, 0]
    with pytest.raises(ValueError):
        mod.state_sums(np.array([0, 4]), np.array([1, 1]), np.array([1, 1]))

    monkeypatch.delenv(mod.ENV_VAR, raising=False)
    assert mod.IterLog.from_env() is None              # off unless the variable is set
    path = tmp_path / "run" / "iter_log.npz"
    monkeypatch.setenv(mod.ENV_VAR, str(path))
    log = mod.IterLog.from_env()
    log._rows = np.zeros((4, len(mod.COLUMNS)))        # force the buffer to grow

    def req(state, full, loaded):
        return SimpleNamespace(status=SimpleNamespace(value=state), len_kv_cache=full, len_loading_kv_cache=loaded)

    import array
    model = SimpleNamespace(num_total_tokens=0, num_captured_tokens=0, num_padded_tokens=0)
    pool = SimpleNamespace(num_free_pages=5000, _free_cpu=list(range(100)), capacity=6000, page_size=1)
    sched = SimpleNamespace(active_requests=[], offload_requests=[], kv_pool=pool, model=model)
    for j in range(10):
        log.mark("t_start")
        sched.active_requests = [req(1, 400 + j, 192), req(2, 500 + j, 500 + j), req(3, 300, 0)]
        log.mark("t_admit")
        if j == 4:   # an iteration in which every request waits: the engine passes None
            sched.active_requests = [req(3, 300, 0)] * 3
            log.snapshot(sched, None, n_pending=2, n_completed=j)
        else:
            log.snapshot(sched, {"token_indptr": array.array("i", [0, 1, 8, 8])}, n_pending=2, n_completed=j)
            model.num_total_tokens += 8
            model.num_captured_tokens += 8
        log.mark("t_prepare"); log.mark("t_forward"); log.mark("t_update")
        log.set_spec_counters(6 * (j + 1), 5 * (j + 1))
        log.mark("t_end")
        log.commit()
    assert len(log) == 10
    log.save({"page_size": 1, "captured_bsz": [1, 2, 4, 8], "kv_capacity_pages": 6000})

    cols, meta = EL.load(path)
    assert set(LOG_COLUMNS) == set(cols) and meta["kv_capacity_pages"] == 6000
    assert cols["forward"].tolist() == [1, 1, 1, 1, 0, 1, 1, 1, 1, 1]
    assert cols["q_verify"][0] == 7 and cols["kv_draft"][0] == 192 and cols["qkv_verify"][3] == 7 * 503
    assert cols["n_stall"][4] == 3 and cols["kv_full_active"][0] == 400 + 500 + 300
    assert np.all(np.diff(cols["t_end"]) >= 0) and cols["t_start"][0] == 0
    table = EL.windows(cols, meta, size=4)
    t = as_columns(table)
    assert t["iterations"].tolist() == [4, 4, 1] and t["q_total"].tolist() == [32, 24, 8]
    assert t["forwards"].tolist() == [4, 3, 1] and t["spec_accepted_last"].tolist() == [20, 40, 45]
