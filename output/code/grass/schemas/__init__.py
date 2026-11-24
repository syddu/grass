"""The five shared interfaces of the project.

These definitions change only on ``main``. Every worktree (engine, data and
scheduling, cost model and control) imports them from here, so the simulator
and the engine hooks cannot drift apart.

1. ``TraceRow``        one dense response recorded by ``gen_traces.py``
2. ``CostModel``       per-iteration cost model file (``results/cost_model.json``)
3. ``StateSnapshot``   what a policy or predictor is allowed to see at a decision
4. ``IterLogRow``      one engine or simulator iteration (same columns in both)
5. ``run_dir``         where a run's config, commit hash and logs live
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SCHEMA_VERSION = 1

FINISH_REASONS = ("stop", "length")
REQUEST_STATUSES = ("queued", "running", "paused", "finished")
STAGES = ("dense", "draft", "verify", "prefill")
REGIMES = ("R1", "R2", "R3", "R1-16K")
ARMS = tuple(f"A{i}" for i in range(15))  # A0..A14; A14 = tuned fixed k + group-interleaved admission


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


# 1. Trace schema -----------------------------------------------------------

@dataclass(frozen=True)
class TraceRow:
    """One dense response. One row per (batch, prompt, sample)."""

    split: str                 # "profiling" or "evaluation"
    batch_id: int              # index of the batch inside its split
    prompt_id: int             # index of the prompt inside the batch (the GRPO group)
    sample_id: int             # index of the response inside the group
    dataset_index: int         # row of the prompt in the de-duplicated dataset
    seed: int                  # sampling seed used for this response
    prompt_tokens: int         # length of the tokenized prompt
    token_ids: list[int]       # generated token ids, generation only
    logprobs: list[float]      # log-probability of each sampled token, natural log
    finish_reason: str         # "stop" (natural end) or "length" (hit the cap)
    token_cap: int             # cap used at generation time (16,384 for stored traces)

    def __post_init__(self) -> None:
        _check(self.split in ("profiling", "evaluation"), f"bad split {self.split!r}")
        _check(self.finish_reason in FINISH_REASONS, f"bad finish_reason {self.finish_reason!r}")
        _check(len(self.token_ids) == len(self.logprobs), "token_ids and logprobs differ in length")
        _check(0 < len(self.token_ids) <= self.token_cap, "length outside (0, token_cap]")
        _check(
            (self.finish_reason == "length") == (len(self.token_ids) == self.token_cap)
            or self.finish_reason == "stop",
            "finish_reason 'length' requires length == token_cap",
        )

    @property
    def length(self) -> int:
        return len(self.token_ids)

    def truncated(self, cap: int) -> "TraceRow":
        """The same response under a smaller token cap (used for the 8,192 workload)."""
        _check(0 < cap <= self.token_cap, "cap must be in (0, token_cap]")
        if self.length <= cap and self.finish_reason == "stop":
            return dataclasses.replace(self, token_cap=cap)
        if self.length < cap:  # hit the old cap below the new one: impossible
            raise ValueError("response shorter than cap but marked 'length'")
        return dataclasses.replace(
            self,
            token_ids=self.token_ids[:cap],
            logprobs=self.logprobs[:cap],
            finish_reason="length",
            token_cap=cap,
        )


TRACE_COLUMNS = tuple(f.name for f in dataclasses.fields(TraceRow))


# 2. Cost-model file --------------------------------------------------------

@dataclass(frozen=True)
class CostModel:
    """T_iter = theta0 + theta1 * query_tokens + theta2 * kv_tokens_read (seconds)."""

    theta0: float              # fixed cost per engine iteration, seconds
    theta1: float              # seconds per query token in the forward pass
    theta2: float              # seconds per KV token read by attention
    provisional: bool          # True until fitted on measurements from the engine
    gpu: str                   # e.g. "L40S"
    model: str                 # e.g. "Qwen/Qwen3-1.7B"
    source: str                # where the numbers came from (script, commit, date)
    heldout_median_abs_rel_error: Optional[float] = None
    lookup: Optional[dict[str, Any]] = None   # optional table replacing the linear form
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _check(self.theta0 >= 0 and self.theta1 >= 0 and self.theta2 >= 0, "thetas must be >= 0")

    def iter_time(self, query_tokens: float, kv_tokens_read: float) -> float:
        if self.lookup is not None:
            raise NotImplementedError("lookup-table cost models are evaluated by grass.cost_model")
        return self.theta0 + self.theta1 * query_tokens + self.theta2 * kv_tokens_read

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")

    @classmethod
    def from_json(cls, path: str | Path) -> "CostModel":
        return cls(**json.loads(Path(path).read_text()))


# 3. State snapshot ---------------------------------------------------------

@dataclass(frozen=True)
class RequestState:
    """What the scheduler can know about one request at a decision point.

    True lengths are deliberately absent: only the clairvoyant predictor gets
    them, through a separate argument, never through this snapshot.
    """

    request_id: int
    group_id: int              # prompt_id of the GRPO group
    status: str                # queued | running | paused | finished
    tokens_generated: int
    context_tokens: int        # prompt + generated tokens, i.e. live KV length
    draft_len: int             # current draft length k (0 = plain decoding)
    cycles: int = 0            # speculative cycles completed so far
    drafted: int = 0           # draft tokens proposed so far
    accepted: int = 0          # draft tokens accepted so far
    finish_reason: Optional[str] = None   # set only when status == "finished"

    def __post_init__(self) -> None:
        _check(self.status in REQUEST_STATUSES, f"bad status {self.status!r}")
        _check(self.accepted <= self.drafted, "accepted > drafted")
        _check((self.finish_reason is not None) == (self.status == "finished"),
               "finish_reason must be set exactly for finished requests")


@dataclass(frozen=True)
class StateSnapshot:
    iteration: int
    time_s: float
    slot_limit: int            # current concurrency limit (set by AIMD)
    kv_budget_tokens: int      # KV tokens that fit on the GPU
    kv_used_tokens: int        # KV tokens of running requests
    token_cap: int
    requests: tuple[RequestState, ...] = field(default_factory=tuple)

    def by_status(self, status: str) -> tuple[RequestState, ...]:
        return tuple(r for r in self.requests if r.status == status)

    def group(self, group_id: int) -> tuple[RequestState, ...]:
        return tuple(r for r in self.requests if r.group_id == group_id)


# 4. Iteration log ----------------------------------------------------------

@dataclass(frozen=True)
class IterLogRow:
    """One engine (or simulator) iteration. Written as one parquet row."""

    iteration: int
    t_start_s: float           # seconds since batch submission
    duration_s: float
    active_requests: int
    query_tokens: int          # tokens in this forward pass
    kv_tokens_read: int        # KV tokens attended to in this forward pass
    n_dense: int               # requests in each stage this iteration
    n_draft: int
    n_verify: int
    n_prefill: int
    slot_limit: int
    kv_used_tokens: int
    offloads: int              # requests paused and moved to CPU this iteration
    restores: int
    kv_tokens_moved: int       # offloaded + restored KV tokens this iteration
    tokens_committed: int
    scheduler_s: float         # time spent in scheduling decisions this iteration
    source: str = "engine"     # "engine" or "sim"


ITERLOG_COLUMNS = tuple(f.name for f in dataclasses.fields(IterLogRow))


# 5. Run directory layout ---------------------------------------------------

RUN_FILES = ("config.json", "commit.txt", "iterlog.parquet", "requests.parquet", "summary.json")


def run_dir(root: str | Path, regime: str, batch_id: int, arm: str) -> Path:
    """``<root>/<regime>/<batch>/<arm>/`` holding the files in ``RUN_FILES``."""
    _check(regime in REGIMES, f"unknown regime {regime!r}")
    _check(arm in ARMS, f"unknown arm {arm!r}")
    _check(batch_id >= 0, "batch_id must be >= 0")
    return Path(root) / regime / f"batch{batch_id:02d}" / arm


def example(name: str) -> dict[str, Any]:
    """Load one of the JSON examples shipped next to this module."""
    return json.loads((Path(__file__).parent / "examples" / f"{name}.json").read_text())
