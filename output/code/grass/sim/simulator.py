"""Iteration-level simulator of one synchronous rollout batch on one engine replica.

It follows the public SparseSpec engine as read at commit 5c9616c (see the project's engine notes),
with S3R's AIMD concurrency controller on top:

* One request is admitted per iteration, only while no request is paused or being restored, no
  request is still prefilling, the slot limit is not reached and its prompt fits.
* Memory pressure pauses requests (their KV moves to host memory) until the next iteration fits.
  Paused requests are restored before anything new is admitted, 1,024 tokens per iteration.
* A request with draft length k spends k draft iterations, one verify iteration and ``verify_wait``
  iterations out of the batch (the engine's delayed verification, 1 by default), then commits the
  accepted drafts plus one token. Draft length 0 is plain decoding, one token per iteration.
* The time of an iteration comes from the cost model: its query tokens and the KV tokens it reads.
  With ``SimConfig.engine`` set it comes from the engine cost form instead (``grass.engine_cost``):
  query tokens padded to CUDA-graph sizes, separate prices for full and sparse KV reads and for the
  extra query tokens of a verify step, a cost per active request, and the cost of moving KV.
* Paused KV lives in the engine's host store, which has a fixed size. ``host_budget`` is that size
  in tokens; a schedule that needs more is infeasible and raises.

Simplifications, all of which the engine timings will test:

* KV read per request and iteration: the full context for plain decoding, verify and prefill, the
  sparse budget ``max(min_budget, ratio * context)`` for a draft step. A verify step reads its
  context once, not once per verified token.
* KV moves between GPU and host in chunks of ``transfer_chunk`` tokens, as in the engine. Under
  memory pressure the victim is moved out chunk by chunk, within one scheduling step, only until the
  iteration fits, so a request can be paused with part of its KV still on the GPU; that request is
  the next to be moved further out, and the first to be brought back. Restoring moves one chunk
  per iteration. The cost is ``transfer_s_per_token`` per token moved, in either direction.
* Acceptance is a draw from a position-wise survival curve. The uniform number behind the draw is
  indexed by (request, tokens generated so far), so two policies that reach the same point of the
  same response see the same draw: comparisons between arms use common random numbers.
* Per-request draft lengths are allowed. The public engine has one global draft length; whether the
  evaluated arm may use per-request values is decided at gate G0.

The policy sees a ``View`` of the state. True response lengths are not in it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

import numpy as np

from grass.cost_model import iter_time
from grass.engine_cost import IterCost
from grass.schemas import CostModel

QUEUED, PREFILL, RUNNING, PAUSED, RESTORING, FINISHED = range(6)


@dataclass(frozen=True)
class AIMD:
    """S3R's concurrency controller (its Eq. 18). Branches are checked in this order, so the limit
    grows at low utilisation even when requests are waiting to be restored."""

    c_min: float
    c_max: float
    delta: float = 5.0
    beta: float = 0.7
    u_low: float = 0.80
    u_high: float = 0.95
    o_th: int = 3
    c0: Optional[float] = None   # not given by S3R; default is c_min. The reference code starts at c_max.
    # When the limit backs off: "or" is S3R's Eq. 18 (utilisation high or more than o_th paused);
    # "and" is the authors' reference code (DynamicAdmissionController.update: both at once).
    backoff: str = "or"

    def __post_init__(self) -> None:
        if not (0 < self.c_min <= self.c_max and 0 < self.beta < 1 and self.u_low < self.u_high):
            raise ValueError("inconsistent AIMD constants")
        if self.backoff not in ("or", "and"):
            raise ValueError("backoff must be 'or' or 'and'")

    def start(self) -> float:
        return self.c_min if self.c0 is None else self.c0

    def update(self, c: float, utilisation: float, paused_waiting: int) -> float:
        if utilisation < self.u_low:
            c = c + self.delta
        elif ((utilisation > self.u_high and paused_waiting > self.o_th) if self.backoff == "and"
              else (utilisation > self.u_high or paused_waiting > self.o_th)):
            c = math.floor(self.beta * c)
        return min(max(c, self.c_min), self.c_max)


# Figure 9 of S3R (version 2), Qwen3-1.7B at training step 20: share of cycles in which the first j
# draft tokens are all accepted, j = 1..6. Positions 7 to 10 are our extrapolation with the last
# conditional rate (0.629 / 0.689). Used only until our own acceptance measurements exist.
S3R_SURVIVAL_1P7B = (0.950, 0.887, 0.820, 0.753, 0.689, 0.629)


@dataclass(frozen=True)
class AcceptanceModel:
    """``survival[j - 1]`` is the probability that the first j draft tokens are all accepted."""

    survival: tuple[float, ...]
    source: str

    def __post_init__(self) -> None:
        s = np.asarray(self.survival, dtype=float)
        if len(s) == 0 or np.any(s < 0) or np.any(s > 1) or np.any(np.diff(s) > 1e-12):
            raise ValueError("survival must be non-increasing and inside [0, 1]")

    @classmethod
    def geometric(cls, p: float, k_max: int = 10) -> "AcceptanceModel":
        return cls(tuple(p**j for j in range(1, k_max + 1)), f"geometric, per-token acceptance {p}")

    @classmethod
    def s3r_qwen3_1p7b(cls, k_max: int = 10) -> "AcceptanceModel":
        s = list(S3R_SURVIVAL_1P7B)
        while len(s) < k_max:
            s.append(s[-1] * S3R_SURVIVAL_1P7B[-1] / S3R_SURVIVAL_1P7B[-2])
        return cls(tuple(s[:k_max]), "S3R v2 Figure 9, Qwen3-1.7B step 20; positions 7-10 extrapolated")

    def accepted(self, u: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Accepted draft tokens for uniform draws ``u`` and draft lengths ``k`` (element-wise)."""
        if np.any(np.asarray(k) > len(self.survival)):
            raise ValueError("draft length beyond the acceptance model")
        s = np.asarray(self.survival)
        return np.minimum(k, (s[None, :] > np.asarray(u)[:, None]).sum(axis=1))

    def tau(self, k: int) -> float:
        """Expected tokens per cycle with draft length k."""
        return 1.0 + float(np.sum(self.survival[:k]))


@dataclass(frozen=True)
class SimConfig:
    limit: int                       # slot limit when there is no AIMD controller
    kv_budget: int                   # live KV tokens that fit on the GPU; 0 = memory never binds
    cost: CostModel
    acceptance: AcceptanceModel
    token_cap: int = 8192
    aimd: Optional[AIMD] = None
    sparse_ratio: float = 0.05
    min_budget: int = 192
    prefill_chunk: int = 2048
    transfer_chunk: int = 1024
    transfer_s_per_token: float = 0.0
    verify_wait: int = 1
    # KV tokens a verify step reads, as context * (1 + verify_read_factor * k). 0: the k + 1 query
    # tokens of a request share one pass over its KV (attention limited by memory bandwidth). 1: each
    # query token costs a full pass (attention limited by compute). Which is closer is measured in
    # the engine (plan Task 7); until then both are run to bracket the answer.
    verify_read_factor: float = 0.0
    # Engine cost form. When set it replaces cost, verify_read_factor and transfer_s_per_token.
    engine: Optional[IterCost] = None
    host_budget: int = 0             # KV tokens the host store holds for paused requests; 0 = no limit
    # A request that starts or resumes speculating waits until its cycle is in step with the running
    # requests of the same draft length (at most one cycle). Then all of them draft, verify and wait in
    # the same iterations, and the wait iteration needs no forward pass. The engine as shipped does
    # not do this: requests keep the phase they were admitted or restored with.
    align_cycles: bool = False
    # With align_cycles: whether a restored request is brought back in step as well. False is the
    # engine's "naive" phase assignment: a new request joins the phase most requests are in, a
    # restored one continues from the phase it was paused in.
    align_restored: bool = True
    # Bring every request that starts a cycle in step, not only new and resumed ones, while at most
    # this many requests run (0 = never). The engine fork's batch policy "adaptive" (GRASS_STEP_BELOW):
    # phases mixed while the batch is large, in step once it has drained.
    align_below: int = 0
    # Per-request acceptance. Request i accepts as if every survival probability were raised to the
    # power exp(acceptance_spread * z_i), z_i standard normal, so 0 gives every request the same curve
    # (the default, and the simulator's behaviour before this option). acceptance_group_share is the
    # share of the variance of z that is common to the requests of one GRPO group. Measured in the
    # L40S grid runs: tokens per cycle differ between requests 4 to 9 times more than one curve gives
    # (``acceptance_spread.py``); the group share is not measured yet.
    acceptance_spread: float = 0.0
    acceptance_group_share: float = 0.0
    seed: int = 0
    max_iterations: int = 5_000_000
    # Extra seconds per iteration while the shortest draft length among the speculating requests is k,
    # as ((k, seconds), ...). An empirical correction: the engine cost was fitted on plain decoding and
    # draft length 6 only, and it underpredicts the L40S grid runs at draft lengths 2 and 4.
    short_draft_s: tuple = ()


@dataclass
class View:
    """What a policy may look at. Arrays are indexed by request and must not be modified."""

    iteration: int
    time_s: float
    slot_limit: int
    kv_budget: int
    kv_used: int
    token_cap: int
    group: np.ndarray           # GRPO group of each request
    arrival: np.ndarray         # position in the trainer's submission order
    status: np.ndarray          # QUEUED .. FINISHED
    prompt_tokens: np.ndarray
    generated: np.ndarray       # tokens committed so far (final length once finished)
    draft_len: np.ndarray       # draft length of the current cycle (0 = plain decoding)
    cycles: np.ndarray
    drafted: np.ndarray
    accepted: np.ndarray
    last_restored: np.ndarray   # iteration at which the request last came back from a pause, -1 if never

    @property
    def context(self) -> np.ndarray:
        return self.prompt_tokens + self.generated

    @property
    def hit_cap(self) -> np.ndarray:
        return (self.status == FINISHED) & (self.generated >= self.token_cap)


class Policy(Protocol):
    name: str

    def admit(self, view: View, queued: np.ndarray) -> int: ...
    def pause(self, view: View, running: np.ndarray) -> int: ...
    def restore(self, view: View, paused_in_order: Sequence[int]) -> int: ...
    def draft_len(self, view: View, starting: np.ndarray) -> np.ndarray: ...


@dataclass
class SimResult:
    makespan_s: float
    iterations: int
    tokens: int
    offloads: int
    restores: int
    kv_tokens_moved: int
    peak_kv_used: int
    peak_host_used: int
    admit_iteration: np.ndarray
    finish_iteration: np.ndarray
    finish_time_s: np.ndarray
    queued_iterations: np.ndarray     # iterations spent waiting for admission
    paused_iterations: np.ndarray     # iterations spent paused or being restored
    cycles: np.ndarray
    drafted: np.ndarray
    accepted: np.ndarray
    iterlog: list = field(default_factory=list)

    def summary(self) -> dict:
        drafted = int(self.drafted.sum())
        return {
            "makespan_s": self.makespan_s, "iterations": self.iterations, "tokens": self.tokens,
            "offloads": self.offloads, "restores": self.restores, "kv_tokens_moved": self.kv_tokens_moved,
            "peak_kv_used": self.peak_kv_used, "peak_host_used": self.peak_host_used,
            "mean_queued_iterations": float(self.queued_iterations.mean()),
            "mean_paused_iterations": float(self.paused_iterations.mean()),
            "acceptance": (float(self.accepted.sum()) / drafted) if drafted else None,
        }


def simulate(prompt_tokens: Sequence[int], lengths: Sequence[int], groups: Sequence[int],
             policy: Policy, cfg: SimConfig, log: bool = False, *, acc_power=None,
             uniforms=None) -> SimResult:
    """Run one batch. ``lengths`` are the true response lengths under ``cfg.token_cap``; requests are
    given in the trainer's submission order. ``acc_power`` (one positive number per request) and
    ``uniforms`` (one row of draws per request) replace the internal draws, so that a request keeps its
    acceptance when a batch is split over several engines in different ways."""
    prompt = np.asarray(prompt_tokens, dtype=np.int64)
    length = np.asarray(lengths, dtype=np.int64)
    group = np.asarray(groups, dtype=np.int64)
    n = len(length)
    if not (len(prompt) == n == len(group)) or n == 0:
        raise ValueError("prompt_tokens, lengths and groups must have the same non-zero size")
    if np.any(length < 1) or np.any(length > cfg.token_cap) or np.any(prompt < 1):
        raise ValueError("lengths must be in [1, token_cap] and prompts non-empty")
    if cfg.kv_budget and np.any(prompt + length + len(cfg.acceptance.survival) + 1 > cfg.kv_budget):
        raise ValueError("a single request does not fit in the KV budget")

    rng = np.random.default_rng(cfg.seed)
    # one uniform per (request, token position): common random numbers across policies
    if uniforms is None:
        uniforms = rng.random((n, int(length.max()) + 1), dtype=np.float32)
    elif uniforms.shape[0] != n or uniforms.shape[1] < int(length.max()) + 1:
        raise ValueError("uniforms must have one row per request and a column per token position")
    if acc_power is not None:
        acc_power = np.asarray(acc_power, dtype=float)
        if acc_power.shape != (n,) or np.any(acc_power <= 0):
            raise ValueError("acc_power must be one positive number per request")
    elif cfg.acceptance_spread > 0:
        # a separate stream, so that the uniforms stay common random numbers whatever the spread
        hrng = np.random.default_rng([cfg.seed, 1])
        share = float(np.clip(cfg.acceptance_group_share, 0.0, 1.0))
        _, ginv = np.unique(group, return_inverse=True)
        z = np.sqrt(share) * hrng.standard_normal(int(ginv.max()) + 1)[ginv] + np.sqrt(1 - share) * hrng.standard_normal(n)
        acc_power = np.exp(cfg.acceptance_spread * z)

    status = np.full(n, QUEUED, dtype=np.int64)
    prefilled = np.zeros(n, dtype=np.int64)
    gen = np.zeros(n, dtype=np.int64)
    k_cur = np.zeros(n, dtype=np.int64)
    phase = np.zeros(n, dtype=np.int64)       # iterations done in the current cycle
    hold = np.zeros(n, dtype=np.int64)        # iterations a running request still waits (align_cycles)
    restored = np.zeros(n, dtype=np.int64)    # KV tokens a paused or restoring request has on the GPU
    cycles = np.zeros(n, dtype=np.int64)
    drafted = np.zeros(n, dtype=np.int64)
    accepted = np.zeros(n, dtype=np.int64)
    admit_it = np.full(n, -1, dtype=np.int64)
    finish_it = np.full(n, -1, dtype=np.int64)
    finish_t = np.full(n, np.nan)
    queued_its = np.zeros(n, dtype=np.int64)
    paused_its = np.zeros(n, dtype=np.int64)
    last_restored = np.full(n, -1, dtype=np.int64)
    arrival = np.arange(n)

    pause_stack: list[int] = []
    partial: Optional[int] = None             # the one request that is partly on the GPU, if any
    c = cfg.aimd.start() if cfg.aimd else float(cfg.limit)
    t, it = 0.0, 0
    offloads = restores = moved_total = peak = peak_host = tokens_total = 0
    iterlog: list = []
    budget = cfg.kv_budget

    def occupancy() -> np.ndarray:
        """KV tokens each request holds on the GPU."""
        inflight = np.where(k_cur > 0, np.minimum(phase, k_cur), 0)
        occ = np.where((status == RUNNING), prefilled + gen + inflight, 0)
        occ = np.where(status == PREFILL, prefilled, occ)
        return np.where((status == RESTORING) | (status == PAUSED), restored, occ)

    def view() -> View:
        return View(iteration=it, time_s=t, slot_limit=int(c), kv_budget=budget, kv_used=int(occupancy().sum()),
                    token_cap=cfg.token_cap, group=group, arrival=arrival, status=status, prompt_tokens=prompt,
                    generated=gen, draft_len=k_cur, cycles=cycles, drafted=drafted, accepted=accepted,
                    last_restored=last_restored)

    def start_cycles(idx: np.ndarray) -> None:
        if len(idx):
            k = np.asarray(policy.draft_len(view(), idx), dtype=np.int64)
            if k.shape != idx.shape or np.any(k < 0) or np.any(k > len(cfg.acceptance.survival)):
                raise ValueError("policy returned an invalid draft length")
            k_cur[idx] = k
            phase[idx] = 0

    def align(r: int, force: bool = False) -> None:
        """Make ``r`` wait until its phase is the one most running requests of its draft length are in."""
        if not (cfg.align_cycles or force) or k_cur[r] == 0:
            return
        same = np.flatnonzero((status == RUNNING) & (k_cur == k_cur[r]) & (hold == 0))
        same = same[same != r]
        if len(same):
            target = int(np.bincount(phase[same]).argmax())     # the phase most of them are in
            hold[r] = (phase[r] - target) % (k_cur[r] + 1 + cfg.verify_wait)

    while np.any(status != FINISHED):
        if it >= cfg.max_iterations:
            raise RuntimeError("simulation did not finish; check the budget and the policy")
        slots = int(c)
        moved = n_off = n_res = 0

        # ---- scheduling, in the engine's order -------------------------------------------------
        active = (status == RUNNING) | (status == PREFILL)
        is_dense = (status == RUNNING) & (k_cur == 0)
        is_draft = (status == RUNNING) & (k_cur > 0) & (phase < k_cur)
        # A drafting request adds one in-flight token per iteration. A verify or wait iteration adds
        # nothing by itself, but the iteration in which a cycle commits can add one token: with all k
        # drafts accepted the request goes from k in-flight tokens to k + 1 committed ones. That
        # token has to be reserved in the iteration where the commit lands, or the budget can be
        # exceeded by one token per committing request.
        commits_now = (status == RUNNING) & (k_cur > 0) & (phase == k_cur + cfg.verify_wait)
        growth = np.where(is_dense | is_draft | commits_now, 1, 0)
        # a prefill step writes its chunk, and the last one also the first generated token
        growth = np.where(status == PREFILL, np.minimum(cfg.prefill_chunk, prompt - prefilled) + 1, growth)
        occ = occupancy()
        used = int(occ.sum())
        avail = (budget - used - int(growth.sum())) if budget else np.iinfo(np.int64).max

        if avail < 0:
            while avail < 0:
                if partial is None:
                    cands = np.flatnonzero(status == RUNNING)
                    if len(cands) == 0:
                        raise RuntimeError("memory pressure with nothing to pause")
                    v = int(policy.pause(view(), cands))
                    if status[v] != RUNNING:
                        raise ValueError("policy paused a request that is not running")
                    restored[v] = occ[v]; avail += int(growth[v])     # it no longer grows this iteration
                    status[v] = PAUSED; pause_stack.append(v); n_off += 1; partial = v
                elif status[partial] == RESTORING:      # a half-restored request goes back out first
                    status[partial] = PAUSED; pause_stack.append(partial)
                chunk = min(cfg.transfer_chunk, int(restored[partial]))
                restored[partial] -= chunk; moved += chunk; avail += chunk
                if restored[partial] == 0:
                    partial = None
        else:
            n_active = int(active.sum())
            if n_active == 0 and pause_stack and avail <= cfg.transfer_chunk:
                # the engine restores only when more than one transfer chunk is free; with nothing
                # running, that can never become true, so fail now and not after max_iterations
                raise RuntimeError("paused requests can never be restored: the free KV budget is not "
                                   "above one transfer chunk even with nothing running")
            # The engine restores paused requests before it admits anything. A policy may ask for
            # the opposite while requests are still queued (``admit_first``): paused requests then
            # stay in host memory until the queue is empty or the policy says otherwise.
            queued = np.flatnonzero(status == QUEUED)
            admit_first = (partial is None and bool(pause_stack) and len(queued) > 0 and n_active < slots
                           and not np.any(status == PREFILL)
                           and bool(getattr(policy, "admit_first", lambda v: False)(view())))
            if admit_first:
                q = int(policy.admit(view(), queued))
                if status[q] != QUEUED:
                    raise ValueError("policy admitted a request that is not queued")
                if prompt[q] < avail:
                    status[q] = PREFILL; admit_it[q] = it
            elif (partial is not None or pause_stack) and n_active < slots and avail > cfg.transfer_chunk:
                if partial is None:
                    r = int(policy.restore(view(), tuple(pause_stack)))
                    pause_stack.remove(r)
                    status[r] = RESTORING; partial = r             # restored[r] is 0: it was fully out
                elif status[partial] == PAUSED:                    # partly out when the pressure ended
                    pause_stack.remove(partial); status[partial] = RESTORING
                r = partial
                total = int(prefilled[r] + gen[r] + (min(phase[r], k_cur[r]) if k_cur[r] > 0 else 0))
                chunk = min(cfg.transfer_chunk, total - int(restored[r]))
                restored[r] += chunk; moved += chunk; avail -= chunk
                if restored[r] == total:
                    status[r] = RUNNING; partial = None; last_restored[r] = it; n_res += 1; n_active += 1
                    hold[r] = 0
                    if cfg.align_restored:
                        align(r)
            if partial is None and not pause_stack and not np.any(status == PREFILL) and n_active < slots:
                if len(queued):
                    q = int(policy.admit(view(), queued))
                    if status[q] != QUEUED:
                        raise ValueError("policy admitted a request that is not queued")
                    if prompt[q] < avail:
                        status[q] = PREFILL; admit_it[q] = it

        # ---- forward pass ------------------------------------------------------------------------
        pre = status == PREFILL
        run = (status == RUNNING) & (hold == 0)
        dense = run & (k_cur == 0)
        draft = run & (k_cur > 0) & (phase < k_cur)
        verify = run & (k_cur > 0) & (phase == k_cur)
        wait = run & (k_cur > 0) & (phase > k_cur)
        ctx = prefilled + gen + np.where(k_cur > 0, np.minimum(phase, k_cur), 0)
        chunk = np.where(pre, np.minimum(cfg.prefill_chunk, prompt - prefilled), 0)
        sparse = np.minimum(ctx, np.maximum(cfg.min_budget, (ctx * cfg.sparse_ratio).astype(np.int64)))
        query = int(chunk.sum() + dense.sum() + draft.sum() + (k_cur[verify] + 1).sum())
        kv_read = int((prefilled[pre] + chunk[pre]).sum() + ctx[dense].sum() + sparse[draft].sum()
                      + (ctx[verify] * (1.0 + cfg.verify_read_factor * k_cur[verify])).sum())
        if cfg.engine is not None:
            kv_full = prefilled[pre] + chunk[pre]
            dt = cfg.engine.seconds(
                query=query,
                kv_dense=float(kv_full.sum() + ctx[dense].sum() + ctx[verify].sum()),
                kv_draft=float(sparse[draft].sum()),
                qkv_extra=float(((chunk[pre] - 1) * kv_full).sum() + (k_cur[verify] * ctx[verify]).sum()),
                moved=moved, n_active=int((pre | run).sum()))
        else:
            dt = ((iter_time(cfg.cost, query, kv_read) if query else cfg.cost.theta0)
                  + moved * cfg.transfer_s_per_token)
        if cfg.short_draft_s:
            spec = run & (k_cur > 0)
            if spec.any():
                dt += dict(cfg.short_draft_s).get(int(k_cur[spec].min()), 0.0)
        # what paused and half-restored requests hold in host memory during this iteration
        out = (status == PAUSED) | (status == RESTORING)
        host_used = int((ctx[out] - restored[out]).sum())
        peak_host = max(peak_host, host_used)
        if cfg.host_budget and host_used > cfg.host_budget:
            raise RuntimeError(f"host KV store exhausted at iteration {it}: {host_used} tokens paused, "
                               f"room for {cfg.host_budget}")

        committed = 0
        prefilled[pre] += chunk[pre]
        done_prefill = pre & (prefilled == prompt)
        gen[dense] += 1
        committed += int(dense.sum())
        phase[draft | verify | wait] += 1
        hold[(status == RUNNING) & (hold > 0)] -= 1
        commit = run & (k_cur > 0) & (phase == k_cur + 1 + cfg.verify_wait)
        ci = np.flatnonzero(commit)
        if len(ci):
            if acc_power is None:
                acc = cfg.acceptance.accepted(uniforms[ci, gen[ci]], k_cur[ci])
            else:   # u < s**m  <=>  u**(1/m) < s
                acc = cfg.acceptance.accepted(uniforms[ci, gen[ci]] ** (1.0 / acc_power[ci]), k_cur[ci])
            gain = np.minimum(acc + 1, length[ci] - gen[ci])
            gen[ci] += gain; committed += int(gain.sum())
            cycles[ci] += 1; drafted[ci] += k_cur[ci]; accepted[ci] += acc
            phase[ci] = 0     # the drafts in flight are gone: committed or rejected
        if np.any(done_prefill):      # the last prefill step yields the first token
            status[done_prefill] = RUNNING
            gen[done_prefill] = 1
            committed += int(done_prefill.sum())
        t += dt
        fin = (status == RUNNING) & (gen >= length)
        status[fin] = FINISHED; finish_it[fin] = it; finish_t[fin] = t
        k_cur[fin] = 0; phase[fin] = 0
        queued_its[status == QUEUED] += 1
        paused_its[(status == PAUSED) | (status == RESTORING)] += 1
        tokens_total += committed

        used_after = int(occupancy().sum())
        peak = max(peak, used_after)
        if budget and used_after > budget:
            raise AssertionError("KV budget exceeded: simulator bug")
        if log:
            iterlog.append({
                "iteration": it, "t_start_s": t - dt, "duration_s": dt, "active_requests": int((pre | run).sum()),
                "query_tokens": query, "kv_tokens_read": kv_read, "n_dense": int(dense.sum()),
                "n_draft": int(draft.sum()), "n_verify": int(verify.sum()), "n_prefill": int(pre.sum()),
                "slot_limit": slots, "kv_used_tokens": used_after, "offloads": n_off, "restores": n_res,
                "kv_tokens_moved": moved, "tokens_committed": committed, "scheduler_s": 0.0, "source": "sim"})
        offloads += n_off; restores += n_res; moved_total += moved

        # ---- next cycle and controller --------------------------------------------------------------
        starting = np.flatnonzero((status == RUNNING) & ((done_prefill) | commit | dense) & ~fin)
        it += 1
        start_cycles(starting)
        if cfg.align_cycles:
            for r in starting[(done_prefill | dense)[starting]]:    # first cycle, or first after plain decoding
                align(int(r))
        if cfg.align_below and int((status == RUNNING).sum()) <= cfg.align_below:
            for r in starting:
                align(int(r), force=True)
        if cfg.aimd:
            u = used_after / budget if budget else 0.0
            c = cfg.aimd.update(c, u, len(pause_stack) + int(partial is not None and status[partial] == RESTORING))

    return SimResult(makespan_s=t, iterations=it, tokens=tokens_total, offloads=offloads, restores=restores,
                     kv_tokens_moved=moved_total, peak_kv_used=peak, peak_host_used=peak_host,
                     admit_iteration=admit_it,
                     finish_iteration=finish_it, finish_time_s=finish_t, queued_iterations=queued_its,
                     paused_iterations=paused_its, cycles=cycles, drafted=drafted, accepted=accepted,
                     iterlog=iterlog)
