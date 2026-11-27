---
title: "How much GRPO rollout time can group-aware scheduling and makespan-aware draft control remove from a sparse self-speculative engine without changing the sampled distribution?"
type: design
created: 2026-11-24
updated: 2026-11-26
tags: [ml-systems, llm-inference, speculative-decoding, grpo, scheduling]
status: draft
author: mixed
---

# GRASS: design

This document refines the submitted proposal (`input/description/TinyML_Proposal.pdf`). The proposal's core stays intact: group-aware scheduling, adaptive draft length, and their joint use on top of SparseSpec/S3R for synchronous GRPO rollouts with Qwen3-1.7B on DAPO-Math-17K. What changes is listed in "Changes from the proposal" at the end. Numbers taken from papers carry a citation key from `output/bibtex/references.bib`. Anything marked "our estimate" or "our model" is reasoning done for this design and still has to be measured.

Status: draft, not yet approved by Sydney (see `knowledge/_meta/gate-overrides.log`). It is kept consistent with `grass-plan.md`: presentation on Thu Dec 3, standard Engaging access, main regime on an L40S, R2 and the 16K cap in the simulator only, no verl run scheduled, admission as an engine hook. The plan has the tasks, dates, current state and first measurements; where the two differ, the plan wins.

## Research Question

In a synchronous GRPO rollout served by a sparse self-speculative engine, how much batch completion time (makespan) can be removed, with the sampled response distribution unchanged, by three levers:

1. ordering admission and pausing by group-aware predictions of remaining work,
2. choosing the draft length per rollout and per round, including falling back to plain decoding,
3. choosing both together, so that the draft length of a rollout depends on whether that rollout is on the critical path?

And in which regimes (queueing pressure, live KV volume, batch scale) does each lever matter or not matter?

The question can be answered in the negative. If a clairvoyant version of each lever gains less than a few percent in the simulator and in the engine, the answer is "almost none in this regime", and that is a reportable result.

## Relevance / Forschungsstand (brief)

S3R [@he-2026-s3r] brings sparse self-speculation [@zhao-2025-sparsespec] to GRPO rollouts with a fixed draft length of 6 and a controller that keeps KV memory in bounds. It reports 38.6% shorter rollouts for Qwen3-1.7B. Its appendix names three things as future work: an adaptive draft horizon, tracking batch and context to decide where speculation helps (with fallback to autoregressive decoding), and coordinating KV management with group completion. Those three items are GRASS.

Three recent results set realistic expectations for the scheduling lever on its own. Seer [@qin-2025-seer] predicts group length from finished siblings; in its ablation the scheduling step adds 4% to 10% on top of divided rollout. ARC [@zhang-2026-arc] replays traces and finds that priority ordering can gain at most 1.22x with an exact oracle and 1.08x with a Seer-style probe predictor, and that online reordering changed rollout time by less than 1%. TailSieve [@xu-2026-tailsieve] reports 1.03x for group-level longest-first and 1.17x to 1.28x for oracle variants. So pure reordering has a ceiling near 1.2x to 1.3x and usually realizes far less. The gap GRASS addresses is different: none of these systems uses the length predictions to steer speculation, and none works inside a sparse self-speculative engine, where every draft token costs one engine iteration.

Adaptive draft length is not new by itself. SpecDec++ [@huang-2024-specdecpp], TurboSpec [@liu-2024-turbospec], SparseSpec-L [@liu-2026-sparsespecl], FastGRPO [@zhang-2025-fastgrpo] and EfficientRollout [@kim-2026-efficientrollout] all adapt it, and all optimize throughput, latency or goodput. What is new here is the objective: makespan of a synchronous batch, where a rollout on the critical path and a rollout with slack should make different choices.

## Method

### Approaches considered

| | Approach | For | Against |
|---|---|---|---|
| A | Engine first, as proposed: implement scheduler and adaptive draft length in SparseSpec with verl, evaluate at 8 groups x 4 responses | Shortest path to a demo | At 32 requests nothing queues, so a scheduler has nothing to decide. Live KV volume stays near or below the break-even that S3R measured, so fixed-length speculation may be slower than plain decoding. No evidence of headroom before building. Integration risk sits at the start. |
| B | Measure first, then build (recommended): traces, cost model and a trace-driven simulator with oracle ceilings by Mon Nov 30; implement only the levers with proven headroom; evaluate by replaying identical batches in the engine at S3R-like scale; a verl run is future work | Every design choice is backed by a measurement. A presentable result exists by Nov 30, before the Dec 3 talk, even if engine work slips. Paired comparisons on identical workloads need few batches. | First engine result comes a few days later than in A; with the talk on Dec 3, engine results shown there are previews. |
| C | Simulator only | Lowest risk | Weakest evidence. Kept as fallback F1. |

Recommendation: B.

### Makespan model (our model, validated in Phase 0)

One engine iteration is one forward pass over all active rollouts. A rollout in plain (AR) mode gains one token per iteration. A rollout in speculative mode with draft length k spends k draft iterations and one verify iteration per cycle and gains tau(k) tokens, where `tau(k) = 1 + A_1 + ... + A_k` and `A_j` is the probability that the first j draft tokens are all accepted. S3R's per-position acceptance for Qwen3-1.7B (about 95% at position 1 down to about 60% at position 6) and its tau of 5.59 at k = 6 are consistent with this reading [@he-2026-s3r].

Iteration time is modelled as additive:

```
T_iter = theta0 + theta1 * (query tokens in the batch) + theta2 * (KV tokens read by attention)
```

`theta0` is the fixed cost per iteration (kernel launches, sampling, Python and scheduler time). Following S3R's latency model, a speculative cycle of one rollout with context length S costs `(2k+1)` query tokens and `(k*s + 1) * S` KV reads, with `s = max(0.05, 192/S)` the sparse budget. Summing over the rollout gives

```
T_rollout = theta0 * N_iter + W_variable + W_transfer
```

`N_iter` is the number of engine iterations until the last rollout finishes, `W_variable` is the sum of every rollout's own query and KV-read cost, and `W_transfer` is time spent offloading and restoring KV.

Two bounds on `N_iter` follow. With `n_i` the iterations rollout i needs and C the concurrency limit, `N_iter >= max( max_i n_i , sum_i n_i / C )`. The first term is the critical path, the second is the load. With free preemption and known lengths the bound is attainable by the wrap-around construction for preemptive makespan on identical machines [@nieberg-2010-makespan] (usually attributed to McNaughton, 1959; we did not check that attribution against a primary source). Without preemption, any list order is within a factor `2 - 1/m` of optimal and longest-first within `4/3 - 1/(3m)` [@graham-1969-bounds; @dellacroce-2018-lpt].

### Gap 1: which bottleneck, and why would longest-predicted-first beat S3R?

The bottleneck is the critical path under a concurrency limit. It is neither total KV memory nor total compute.

- S3R sends 512 requests to each replica and decodes at most 256 at once; its controller moves the limit between 160 and 256 [@he-2026-s3r]. About half of a replica's requests therefore wait early in the rollout.
- S3R's rules are throughput rules. The controller reacts to memory utilization and to the number of paused requests waiting to be restored. Under shortage it pauses the request with the smallest KV length. Paused requests are restored before new ones are admitted. The paper does not specify an order for pending requests. None of these rules looks at which request finishes last.
- A request that runs to the token cap needs `n_cap` iterations whatever happens. If it starts at iteration t0, the batch cannot finish before `t0 + n_cap`. Each iteration it spends queued or paused is added to the makespan one for one. Smallest-KV-first pausing makes this worse, because a long request that was admitted late is young, has a small KV, and is the first to be paused.
- Giving priority to the longest predicted remaining work is the natural greedy rule for this bound: a schedule reaches the bound exactly when no rollout whose remaining work is close to the bound is kept waiting. We treat it as a heuristic, not as a theorem, and measure its gap to the bound in the simulator. Its value in practice is limited by predictor quality and transfer cost, which is why both are measured.

Our estimate from S3R's reported throughput and rollout times is that Qwen3-1.7B responses average roughly 5,000 to 5,700 tokens at a 16K cap. With 512 requests and 160 to 256 slots, the load bound (about 10K to 18K iterations, counted at one token per iteration) and the critical path (16K on the same count) are then of similar size, which is the regime where ordering matters most.

Falsifiable premise P0, checked in Phase 0 before any scheduler is built: in the S3R-style baseline, makespan exceeds the trace's lower bound by at least 10%, and at least half of that excess is attributable to critical requests that started late or were paused, plus cycles run below the speculation break-even. If the excess is under 5% in a regime, scheduling cannot help there and effort moves to the other levers and regimes.

### Gap 2: batch scale and regimes

With 8 groups x 4 responses, 32 requests fit inside any concurrency limit, and their worst-case KV (32 x 8,192 tokens x 114,688 bytes per token for Qwen3-1.7B, about 28 GiB) fits on one card. There is no queue and no memory pressure, so admission order and pausing cannot change anything. Live KV volume cannot exceed 262K tokens (all 32 rollouts at the cap) and will usually be far lower. For Qwen3-8B, S3R measures that speculation at k = 6 is slower than plain decoding up to 128K tokens even at 100% acceptance, and needs 76% acceptance at 256K [@he-2026-s3r]. The 1.7B break-even has to be measured. Our expectation is that the proposal's main configuration sits at or below it for most of a rollout.

The design therefore uses three regimes:

| Regime | Batch | Concurrency / memory | Purpose |
|---|---|---|---|
| R1, main | 32 prompts x 8 responses = 256 requests on one L40S | at most 128 active, KV budget about 300K tokens | Same queueing ratio (2:1) and memory-pressure ratio (about 0.3) as one S3R replica at half scale, on the card that standard Engaging access gets quickly. |
| R2, large KV | 64 prompts x 8 responses = 512 requests, modelled on one H200 | at most 256 active, about 1M KV tokens | S3R's absolute per-replica scale. Simulator only, with a cost model measured on an H200; run in the engine only as an unplanned extra if an H200 is free after the main runs. |
| R3, proposal scale | 8 prompts x 4 responses = 32 requests | no queue | Boundary case. Prediction: no scheduling effect, and fixed-length speculation is not faster than plain decoding. |

Group size 8 matches Seer, TailSieve, FastGRPO and S3R. Token cap 8,192 is the primary setting as in the proposal and 16,384 is secondary. Dense traces are generated once at 16,384; truncating them at 8,192 yields the 8K workload exactly, because sampling is identical up to the cap.

### Predictor (group-aware, censored)

For each rollout the scheduler needs the remaining tokens and the probability of reaching the cap. Signals: the rollout's own progress, the state of its siblings (finished lengths, and for running siblings their current length as a lower bound), and prompt history when the prompt was seen before.

Main predictor: a censored random-effects model on log length, `log L_ij = mu + u_i + e_ij`, with a group effect `u_i` and a residual, fitted on profiling traces. Finished siblings enter as exact observations, running siblings as censored observations ("longer than its current length"), and the cap as right-censoring. The posterior over `u_i` is computed on a small grid per group, which costs microseconds. Alternative if calibration is poor: gradient-boosted quantile regression on the same features.

Remaining work is expressed in iterations, not tokens: `n_i = R_i * (k_i + 1) / tau_i(k_i)`, plus restore time for paused rollouts. This is the proposal's "predicted remaining time" made precise.

### Gap 5: how this differs from Seer, and the Seer-style baseline

| | Seer [@qin-2025-seer] | GRASS |
|---|---|---|
| Setting | cluster of 32 to 256 GPUs, divided rollout with a global KV pool | inside one engine, KV offload to host memory |
| Drafts | model-free, from a suffix tree over sibling responses | sparse self-speculation, each draft token costs an iteration |
| Length estimate | maximum length among finished siblings, initialized to the cap, one probe request per group | posterior from finished and still-running siblings plus own progress; cap-hit probability |
| What is predicted | group length in tokens | remaining iterations of each rollout, including its speculation speed and restore cost |
| Draft length | per batch, throughput-oriented marginal benefit | per rollout, depends on critical-path status |

Seer's estimate cannot separate groups that have no finished sibling yet (all sit at the cap), and it drops to a short value as soon as one short sibling finishes even if three others are still running. The censored model uses exactly that information. Whether it helps is hypothesis H3. Two arms make the comparison fair: a Seer-style predictor (group maximum of finished siblings, probe first) and a clairvoyant predictor (true lengths from the trace), both inside the same scheduler and engine.

### Scheduler

- Admission. At the start, admit a group-stratified set (4 of 8 siblings per group) so that every group yields information early. Afterwards fill free slots in order of longest predicted remaining iterations, subject to the KV budget.
- Pausing under memory pressure. Pause the rollout with the most slack per GB moved, where slack is the predicted critical-path length minus the rollout's own predicted remaining iterations. Never pause a rollout whose cap-hit probability is above a threshold while a rollout with slack exists. A paused rollout is not paused again within a hysteresis window.
- Concurrency limit. Keep S3R's AIMD controller unchanged, so that differences come from ordering and not from a different memory policy.

### Gap 4 and Gap 3: draft-length control, per rollout, and the joint rule

Per rollout, per decision epoch (every 32 iterations and at admit, finish, pause events), choose `k` from `{0, 2, 4, 6, 8, 10}`, where 0 means plain decoding, to minimize expected cost per token:

```
c_i(k) = [ (k+1) * theta0 * w_i + (2k+1) * theta1 + (k*s_i + 1) * theta2 * S_i ] / tau_i(k)      for k >= 1
c_i(0) =            theta0 * w_i +          theta1 +                 theta2 * S_i
```

`tau_i(k)` comes from the rollout's own acceptance statistics with a prior from profiling. `w_i` is the share of the fixed iteration cost charged to rollout i. It is the only place where the three variants differ:

- Fixed: `k = 6` for everyone (S3R).
- Independent adaptive (GRASS-D): `w_i = 1/B`. Every rollout pays an equal share. This is the throughput-optimal rule and is close in spirit to TurboSpec and SparseSpec-L.
- Joint (GRASS-J): `w_i` is the shadow price of an iteration for rollout i. Minimizing `theta0 * N_iter + W_variable` subject to the two bounds on `N_iter` gives multipliers that sum to `theta0`. The multiplier of the load bound is spread evenly over all rollouts; the multiplier of the critical-path bound sits only on critical rollouts. Online rule: with `n_crit` the largest predicted remaining iterations and `n_load` the total predicted remaining iterations divided by C, set `m = 1` if `n_load >= 1.1 * n_crit`, `m = 0` if `n_load <= 0.9 * n_crit`, linear in between, and `w_i = m/B + (1 - m) * [i in critical set] / |critical set|`.

Consequences that can be checked: a critical rollout is charged the full fixed cost and moves to shorter drafts or plain decoding when its KV read is cheap relative to `theta0`; a rollout with slack is charged almost nothing and speculates aggressively to cut KV reads; when the queue is long, joint and independent coincide. The priority key of the scheduler uses the `k` chosen here, and the critical set used here comes from the scheduler. That mutual dependence is the joint part.

Search space and algorithm: `|K| = 6` choices per active rollout per epoch, solved by direct enumeration (`O(B * |K|)`), followed by a greedy fill for admission and a single arg-max for the pause victim. A clairvoyant coordinate-descent solution in the simulator gives the optimality gap of the online rule.

Per rollout or per batch? SparseSpec already staggers rollouts across phase buckets and assigns a new request's first draft length to balance buckets [@zhao-2025-sparsespec], and S3R packs prefill, draft and verify tokens into one forward [@he-2026-s3r]. Tokens are batched flat, so differing draft lengths add no padding. The cost of per-rollout choice is bucket imbalance and engineering effort, not kernel waste. This has to be confirmed in the code on day 1. Decision rule: implement the per-batch switch first (one `k` for all, including 0); move to per-rollout `k` if the simulator shows at least 2% further gain; otherwise stop at per-batch.

### Gap 7: overhead, KV restore

- Scheduler overhead target: at most 1% of rollout wall time, and at most 1 ms at the 99th percentile per decision. Decisions run every 32 iterations and at events; all inputs are counters already kept by the engine, and no extra model forward is needed.
- KV restore: use the engine's CPU offload (swap) as the default, as S3R and SparseSpec do. S3R's own comparison has offload slightly ahead of recompute and AIMD ahead of both [@he-2026-s3r]. Phase 0 measures restore time and re-prefill time as functions of context length, and the scheduler picks the cheaper one per rollout. Target: no more KV pages moved per 1K generated tokens than the S3R-style baseline in the same regime.

### Evaluation method: forced replay

Comparing arms on freshly sampled batches mixes policy effects with workload noise. Instead, dense traces (token ids and the log-probability of each sampled token) are recorded once. In replay mode the engine does all real work (sparse drafting, full verification, offload, restore) but commits the recorded token at each position. Draft position j counts as accepted with probability `min(1, q_j(x) / p_j(x))` for the recorded token x. Given that the trace is a sample from the target p, this is the conditional acceptance probability of standard speculative sampling under its maximal coupling, so acceptance statistics are those of the real sampler (our construction; validated against free-running runs). All arms then process identical batches, the predictor sees only what it would see online, and a clairvoyant arm becomes runnable.

### Gap 6: losslessness tests

| Test | What it checks | Pass criterion |
|---|---|---|
| T1 verifier equivalence | In every replay run, the verified log-probability of each committed token is compared with the dense trace | 99th percentile of the absolute difference at most 1.5x the dense-vs-dense value; rate of differences above 0.5 nats not above the dense-vs-dense rate by more than 1e-5 per token |
| T2 sampler exactness | Free-running GRASS-J with the real sampler, at least 2M tokens: `z = sum_t [ -log p_t(x_t) - H(p_t) ] / sqrt( sum_t Var_p[-log p] )` | `abs(z) < 3`. Negative control: dense sampling passes. Positive control: a deliberately broken accept-all sampler fails. |
| T3 outcome distributions | Free-running dense vs GRASS-J, 1,024 responses each: response length (KS test), accuracy (two-proportion test), mean log-probability | No rejection at the 1% level. This is a coarse check: it resolves accuracy shifts of about 6 points and mean-length shifts of about 10%. |
| T4 reward curve (not scheduled) | Short verl GRPO run, dense vs GRASS-J | Illustrative only, not a test; named as future work |

T1 and T2 are the sharp tests. Drafter-invariant coupled sampling [@daliri-2024-coupling] could additionally give token-identical outputs across arms; forced replay makes it unnecessary for timing, so it stays optional.

## Data Sources / Material Basis

- Model: Qwen3-1.7B (28 layers, 8 KV heads, head dimension 128, bf16), thinking enabled, temperature 1.0, no top-p or top-k, as in S3R.
- Prompts: DAPO-Math-17K [@yu-2025-dapo], de-duplicated, split into a profiling set (10 batches of 32 prompts) and a frozen evaluation set (20 batches of 32 prompts).
- Engine: SparseSpec public code (proof of concept, custom vLLM fork, Apache-2.0) [@zhao-2025-sparsespec]. No public S3R code exists; the S3R author shared a reference implementation on 2026-11-26 (a verl fork with a newer SparseSpec engine, read in `knowledge/synthesis/s3r-reference-code.md`). "S3R" in all tables means an S3R-style baseline on the public SparseSpec engine whose controller and settings follow that reference.
- Training stack, if a training run is ever added: verl 0.7 [@sheng-2024-hybridflow]; EfficientRollout's released stack as the fallback [@kim-2026-efficientrollout]. No training run is scheduled.
- Hardware: MIT Engaging, standard access (per person 2 GPUs with 6-hour jobs on `mit_normal_gpu` and 4 GPUs on `mit_preemptable`; three people, so three times that). L40S for R1 and R3 in the engine; H200 timings feed the R2 simulation.
- Published reference numbers: S3R tables for calibration and sanity checks.

## Output Target

☐ Book chapter   ☐ Journal article   ☐ Grant proposal   ☐ Talk   ☑ Talk: final presentation on Thu 2026-12-03.   ☑ Other: course final report (MIT 6.5940, due Sun 2026-12-13), with code and traces.

## Expected Results

All ranges below are our estimates and are what the hypotheses in the plan test.

- Scheduling alone: 3% to 10% shorter makespan in R1 with a realistic predictor, against a clairvoyant ceiling of roughly 15% to 30% if the baseline admits first-come-first-served. More in R2. Zero in R3.
- Draft-length control alone: 2% to 8% in R1, mostly from the start and the tail of the rollout where live KV volume is below break-even. Larger relative effect in R3, where the right answer may be mostly plain decoding.
- Joint over independent: 0% to 5%. This is the least certain claim and has its own hypothesis.
- A meaningful positive result: GRASS-J is faster than the S3R-style baseline in R1 with a confidence interval that excludes zero, at no more than 1% scheduling overhead and within the engine's memory, the mechanism measurements agree with the model, and T1 and T2 pass. An earlier version asked for at least 5%; the headroom table on the profiling batches showed that scheduling cannot reach that in any regime (2026-11-24).
- A meaningful null result: clairvoyant ceilings under 5% in R1, with a regime map that shows where the levers do and do not pay. Given ARC's and TailSieve's findings this outcome is plausible for the scheduling lever and would be reported as such.

Contributions, in order of how certain they are: (C1) a measured decomposition of rollout makespan in a sparse self-speculative engine, with clairvoyant ceilings per lever; (C2) a regime map over queueing pressure and KV volume; (C3) the GRASS scheduler and draft controller with their ablations; (C4) a losslessness test protocol and a replay method that gives paired comparisons.

## Ethical / Methodological Risks

- Baseline fidelity. The S3R-style baseline is a reimplementation on an older engine than the authors'. Mitigation: its controller and settings are checked against the authors' reference implementation, sanity checks against published tau and speedup, a tuned fixed-k arm, a time-boxed run of the reference engine itself (plan, F9), and explicit labelling.
- Strawman risk. S3R does not state its pending order; its reference implementation admits in submission order, siblings adjacent, which is what the baseline does; a random-order arm and a stratified-only arm separate the effect of interleaving from the effect of prediction.
- Replay validity. Mitigation: free-running runs of two arms must reproduce the replay speedup within 3 points and per-position acceptance within 2 points.
- Cost-model misfit. If the additive model errs by more than 10% on held-out profiling points, a lookup table over batch size and KV volume replaces it.
- Tuning on test data. Predictor, cost model, fixed-k tuning and controller constants use only the profiling set. Evaluation prompts are frozen before any GRASS arm runs on them.
- One checkpoint. Main traces come from the base model. Length and acceptance drift during training; the stretch run gives a small check.
- Shared cluster and a short window: 9 days to the Dec 3 presentation (Thanksgiving included) and 19 days to the report. See fallbacks in Feasibility.
- No human subjects or personal data. Code is Apache-2.0; the dataset licence is checked in the first task.

## Feasibility

Time frame: 2026-11-24 to 2026-12-13 (report due). The team presents on Thursday Dec 3; the presentation's must-have content comes from Phase 0. Sydney, Alice and Rebecca each run experiments on their own Engaging account; the code is written in three git worktrees of one repository (engine; data and scheduling; cost model and control). See section 7 of the plan.

- Phase 0, Tue Nov 24 to Mon Nov 30: environment, dense traces, length statistics, predictor evaluation, cost profiling, simulator, ceilings. Hard engine check Sat Nov 28. Gate G0 on Mon Nov 30 decides which levers get engine time.
- Phase 1, Sat Nov 28 to Thu Dec 3: S3R-style baseline and admission results by Tue Dec 1, results freeze Wed Dec 2 at noon, presentation Thu Dec 3.
- Phase 2, Fri Dec 4 to Sun Dec 13: token-forced replay (gate G1 Sat Dec 5), GRASS-S, GRASS-D, R1 first wave by Mon Dec 7, GRASS-J, R3, losslessness; R2 and the 16K cap in the simulator. Data freeze Thu Dec 10, report draft Sat Dec 12, submission Sun Dec 13.

Compute (our estimate): about 50 to 60 GPU-hours, mostly L40S, perhaps 120 with reruns and debugging. People's time, not GPUs, is the binding constraint.

People: three workstreams of similar size (engine and replay; traces, predictor, simulator and scheduler policy; cost model, draft controller, losslessness and analysis).

Fallbacks:

- F1, the engine cannot run a 256-concurrency batch with offload by Nov 28: results come from the simulator calibrated on our profiling and S3R's tables, plus scheduling in an unmodified vLLM, or the EfficientRollout stack.
- F2, group signal is weak: use the group-blind predictor and report the group signal as a negative finding.
- F3, little headroom in R1: put the emphasis on R2 and R3 and on the regime map.
- F4, per-rollout draft length is too invasive: per-batch switch only.
- F5, no verl integration: replay results only (this is the plan as it stands).
- F6, the replay validity check fails: unpaired comparisons on freshly sampled batches, 20 per arm.
- F7, R2 is in the simulator only. The plan's fallback table (its section 5) is the current list and numbers its fallbacks differently.

## Scope Boundaries (what is NOT investigated)

Not investigated: asynchronous or partially synchronous RL; any method that drops, truncates, parks or replaces responses (ARC, DARTS, tail batching as in RollPacker); trained or quantized draft models; model-free sibling drafts as in Seer (noted as a possible extension for the tail, where sparse self-speculation cannot beat one token per iteration); multi-node KV pools; multi-GPU tensor parallelism; changes to GRPO itself; models other than Qwen3-1.7B.

## Changes from the proposal

1. Main batch is 32 x 8 on one L40S, with 64 x 8 at H200 scale as a simulated scale-up regime; 8 x 4 is kept as regime R3.
2. Primary evidence is engine-level replay of identical batches; a verl training run is future work.
3. "S3R" is an S3R-style baseline on the public SparseSpec code, checked against the authors' reference implementation.
4. The priority key is predicted remaining iterations, which includes speculation speed and restore cost.
5. Section 2.3 becomes a concrete rule (shadow-priced draft length plus longest-remaining-first admission and slack-aware pausing).
6. Added: Phase 0 measurement with clairvoyant ceilings, Seer-style and clairvoyant predictor arms, the losslessness protocol, the regime map.

## Next Step

Hand off to writing-research-plan: `input/ideas/grass-plan.md`.
