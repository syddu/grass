---
title: "First look at headroom: what scheduling and draft length can gain in R1"
type: synthesis
created: 2026-11-24
updated: 2026-11-25
tags: [headroom, simulator, cost-model, gate-g0, premise-check]
sources:
  - "[[he-2026-s3r]]"
  - "[[zhao-2025-sparsespec]]"
status: draft
author: llm
bibliography: ../../output/bibtex/references.bib
---

# First look at headroom in R1

Written on 2026-11-24 from one profiling batch (batch 0) and the provisional cost model. It is a first look for gate G0, not the headroom table of Task 8, which needs all 10 profiling batches and the cost model measured in the engine. Related: [[engine-notes]], [[speculation-break-even]], [[kv-aware-aimd-scheduler]].

## Inputs

- Lengths: profiling batch 0 under the 8,192 cap (256 responses, mean 6,350 tokens, 35% at the cap).
- Regime R1: at most 128 active requests, KV budget 300,000 tokens.
- Cost model, plain decoding in stock vLLM on an L40S: one iteration costs 6.2 ms plus 24.4 µs per query token plus 0.159 µs per KV token read (held-out error 0.7%).
- Speculation: acceptance by draft position from S3R's figure for Qwen3-1.7B (0.95 falling to 0.63 at position 6, extrapolated beyond), sparse budget 5% with a minimum of 192, verification delayed by one iteration. A verify step is charged one pass over the request's KV whatever the draft length (see "What this depends on").
- Simulator: `output/code/grass/sim/simulator.py` at commit 32df233 plus the `verify_read_factor` option.

## What the simulator says

| Arm, batch 0 in R1 | Completion time | Iterations |
|---|---|---|
| A0, plain decoding | 1,126 s | 24,700 |
| A1, S3R-style, draft length 6 | 531 s | 34,448 |
| A4, stratified admission | 531 s | 34,328 |
| A5, Seer-style predictor | 538 s | 35,499 |
| A6, censored predictor, group-blind | 531 s | 34,434 |
| A7, censored predictor, group-aware | 535 s | 34,935 |
| A8, clairvoyant lengths | 520 s | 32,595 |

- Clairvoyant scheduling gains 2.2% over the S3R-style baseline. The realistic predictors gain nothing here.
- Fixed draft length: 659 s at 2, 557 s at 4, 531 s at 6, 533 s at 8, 545 s at 10. The optimum is flat around S3R's choice of 6.
- A per-batch switch that turns speculation off below a KV volume gains 0.2% at best.

## Why the scheduling gain is small

Under a cost model that is linear in tokens, the completion time of a batch is

`T = theta0 x (number of iterations) + theta1 x (query tokens) + theta2 x (KV tokens read) + transfer time`.

The second and third terms are sums over the tokens generated: every token is produced once, at the context length it has, whatever the order. Scheduling changes only the number of iterations and the transfers. Two consequences:

- Plain decoding. The KV term is 83% of the time on this batch (932 of 1,126 s). A lower bound on the time of any schedule is 1,094 s and first-come-first-served reaches 1,126 s, so no scheduler can gain more than 3%.
- Speculation. The per-iteration term is about 40% of the baseline's time (34,448 iterations at 6.2 ms). The number of iterations is bounded below by the memory area, the sum over requests of length squared over two, divided by the KV budget and by the tokens gained per iteration: about 27,300. That caps the gain at about 8%, and the part of the gap that comes from the slot limit early in the rollout cannot be scheduled away. The clairvoyant arm reaches 32,595.

The pool is full for most of the rollout in R1 (memory pressure 0.29 by design, as in S3R). When memory binds, any schedule that keeps the pool full does nearly the same amount of work per iteration, and order matters only in the tail, when too few long requests remain to fill it.

## What this depends on

| Assumption | If it is different |
|---|---|
| Per-iteration overhead of 6.2 ms, from stock vLLM | The engine's own overhead is not measured yet. At 15 ms the clairvoyant gain is 3.3%; the share of time that scheduling can touch grows with it. |
| Moving KV between GPU and host costs no time | At 11.5 µs per token (115 KB per token at 10 GB/s) the clairvoyant arm becomes 2.6% slower than the baseline, because its slack-based pause rule moves 5.0M tokens against the baseline's 2.8M. A pause rule has to count transfers. |
| A verify step reads the KV once for all its query tokens | If each of the k + 1 query tokens costs a full pass, speculation is slower than plain decoding at every draft length in R1 (1,316 s at 2 against 1,126 s), which contradicts S3R's reported 1.62x; the truth is near the first case, and the engine timing grid measures it. |
| Acceptance from S3R's figure | Lower acceptance moves the best draft length down and widens the room for adapting it. |
| One batch | The 10-batch table replaces this. |

## Predictions for the engine replays, written before they run

The engine replays of profiling batch 0 (`profile_engine.py replay`, plan Task 7) run the engine as shipped: at most 128 active requests, no AIMD controller, group order, smallest-KV pause. `predict_replay.py` runs the simulator with that policy and the same response lengths (`results/replay_prediction_l40s.json`). The two unknowns are bracketed: whether the `k + 1` tokens of a verify step cost one pass over the cache or `k + 1` passes, and whether moving a KV token costs nothing or 11.5 µs (a guess: 112 KiB at about 10 GB/s).

| Draft length | Seconds, one pass per verify | same, with transfer cost | Seconds, `k + 1` passes per verify | Iterations | KV tokens moved | Peak host store, in GPU pools |
|---|---|---|---|---|---|---|
| plain | 1,126 | 1,169 |  | 24,731 | 3.69M | 0.49 |
| 2 | 656 | 699 | 1,314 | 34,462 | 3.71M | 0.54 |
| 4 | 553 | 594 | 1,401 | 32,964 | 3.54M | 0.55 |
| 6 | 526 | 566 | 1,504 | 33,542 | 3.52M | 0.50 |
| 8 | 528 | 569 | 1,623 | 35,471 | 3.55M | 0.47 |
| 10 | 539 | 580 | 1,748 | 37,273 | 3.56M | 0.57 |

Three things to read off the measured replays against this table. Which verify column the engine is near decides whether speculation pays at all on this card. Where the best fixed draft length lies: the simulator has it flat between 6 and 8 under one pass per verify, and at plain decoding under `k + 1` passes. And how much KV the engine really moves and holds in host memory: the simulated peak is about half a GPU pool, far below the store's 1.5 pools, although 128 requests in flight could in the worst case hold 3.5 pools. The reason is that the engine admits nothing new while a request is paused.

## Predictor scores on batch 0

`eval_predictors.py` scores the predictors at snapshots of equal progress (every response has generated the same number of tokens, finished ones visible to their siblings), with the model fitted on other prompts in 4 folds (`results/predictor_eval.json`). Rank scores are computed inside each fold and averaged, since pooling them over folds puts a knowledge-free predictor below chance. One batch, 8 prompts per fold, so these are rough.

| Progress | Open responses | Spearman, group-aware / Seer | Cap-hit AUC, group-aware / Seer | Brier, group-aware / group-blind / Seer | Mean absolute error in tokens, same order |
|---|---|---|---|---|---|
| 2,048 | 254 | 0.51 / 0.51 | 0.51 / 0.51 | 0.243 / 0.246 / 0.626 | 1,580 / 1,677 / 1,680 |
| 4,096 | 215 | 0.47 / 0.48 | 0.60 / 0.60 | 0.242 / 0.263 / 0.433 | 1,000 / 1,248 / 1,013 |
| 6,144 | 147 | 0.32 / 0.46 | 0.64 / 0.65 | 0.223 / 0.253 / 0.306 | 423 / 502 / 1,052 |

Before 2,048 tokens no response has finished and no predictor has rank information: the shortest response of the batch is longer than 1,024 tokens. From 2,048 on, the censored group-aware model ranks about as well as Seer's maximum of finished siblings and no better, with better probabilities and smaller length errors. The group-blind model has no rank information at any snapshot, because at equal progress every open response looks the same to it. On synthetic lengths drawn from the model itself the group-aware predictor does beat Seer's (the test suite checks this), so the tie here comes from the data: cap hits cluster less by prompt than log lengths do (intraclass correlation 0.44 against 0.82), and the fitted model over-predicts cap hits in its upper fifths. This agrees with the simulation above, where the realistic predictors gained nothing, and it weakens H3 (group information helps) as much as H1. The 10-batch scores decide.

## First engine replays against the predictions

The first two replays ran on an L40S on 2026-11-24 (job 30381670): profiling batch 0, recorded lengths, the engine as shipped, with draft length 6 and with plain decoding.

| | Draft length 6, predicted | measured | Plain decoding, predicted | measured |
|---|---|---|---|---|
| Completion time | 526 s with one pass per verify (566 s with the guessed transfer cost); 1,504 s with `k + 1` passes | 585 s | 1,126 s (1,169 s) | 1,105 s |
| Iterations | 33,542 | 33,041 | 24,731 | 24,738 |
| Drafts accepted | 0.788 (S3R's curve) | 0.791 | | |
| KV tokens moved | 3.52M | 1.45M | 3.69M | 1.54M |
| Most requests paused at once | | 50 | | 58 |

- Iteration counts are within 1.5% and 0.03%. Time is within 2% for plain decoding and 3 to 11% for speculation, so the plain-decoding cost model carries over to this engine, and the speculative path costs somewhat more than the model assumes. A verify step costs about one pass over the cache: speculation pays on this card, by a factor of 1.9 in this pair of single runs.
- The simulator moved 2.4 times more KV than the engine. Its pause step moved a whole request at once, where the engine moves 1,024-token chunks only until the iteration fits. The simulator now does the same (commit after 12b1dfd) and moves 1.55M and 1.54M tokens on these two runs, with 33,508 and 24,732 iterations.
- Time by stage in the speculative run, summed over iterations: 495 s in the forward section, 37 s preparing inputs, 44 s updating requests, 9 s in admission. A single request alone costs about 5.6 ms per iteration, close to stock vLLM's 6.2 ms.
- The same batch with the engine stopping by itself (draft length 6, cap 8,192) took 606 s: 34,863 iterations, 1,636,438 output tokens, 0.784 of drafts accepted, 1.52M KV tokens moved, at most 53 requests paused. The lengths the engine produces match the dense trace of the same prompts: mean 6,392 against 6,350 tokens, 98 against 89 rollouts at the cap, a two-sample Kolmogorov-Smirnov distance of 0.05 (p = 0.90), and a rank correlation of 0.96 between the per-prompt mean lengths. So lengths recorded with stock vLLM stand in for the lengths this engine generates, and a replay with recorded lengths is a fair stand-in for a live rollout. The 3.5% difference in time from the recorded-length run is one pair of runs with different samples, not a measured effect.
- Plain decoding with the engine stopping by itself took 1,123 s: 24,727 iterations, 1,645,220 output tokens, 1.54M KV tokens moved, at most 62 requests paused. On the engine's own lengths speculation with draft length 6 is therefore 1.85 times faster than plain decoding (1.89 times on the recorded lengths), again from single runs.

## Where the baseline loses time

The measured replay, in blocks of 1,024 iterations (active requests, requests still queued, share of the KV pool in use):

| Iterations | Active | Queued | Pool in use | Seconds |
|---|---|---|---|---|
| 0 to 3,072 | 120 to 128 | 128 to 125 | 0.21 rising to 0.86 | 55 |
| 3,072 to 10,240 | 110 falling to 42 | 125 | 1.00 | 138 |
| 10,240 to 12,288 | 54 to 128 | 54 falling to 35 | 0.79 to 0.99 | 41 |
| 12,288 to 19,456 | 125 falling to 52 | 35 | 0.95 to 1.00 | 142 |
| 19,456 to 22,528 | 83 | 0 | 0.94 to 1.00 | 62 |
| 22,528 to 28,672 | 73 falling to 33 | 0 | 0.86 falling to 0.63 | 99 |
| 28,672 to 33,040 | 26 falling to 1 | 0 | 0.56 falling to 0.03 | 48 |

- The engine admits nothing while any request is paused, and S3R specifies the same (restore before admit). With the pool full, something is paused nearly all the time, so 125 requests wait from iteration 3,000 to 10,000 and the rest of the queue goes in as two bursts.
- The last burst starts near iteration 20,000. A response that runs to the cap needs about 11,400 iterations at draft length 6, so the run cannot end before 31,400 whatever else happens. The last quarter of the run (147 s of 585) is those late starters in a pool that empties: about 3,800 iterations' worth of pool capacity goes unused there, 11.5% of the run.
- The simulator shows the same waves and the same tail (admissions at iterations 5,800, 11,500 and 20,800 to 22,900 for this batch with the AIMD controller).

So the time a scheduler can recover in R1 is the tail, and the tail is set by when the last long response starts. Longest-first admission with true lengths removes it. A predictor that ranks well on average does not: completion time is a maximum, and one long response among the last starters keeps the whole tail. Starting every request early does not need a predictor at all.

## Cost model fitted on the replays

`fit_engine_cost.py` on the four replays of batch 0 (1,836 windows of 64 iterations; `results/engine_cost_l40s.json`). It reproduces each of the four runs within 0.2%, with a held-out window error of 0.4% (median) and 1.6% (90th percentile).

| Term | Fitted cost |
|---|---|
| Forward pass, fixed part | 5.88 ms |
| Iteration without a forward pass | 1.01 ms |
| Executed query token (after padding) | 13.9 µs |
| KV token read by a dense or verify pass | 0.158 µs |
| KV token read by a sparse draft pass | 0.197 µs |
| Extra query token of a verify step, per KV token | 0.0115 µs |
| KV token offloaded or restored | 1.26 µs |
| Active request, per iteration | 1.56 µs |

- A verify step with draft length 6 costs 1.4 passes over the request's cache (1 + 6 x 0.073), between the two cases bracketed before the run (1 and 7).
- Moving KV costs a ninth of the guessed 11.5 µs per token: transfers are about 2 s of a 585 s run and do not matter for the comparison of schedulers.
- The fixed part of a forward pass is a third of the speculative run (194 of 585 s), padding of query tokens to the captured graph sizes another 19 s.
- Limits of this fit: all four runs are the same batch, at draft length 6 or plain decoding. How cost changes with draft length is extrapolated until the timing grid and the replays at draft lengths 2, 4, 8 and 10 exist, so everything below that depends on draft length (A2, A9, A10 and the `d` variants) is provisional under either cost model. The check on other batches follows.
- Held-out check (jobs 30395762, 30395765, 30395771; predictions committed first in `results/replay_prediction_l40s_b07.json` and `..._b08.json`). The fit was made on batch 0 only and predicts the replays of batches 7 and 8 within 0.7% in time:

| Replay, forced lengths | Predicted | Measured | Iterations predicted | measured |
|---|---|---|---|---|
| Batch 7, draft length 6 | 577.1 s | 573.3 s | 34,534 | 33,619 |
| Batch 7, plain | 1,067.6 s | 1,067.9 s | 24,834 | 24,840 |
| Batch 8, draft length 6 | 655.8 s | 659.9 s | 37,608 | 37,819 |
| Batch 8, plain | 1,250.6 s | 1,250.5 s | 26,915 | 26,931 |

- Run-to-run noise: the repeat of batch 0 on another node took 587.8 s at draft length 6 and 1,105.3 s plain against 585.3 s and 1,105.2 s (+0.4% and +0.01%; iterations 33,730 against 33,041 with speculation, identical when plain). Differences between arms below about half a percent on a single batch are inside this noise.

## Every arm on ten profiling batches

`headroom.py` (plan Task 8) on all 10 profiling batches (5 merged batches for R2), with the simulator moving KV in 1,024-token chunks as the engine does. Mean reduction of completion time against A1, lowest and highest batch in brackets. "Measured" is the fit above; "provisional" is the plain-decoding model with one pass per verify and free transfers. R2 uses the L40S costs with the H200's KV budget, because no engine timing exists for the H200 yet. Files: `results/headroom_r1_measured.json`, `headroom_r1_provisional.json`, `headroom_r3_r1-16k_r2_measured.json`.

| Arm | R1, measured | R1, provisional | R1-16K, measured | R2, measured | R3, measured |
|---|---|---|---|---|---|
| A1 completion time | 615 s | 552 s | 1,231 s | 934 s | 118 s |
| A1 above the lower bound | 9.6% | 9.4% | 7.7% | 7.3% | 0.1% |
| A2, tuned fixed draft length | 0.0% | +0.1% | 0.0% | +0.1% | 0.0% |
| A4, stratified admission | +0.1% | 0.0% | 0.0% | +0.5% | +0.2% |
| A5, Seer's estimator | -1.6% | -1.8% | +0.3% | +0.6% | +0.2% |
| A7, group-aware predictor | -0.8% | -0.9% | +0.1% | +0.7% | +0.2% |
| A8, true lengths | +2.5% | +3.0% | +3.9% | +0.3% | +0.2% |
| A9, one draft length per batch | +1.6% (0.8 to 2.3) | +1.3% (0.3 to 3.9) | +1.4% (-1.3 to 4.8) | +2.2% (2.1 to 2.3) | +7.8% (7.1 to 8.6) |
| A10, draft length per rollout | +0.8% | +2.1% | +0.6% | +1.8% | +1.9% |
| A12, GRASS-J as planned | -0.2% (-1.7 to 0.8) | +0.5% (-0.5 to 1.3) | 0.0% (-2.3 to 3.7) | +2.4% (1.6 to 3.4) | +1.3% (0.9 to 1.8) |
| A13, GRASS-J with true lengths | +3.4% | +4.9% | +3.9% | +2.2% | +1.6% |
| A14, strong simple baseline | +0.1% | -0.1% | 0.0% | +0.4% | +0.2% |
| F1, admit before restore | 0.0% | -0.1% | +0.3% | 0.0% | 0.0% |
| F2, one waiting order, group-blind | +2.0% | +2.3% | +1.7% | +0.9% | +0.2% |
| F2a, same, group-aware | 0.0% | -0.2% | +0.2% | +0.6% | +0.2% |
| F2c, same, true lengths | +3.7% | +4.7% | +4.2% | +1.2% | +0.1% |
| F2d, F2 with A10's draft control | +2.3% (1.2 to 3.3) | +4.0% (2.2 to 5.6) | +2.1% (0.3 to 6.0) | +2.6% (1.8 to 4.4) | +1.8% (1.0 to 2.3) |
| F2cd, F2c with A10's draft control | +4.5% (3.7 to 5.6) | +6.5% (5.4 to 7.7) | +4.7% (2.3 to 8.2) | +3.0% (1.9 to 4.2) | +1.9% (1.3 to 2.3) |

The F arms are not in the plan's list. They change the one rule the plan kept from S3R for every arm, restore before admit. F1 admits queued requests before it restores paused ones. F2 keeps one order for everything that waits, queued or paused, longest predicted remaining work first; with the group-blind model that means: a queued request first, then paused requests by what their own progress implies.

What the table says:

- No regime reaches 5%, the threshold H1 had when this was run. With the measured costs the best realistic arm gains 2.3% in R1, 2.1% in R1-16K and 2.6% in R2, and the same design with true lengths 4.5%, 4.7% and 3.0%. Perfect knowledge of every length would not reach 5% either.
- Why: in R1 the pool is full for most of the run, so the number of iterations is set by KV-token-iterations divided by the budget, which no order changes. An order only changes the start, before the pool fills, and the tail, when the last long requests cannot fill it. A1 is 9.6% above the lower bound and about half of that is recoverable with true lengths.
- The planned GRASS-J (A12) gains nothing in R1 (-0.2%) and 2.4% in R2, where it equals independent draft control (A11, 2.4%).
- Group information does not help in any regime: the group-aware model is level with or below the group-blind one inside the same scheduler (A7 against A6, F2a against F2), and Seer's estimator is below the baseline in R1. The predictor scores on 10 batches say why (`results/predictor_eval.json`): at equal progress the group-aware model ranks lengths as well as Seer and no better (Spearman 0.48 against 0.47 at 4,096 tokens), although its probabilities are better calibrated (Brier score 0.21 against 0.30).
- A cautious group-aware order does not change this. F2a ranks waiting requests by the expected remaining length; ranking them by an upper quantile of the predictive distribution (`CensoredPredictor(quantile=...)`), so that a group that may still run long is not put behind, gives -0.2% at the 75th percentile, +0.4% at the 90th and +0.8% at the 95th in R1 with the measured costs (10 batches, single batches between -2.2% and +3.6%), against +2.0% for the group-blind order (-0.0% to +3.7%) and +3.7% with true lengths. Dropping the stratified admission does not help either (+0.9% at the 90th percentile, +0.7% with 2 per group). The group-blind order is unchanged by the quantile, since it depends on a request's own progress only. No support for H3 in this form either.
- Shadow prices add nothing over independent draft control (A13 against A11c: +0.2% in R1, -0.4% in R1-16K, +0.4% in R2). No support for H4.
- One draft length per batch does better than a draft length per rollout in every regime with the measured costs, by 0.9 points in R1 and 6.4 points in R3. The two controllers choose the same draft lengths on average; the difference is that requests with a common draft length stay in step. That effect is the next section.
- F2 keeps more requests paused than the baseline: its host store peaks at 1.6 GPU pools, above the engine's 1.5. It needs a cap on paused KV or a larger store.

## Cycles in step: a lever outside the plan

In the replays almost every iteration has a forward pass (33,005 of 33,040 at draft length 6), because requests are admitted and restored one at a time and keep the phase they started with: in any iteration some draft, some verify and some wait. The engine does this on purpose. SparseSpec's scheduler puts a new request in the least-loaded phase so that every iteration carries the same mix, and the paper reports that separate draft and verify batches are up to 2 times slower and that the mixing scheduler is worth 1.23 times in its ablation [@zhao-2025-sparsespec, pp. 5-10].

The fitted costs on the L40S point the other way. If all running requests are in the same phase, the wait iteration of each cycle needs no forward pass (1.0 ms instead of 5.9 ms plus its tokens), and the draft iterations carry exactly 128 tokens instead of about 208 padded to 256. The simulator has this as an option (`SimConfig.align_cycles`: a request that starts or resumes waits less than one cycle until it is in step). Mean over the 10 profiling batches, measured costs:

| | R1 | R3 |
|---|---|---|
| A1 with cycles in step | +5.0% | +6.7% |
| F2 with cycles in step | +6.7% | |
| A9, one draft length per batch (in step from the moment it switches from plain decoding) | +1.6%, +4.7% with the option | +7.8% |

This is a prediction of a cost model, not a result, and it rests on three things the replays do not show:

- The cost of an iteration without a forward pass comes from the last windows of each run, where a single request is left. Whether it stays near 1 ms when 128 requests finish their cycle in that iteration is not measured.
- With 128 requests in step a verify pass has 896 query tokens. The engine has captured graphs up to 640 tokens and runs larger passes without one, at a cost no run has measured yet. Larger graphs can be captured.
- The cost per query token is fitted on passes of at most 640 tokens. Above that the GPU may be slower per token, which is SparseSpec's argument.

The default runs cannot show whether this holds, synchronized batches included. The engine admits one request per iteration and its default phase assignment (`batch_policy="greedy"`) gives each new request the least-loaded phase, so a batch whose requests start together is as mixed as a replay: the 16-request test run at draft length 6 had a forward pass in 680 of 681 iterations (job 30395771). The engine has a second assignment, `batch_policy="naive"`, which puts a new request in the phase most requests are in. A restored request keeps the phase it was paused in under both (`serve/scheduler/spec_scheduler.py`, `add_request`).

`naive` does not put a batch in step either. With asynchronous CPU scheduling a cycle has k + 2 iterations (k drafts, verify, wait), and a new request spends one iteration on its prompt before its first draft. The index `naive` gives it matches the common phase only when that phase is one of the first k - 1 draft steps. Admitted while the others are at their last draft, their verify or their wait, it ends up one to three steps ahead and stays there, since all cycles have the same length. At draft length 6 that is 3 of every 8 admissions, so a batch settles into about three groups one step apart, and every iteration still has a forward pass.

The engine fork therefore has a third assignment, `batch_policy="step"` (`serve/scheduler/step_policy.py`, fork commit 547005c):

- A request at the start of a cycle takes the index of the phase most active requests are in, and runs a shortened cycle. This covers new requests and any request that got out of step.
- If the others are verifying or waiting at that moment, it is set aside for the one or two iterations until they start drafting.
- A restored request with drafts in flight waits, with its KV on the GPU, until the common phase is its own: at most one cycle.
- When every active request waits for its verify result, nothing is offloaded in that iteration (the engine cannot offload a waiting request, and none of them allocates KV).

The rules are tested against a copy of the scheduler's phase state machine (`tests/test_step_policy.py` in the fork: one phase after the first cycles, no iteration that mixes drafts and verifies, one iteration without a forward pass per cycle, waits of at most one cycle). The engine has not run them on a GPU yet.

Runs, all on Sydney's account with tag `step` (`results/engine_timing/l40s-step/`), draft length 6: the grid at 16, 64 and 128 requests under `greedy`, `naive` and `step`, and the replay of batch 0 with forced lengths under `naive` and `step` (jobs 30419759, 30419760, 30419766 for `greedy` and `naive`; the `step` job was handed over later the same evening). `profile_engine.py --batch-policy`, or `GRASS_BATCH_POLICY` for the Slurm job, picks the assignment; runs with another value than `greedy` carry it in their name.

Predictions written before any of these runs is read (`results/step_prediction_l40s.json`, made by `predict_step.py` with the fit on the replays):

| Run, draft length 6 | greedy | new requests in step | all in step |
|---|---|---|---|
| Grid, 16 requests | 102.5 s | 94.8 s (-7.5%) | same |
| Grid, 64 requests | 66.8 s | 62.6 s (-6.3%) | same |
| Grid, 128 requests | 39.4 s | 36.5 s (-7.4%) | same |
| Replay of batch 0 | 585.2 s | 575.6 s (-1.6%) | 553.6 s (-5.4%) |

- The file calls the middle column `naive`. It was written before the limits of the engine's `naive` were read from the code, and it describes new requests fully in step with restored ones left alone. No engine run does exactly that. The `step` runs are to be compared with the last column (in the grid nothing is paused, so the two columns agree). For the engine's `naive` the expectation, stated here before its results are read, is little or no gain in the grid: with three groups one step apart no iteration is free of a forward pass.
- In the grid under `step` the two unknown costs are measured directly: the iteration without a forward pass with many requests active, and the verify pass above 640 query tokens (276 such passes at 128 requests, none at 16 and 64 apart from one). If those passes turn out slow, larger graphs can be captured (`captured_args` in `serve/model/graph_model.py`).
- In the replay about 400 requests are paused and restored. Left in the phase they were paused in, they cost three quarters of the gain in the simulator (`align_restored=False`); `step` brings them back.
- If the grid under `step` is slower than under `greedy`, SparseSpec's mixing is right on this card as well and the idea is dropped.
- A cost model fitted on runs in step must not be applied to mixed batches without mixed runs in the fit, and the other way round.

Results under `greedy` and the engine's `naive` (jobs 30419759, 30419760, 30419766; `results/engine_timing/l40s-step/`), read on 2026-11-25 before the `step` job finished:

| Run, draft length 6 | greedy, predicted | greedy, measured | naive, measured | naive against greedy |
|---|---|---|---|---|
| Grid, 16 requests | 102.5 s, 11,585 it | 105.6 s, 12,208 it | 112.7 s, 12,816 it | +6.7% |
| Grid, 64 requests | 66.8 s, 5,214 it | 71.4 s, 6,025 it | 75.1 s, 6,312 it | +5.2% |
| Grid, 128 requests | 39.4 s, 2,460 it | 39.2 s, 2,633 it | 40.6 s, 2,624 it | +3.6% |
| Replay of batch 0 | 585.2 s | 585.3 and 587.8 s (earlier runs) | 599.6 s | +2.2% |

- `naive` behaves as read from the code: a forward pass in 99% of its iterations (12,711 of 12,815 at 16 requests, 33,362 of 33,363 in the replay), so it is not a batch in step, and it is slower than `greedy` everywhere.
- The simulator's `greedy` predictions for the grid are off by +3.0%, +6.9% and -0.5% in time and 5 to 15% short in iterations. The cause is in the window tables: the requests of a synchronized batch do not finish together. At 64 requests all are active for 70% of the run, then they finish one by one, and a single request runs alone for the last 8%. Every request decodes the same number of tokens, so the difference is the acceptance rate of the individual request: the slowest one advances about 4.7 tokens per cycle against 5.9 for the typical one. The simulator gives every request the same acceptance curve. In the replays this does not show (time within 0.7%) because memory, not the slowest request, sets their length. It matters wherever a batch waits on its last requests: R3, short workloads, and the tail of every batch. Per-request acceptance is not recorded yet.
- The cost model itself holds for mixed batches: applied to the measured windows of the three new `greedy` grid runs, which it was not fitted on, the fit from the replays gives their time within -1.7%, -0.4% and +0.3%.
- It does not hold for uneven iterations. The same fit is short for every `naive` run: -2.3%, -1.8% and -3.8% in the grid (16, 64, 128 requests) and -2.2% in the replay, although `naive` executes fewer padded query tokens than `greedy` at 128 requests (559K against 578K). Under `naive` most verify steps fall into one iteration of the cycle (about 560 query tokens at 128 requests) and the other iterations are light, and the time goes into the forward passes (34.6 s against 32.2 s). So a large pass costs more than the linear model says, about 0.6 ms per iteration at 128 requests. This is the assumption the in-step prediction rests on, and it is SparseSpec's argument for mixing.
- Expectation for the `step` runs, written before they are read: the gain will be below the committed prediction, most clearly at 128 requests, where the verify pass has 896 query tokens and no captured graph, and it may be negative there. At 16 and 64 requests the passes stay within the captured sizes and the skipped pass per cycle should still show.

Results under `step` (job 30445135, engine 547005c, `results/engine_timing/l40s-step/*-step.*`), read on 2026-11-25:

| Run, draft length 6 | greedy | step, predicted | step, measured | against greedy | iterations with a forward pass |
|---|---|---|---|---|---|
| Grid, 16 requests | 105.6 s | 94.8 s (-7.5%) | 101.0 s | -4.4% | 10,622 of 12,137 |
| Grid, 64 requests | 71.4 s | 62.6 s (-6.3%) | 67.5 s | -5.5% | 4,792 of 5,465 |
| Grid, 128 requests | 39.2 s | 36.5 s (-7.4%) | 55.5 s | +42% | 2,373 of 2,689 |
| Replay of batch 0 | 585.3 s | 553.6 s (-5.4%) | failed at iteration ~2,600 | | |

- The policy does what it was written for: one iteration in eight has no forward pass, as in the rules' tests.
- At 16 and 64 requests, where every pass fits a captured graph, keeping cycles in step is 4.4% and 5.5% faster than the engine's mixing, against 7.5% and 6.3% predicted. The direction holds and SparseSpec's mixing loses on this card at these sizes; the size is below the prediction, as expected before the results were read.
- At 128 requests the verify pass has 896 query tokens and runs without a CUDA graph (`q_eager` 223,866 tokens). Forward passes take 43.5 s against 32.2 s under `greedy`. This is the cost of the eager path, not of being in step; the run says nothing yet about 896-token passes inside a graph.
- The replay died with "CUDA error: an illegal memory access" at about iteration 2,600, with 128 requests active, the KV pool 86% full and nothing offloaded yet. Cause, read from the engine source: the attention kernel writes the scores of all verifying requests into a buffer of 256K tokens per KV head (`MAX_TOTAL_VERIFY_KV_LEN` in `serve/request/kv_cache_ptr/pillar.py`). Under mixing about an eighth of the batch verifies at once; in step all of it does, and 128 contexts of about 2,050 tokens pass 262,144 at that point (86% of the 302,858-token pool is 260K). The Python check is an assert, removed by `PYTHONOPTIMIZE=1`. In the grid at 128 requests the contexts stay below 1,810 tokens (232K), so it ran.
- Fix in the fork (5ef31c5, branch `claude/project-thread-8w8zfk`, not yet run): the buffer size can be set (`GRASS_MAX_VERIFY_KV`, 320K for runs in step, above the whole pool), a clear error replaces the stripped assert, the kernel's compiled name includes the size, and extra graph sizes can be captured (`GRASS_GRAPH_SIZES`, 704 to 896 for 128 requests in step). `profile_engine.py` sets both for `batch_policy="step"`.
- The rerun with that fix (job 30497912, engine 5ef31c5) captured the graphs up to 896 tokens and then ran out of GPU memory in both runs, in the top-k step that follows a verify: its scratch is about 8 MiB per verifying request, 1 GiB when 128 verify in the same iteration. The fork runs that step in chunks of 16 requests (c44040a). The next rerun (job 30646660) ran out of memory in the sampler, which allocates probabilities for every query token times the vocabulary (410 MiB for 700 tokens) while 43 of 44.4 GiB were held. In step the verify iteration needs about 1 GiB more transient memory than under mixing.
- Four limits of the engine therefore assume mixed phases: the verify buffer, the captured graph sizes, the top-k scratch and the sampler's transient memory. Each was found by a failed run.

Results with every pass in a CUDA graph (2026-11-26, engine c44040a, GPU memory share 0.75 instead of 0.80 for both policies, pool 282,076 tokens; `results/engine_timing/l40s-step75/` and `l40s-greedy75/`, jobs 30649513 and 30649515, one run each, on two different L40S nodes):

| Run, draft length 6 | greedy | step, predicted | step, measured | against greedy | forward passes, greedy / step | executed query tokens, greedy / step | time in forward passes, greedy / step |
|---|---|---|---|---|---|---|---|
| Grid, 128 requests | 39.1 s | -7.4% | 40.2 s | +3.0% | 2,583 / 2,317 | 580K / 482K | 32.3 / 34.4 s |
| Replay of batch 0, recorded lengths | 598.0 s | -5.4% | 611.5 s | +2.3% | 35,430 / 31,072 | 5.18M / 4.50M | 510.9 / 537.1 s |

- The prediction fails at 128 requests and in the replay: in step is 2 to 3% slower than the engine's mixing, where 5 to 7% faster was predicted. Iterations, tokens and acceptance are the same under both policies (35,465 against 35,544 iterations, acceptance 0.787 against 0.788).
- The policy did what it should: 12% fewer forward passes and 13% fewer executed query tokens in the replay, no eager passes (2,270 eager query tokens of 4.5M). The time in forward passes still rose by 5%. The linear cost model fitted on the greedy replay's windows predicts 476 s of forward time for the step run; it took 537 s (+13%). Fitted on the step run it predicts 579 s for greedy, which took 511 s. So one verify pass over the whole batch costs more than the same verify work spread over eight passes, by more than the skipped pass and the padding save. This is SparseSpec's argument for mixing, and at this batch size it holds on the L40S.
- The two runs were on different nodes. Windows with fewer than 20 active requests take 7.23 and 7.26 ms per iteration, so the nodes are equally fast to within 0.4% where the policies do the same thing. In every band of load above that the step run is slower per iteration (16.4 against 16.2 ms at 20 to 60 active, 19.1 against 18.6 at 60 to 100, 20.0 against 19.3 above 100).
- Together with the first step job: in step gains 4.4% and 5.5% on synchronized batches of 16 and 64 requests with contexts up to 1,600 tokens, and loses 2 to 3% at 128 requests and in the replay, whose contexts reach 8,192 tokens. In the replay it does not gain even while 20 to 60 requests are active, so the gain is tied to short contexts as well as to small batches: there the fixed cost of a pass is a large share, and with long contexts the attention over the cache is.
- Lower memory share itself: the greedy replay takes 598.0 s at share 0.75 against 585.3 and 587.5 s at 0.80 (pool 7% smaller, about 2% slower).
- For the plan: cycles in step is not an intervention for R1 or R2. The simulator's `align_cycles` gain (5 to 7% in every regime) rests on the linear pass cost and is not supported by the engine at these sizes. It may still hold in R3 (32 active, short of memory pressure), which has not been run in step with long contexts.

## Acceptance differs between requests

In a grid run every request decodes the same number of tokens and all start together, so the iteration a request finishes in is set by its tokens per cycle alone (`acceptance_spread.py`, `results/acceptance_spread_l40s.txt`; finish iterations from the window tables, resolution 64 iterations):

| Run, k=6 | Last finish / median, measured | Same, one acceptance rate (iid) | SD of tokens per cycle, measured | Same, iid |
|---|---|---|---|---|
| 16 requests, greedy / naive / step | 1.13 / 1.11 / 1.09 | 1.02 | 0.35 / 0.45 / 0.36 | 0.05 |
| 64 requests, greedy / naive / step | 1.23 / 1.26 / 1.11 | 1.03 | 0.34 / 0.36 / 0.30 | 0.08 |
| 128 requests, greedy / naive / step | 1.18 / 1.17 / 1.20 | 1.05 | 0.28 / 0.29 / 0.31 | 0.11 |

- Tokens per cycle differ between requests 2.5 to 9 times more than cycle-to-cycle chance gives (SD ratio; largest in the long 16-request runs). The slowest request of a 64-request batch advances about 4.7 tokens per cycle, the median one 5.8. 20 to 23% of a grid run's time comes after its first request has finished.
- It is not an artefact of decoding past a stop token: at 128 requests no request reached one (`first_stop` empty) and the spread is the same.
- Acceptance also falls with position for every request, from about 0.98 of drafted tokens in the first 64 iterations to 0.75 to 0.8 later, as the sparse budget covers a smaller share of the context.
- The simulator has the spread as an option (`SimConfig.acceptance_spread`: each request's survival curve raised to the power exp(spread x z), z normal; `acceptance_group_share` for the part shared within a GRPO group). A spread of 0.2 to 0.3 reproduces the grid runs' iterations and finish spread (`calibrate_acceptance_spread.py`, `results/acceptance_spread_calibration.txt`), which explains most of the 5 to 15% of iterations the predictions were short. In the replay of batch 0 it changes the mixed run by +0.2% (memory, not the slowest request, sets its length) and shrinks the in-step gain from 5.4% to 4.4% (one seed).
- Acceptance is a property of the prompt (`acceptance_groups.py`, `results/acceptance_groups_l40s.txt`; runs with the per-request record, job 30497916, `results/engine_timing/l40s-acc/`). Compared in the same window of output position, the accepted share of drafted tokens has an intraclass correlation over prompts of 0.67 to 0.74 after the first 256 tokens (0.55 in one window of the natural replay), in the grid runs, where all lengths are equal, as in the replays. A request's value correlates with the mean of its siblings at 0.7 to 0.8. Within a request the two halves correlate at 0.66 to 0.80.
- The first 256 tokens say little: acceptance is 0.96 for everyone there, because the sparse budget still covers most of the context. A request's own first 256 tokens predict its tokens 256 to 1,024 with r = 0.36 to 0.45, its siblings' first 256 tokens with r = 0.33 to 0.61. The useful signal is the running acceptance of the siblings at the same position.
- The measured survival curve of the natural replay (0.949, 0.887, 0.819, 0.752, 0.688, 0.628 for 1 to 6 drafts) is S3R's Figure 9 to the third digit (0.950, 0.887, 0.820, 0.753, 0.689, 0.629), so the simulator's curve was right on average.
- A draft length per prompt gains little by itself. Counting iterations only (tokens per cycle over k + 2 iterations, from each prompt's survival curve), the best draft length per prompt is 3 to 6, but tokens per iteration are flat around the optimum: a draft length per prompt is 0.3 to 0.4% better than the best common one. The same count puts the best common draft length at 4, 2% above 6 in tokens per iteration; whether that holds in seconds needs the replays at other draft lengths.
- Where the group signal can matter instead: prompts differ by up to 40% in tokens per cycle (4.6 to 6.6 at draft length 6), so remaining iterations differ from remaining tokens, and the slowest prompts sit in the tail of a batch. The simulator's `acceptance_group_share` can now be set from data (about 0.7).

## Other workload shapes

Whether another workload would leave a scheduler more to gain, before anyone generates traces for it (`shape_sweep.py`, `results/shape_sweep_r1.txt`). The lengths of profiling batches 0 to 4 under the 16K cap are multiplied by a factor and capped at 8,192; engine, pool and limit are those of R1, costs measured. Reduction against A1, mean over the 5 batches:

| Lengths | At cap | Mean | A1 | Pauses | A1 above bound | F2 | F2a | Seer | True lengths | A1 in step | True lengths in step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| x 1 (R1) | 49% | 6,486 | 621 s | 301 | 9.3% | +1.7% | +0.2% | -0.9% | +3.4% | +4.9% | +8.2% |
| x 0.75 | 34% | 5,704 | 525 s | 278 | 10.9% | +1.3% | +0.4% | +0.5% | +4.4% | +5.2% | +9.3% |
| x 0.5 | 17% | 4,462 | 378 s | 123 | 13.8% | +0.1% | -0.5% | -0.2% | +5.5% | +5.7% | +10.6% |
| x 0.37 | 0% | 3,302 | 241 s | 37 | 17.5% | -1.2% | +0.9% | -0.5% | +7.4% | +6.2% | +13.2% |
| x 0.25 | 0% | 2,231 | 140 s | 0 | 15.7% | -1.6% | +1.4% | +0.1% | +9.4% | +6.8% | +15.5% |
| x 0.25, 2 groups full length | 6% | 2,490 | 187 s | 0 | 6.6% | -4.2% | -2.7% | -2.4% | +5.1% | +6.6% | +11.3% |
| x 0.25, 4 groups full length | 12% | 2,761 | 219 s | 0 | 9.2% | -2.1% | +0.4% | +0.6% | +7.2% | +6.1% | +12.9% |

- Shorter rollouts relative to GPU memory leave more for a scheduler: the baseline's distance to the lower bound grows from 9% to 14 to 18%, and the order with true lengths gains 5.5 to 9.4% in place of 3.4%. A higher cap goes the other way (R1-16K above).
- No realistic predictor collects it. F2, F2a and Seer's estimate stay between -4.2% and +1.7% in every shape, and single batches spread over several points in both directions. The group-aware model is 2 to 3 points better than the group-blind one where rollouts are short, the first sign of H3's direction, but it ends near +1%.
- A reading that fits, not tested: the gain with true lengths comes from starting the long rollouts in the first wave, and at that moment no prompt has produced a sample. What the group-aware model learns from siblings arrives after the first 128 requests are running. A prior per prompt that exists before the batch starts would be needed, for example the lengths the same prompt had at an earlier training step.
- With lengths at a quarter nothing is paused and the 128-slot limit is what binds. A baseline that raised the limit would have nothing left to order, so the gains in that row belong to the fixed limit as much as to the workload.
- Cycles in step gain 5 to 7% in every shape, and 8 to 15% together with true lengths. The two add up.

## What it means for the plan

- The simulator can be trusted for iteration counts and for the shape of a run, and with the fitted costs for the time of the two configurations that were measured. Costs at other draft lengths and in step are still to be measured (timing grid, replays at draft lengths 2, 4, 8, 10).
- A 5% gain is not reachable by scheduling in any regime: the planned GRASS-J gains nothing in R1 and 2.4% in R2, the best variant 2.1 to 2.6%, and true lengths would give 3 to 4.7%. Premise P0 (A1 at least 10% above the lower bound) fails in every regime (9.6%, 7.7%, 7.3%, 0.1%). On these numbers Sydney replaced the 5% threshold of H1 on 2026-11-24 by a speedup whose interval excludes 0, at no more than 1% scheduling overhead and within the engine's memory (plan, section 1).
- H3 (group information helps) and H4 (jointness) have no support in the simulator in any regime.
- What holds up: one waiting order with early admission (F2) is worth about 2% in R1 and R1-16K, per-batch draft control 1.5 to 2%, and both are simple. Keeping cycles in step gains 4.4% and 5.5% on synchronized batches of 16 and 64 requests with short contexts, but is 3.0% slower at 128 requests and 2.3% slower in the replay of batch 0 (all passes in CUDA graphs), against a predicted gain of 5 to 7%: one verify pass over the whole batch costs more than the linear cost model says. The simulator's in-step gain does not carry to R1.
- Gate G0 on Mon Nov 30 has to decide what the project claims. The options the evidence leaves: (a) fallback F3 as planned, a measured decomposition of where a rollout's time goes in this engine with the lower bound, the tail mechanism and the negative result for group-aware scheduling, plus the small gains of F2 and per-batch draft control; (b) the same with cycles in step as the main intervention, which the runs of 2026-11-26 do not support for R1. Which variant A12 is, and whether (b) counts as a minor change to the proposal, is Sydney's call at the gate. Under the new H1 the variant has to be one that gains on every profiling batch: F2 with draft control does in R1 (1.2 to 3.3% across the 10 batches), the planned GRASS-J does not.
