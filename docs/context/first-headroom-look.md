---
title: "First look at headroom: what scheduling and draft length can gain in R1"
type: synthesis
created: 2026-11-24
updated: 2026-11-24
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

## Every arm on four profiling batches

`headroom.py` (plan Task 8) on profiling batches 0, 1, 4 and 7, R1, AIMD limit 80 to 128, provisional cost model with one pass per verify (the case the replays support), KV moved in 1,024-token chunks as in the engine. The share of responses at the 8,192 cap is 35%, 49%, 62% and 36% in these batches. Mean reduction of completion time against A1 over the four batches, lowest and highest batch in brackets. Batches 1, 4 and 7 were read from the cluster's output before their files reached the repository; the table is rerun on all 10 batches when they are committed.

| Arm | Transfers free | 11.5 µs per KV token moved |
|---|---|---|
| A2, tuned fixed draft length (8) | 0.0% | +0.1% |
| A4, stratified admission | +0.7% | +0.7% |
| A5, Seer's estimator | -1.3% | -1.4% |
| A7, group-aware predictor | -0.8% (-1.6 to -0.5) | -0.9% |
| A8, true lengths | +3.5% (2.2 to 5.4) | +2.4% |
| A9, one draft length per batch | +1.6% | +1.4% |
| A10, draft length per rollout | +1.9% (1.1 to 2.4) | +1.7% |
| A12, GRASS-J as planned | +0.5% (0.0 to 0.9) | +0.2% |
| A13, GRASS-J with true lengths | +4.9% (3.6 to 6.9) | +3.8% |
| A14, strong simple baseline | -0.1% | -0.1% |
| F1, admit before restore, no predictor | +0.9% (0.3 to 1.7) | +0.9% (0.1 to 1.8) |
| F2, one waiting order, group-blind model | +2.5% (1.2 to 4.4) | +1.8% (0.2 to 3.9) |
| F2a, same with the group-aware model | -0.1% (-1.1 to 1.0) | -0.7% |
| F2c, same with true lengths | +4.7% (3.8 to 6.1) | +3.7% |
| F2d, F2 with A10's draft control | +3.9% (3.6 to 4.1) | +3.1% (2.8 to 3.5) |
| F2cd, F2c with A10's draft control | +6.6% (5.9 to 7.7) | +5.5% |

The F arms are not in the plan's list. They change the one rule the plan kept from S3R for every arm, restore before admit. F1 admits queued requests before it restores paused ones. F2 keeps one order for everything that waits, queued or paused, longest predicted remaining work first; with the group-blind model that means: a queued request first, then paused requests by what their own progress implies.

What the table says, with the caveat that it is 4 batches and a provisional cost model:

- A1 exceeds the lower bound by 9.6%. Premise P0 asked for 10%.
- The planned GRASS-J (A12) gains 0.5%. Its scheduler loses what its draft control gains.
- Group information does not help in any arm. The group-aware model does worse than the group-blind one inside the same scheduler (F2a against F2, A7 against A6), for the reason above: it holds predicted-short requests back, and the ones it gets wrong become the tail.
- Shadow prices add nothing to independent draft control even with true lengths (A13 against the same scheduler with A10's controller: -0.3%), and per-rollout draft length adds 0.3% over per-batch (A10 against A9). By the gate's rules that is fallback F4 and no support for H4.
- Draft control is worth 1.5 to 2% and is the most stable gain. It decodes plainly at short contexts and when few requests are active, and uses draft lengths of 6 to 8 otherwise; 7% of tokens come from plain decoding.
- The best realistic arm is F2d at 3.9% (3.1% if transfers cost what was guessed), every batch between 2.8 and 4.1%. With true lengths the same design reaches 6.6%, so perfect length information is worth at most about 2.5 points over none.
- F2 keeps more requests paused than the baseline: its host store peaks at 1.6 GPU pools in one batch, above the engine's 1.5. It needs a cap on paused KV or a larger store.

## What it means for the plan

- The simulator can be trusted for iteration counts and for the shape of a run; the measured cost model (Task 7, the timing grid) is still needed for its coefficients and for transfers.
- In R1 the whole recoverable loss is about 10% of the baseline's time, and it sits in the tail. H1's 5% is not reached by the planned GRASS-J (0.5% on four batches) and is missed by the best variant found so far (3.9%).
- Gate G0 on Mon Nov 30 has to decide what A12 is. The evidence so far points to: one waiting order with early admission as the scheduler, a risk-aware use of group information or none, per-batch draft control (fallback F4), and no claim for jointness (H4). Whether 5% stays the threshold of H1 is Sydney's call at the gate.
- The decomposition is a result in its own right: where a rollout's time goes in this engine, why order matters only through the tail, and why a good average predictor does not shorten it.
