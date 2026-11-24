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

## What it means for the plan

- The measured cost model (Task 7) decides the gate: the engine's per-iteration overhead, how verify cost scales with draft length, and the transfer rate. It moves ahead of everything else that needs a GPU.
- In R1 the scheduling lever looks worth 0 to 3%, and draft-length control another 1 to 2% by a shadow-price estimate (plain decoding below about 500 tokens of context, longer drafts at long contexts). H1's 5% would then not be reached in R1. Gate G0 has rules for this outcome (fallback F3): the emphasis moves to draft control, to the regime map, and to explaining where the time goes.
- The decomposition above is itself a result worth reporting: it says in which regimes group-aware scheduling can matter (large per-iteration overhead relative to attention cost, slots binding before memory) and in which it cannot.
