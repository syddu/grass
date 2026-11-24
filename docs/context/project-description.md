---
title: "Project description"
updated: 2026-11-24
---

# GRASS: Group-Aware Rollout Acceleration with Sparse Speculative Decoding for GRPO

> Drafted on 2026-11-24 from the submitted proposal (`TinyML_Proposal.pdf` in this folder).
> The proposal is the fixed starting point. The refined design is in `input/ideas/grass-design.md`
> and the detailed plan is in `input/ideas/grass-plan.md`.

## Research question

In synchronous GRPO rollouts served by a sparse self-speculative decoding engine (SparseSpec / S3R),
how much batch completion time can be removed, without changing the sampled response distribution,
by (a) scheduling rollouts with group-aware predictions of remaining work, (b) adapting the draft
length per rollout, and (c) deciding both together? In which regimes does each lever matter?

## Context and motivation

GRPO samples several responses per prompt and each update waits for every response. Response lengths
are long-tailed, so a few long rollouts hold back the batch while the GPU is underused. S3R applies
sparse self-speculative decoding to rollouts with a fixed draft length and a KV-memory-driven
concurrency controller. Its own appendix lists an adaptive draft horizon, tracking batch and context
to decide where speculation helps, and coordinating KV management with group completion as future
work. GRASS takes up those three items.

## Methodology

Quantitative systems study. Phase 0 measures the workload and the engine's cost surface and bounds
the headroom of each lever with a trace-driven simulator. Later phases implement a group-aware
scheduler, a per-rollout draft-horizon controller, and a joint rule inside the SparseSpec engine,
and compare them against an S3R-style baseline on replayed rollout batches (Qwen3-1.7B,
DAPO-Math-17K, MIT Engaging GPUs). A verl training run is not scheduled and is named as future work.

## Expected outcomes

Final presentation on Thursday 2026-12-03 and course final report for MIT 6.5940 (Fall 2026), due 2026-12-13, plus code and traces.

## Scope boundaries

Out of scope: asynchronous or partially synchronous RL, methods that drop, truncate or replace
responses, trained draft models, multi-node KV pools, and changes to the GRPO algorithm itself.

## People

Sydney Du, Alice Cheng, Rebecca Wang (MIT). All three run experiments, each on their own Engaging
account; the split is in section 7 of the plan and in the repository's `docs/instructions.md`.

## Timeframe

Proposal submitted by 2026-11-19. Final project presentations on 2026-12-03, 12-08 and 12-10; this team presents on Thursday 2026-12-03.
Project report due 2026-12-13 (dates from the course page, read on 2026-11-24).
Internal milestones: gate G0 on Mon Nov 30, hypotheses frozen Tue Dec 1 at noon, results freeze for the talk
Wed Dec 2 at noon, gate G1 Sat Dec 5, code freeze Tue Dec 8 at noon, data freeze Thu Dec 10, report draft Sat Dec 12.
