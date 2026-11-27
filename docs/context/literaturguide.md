---
title: "Literature guide: GRASS"
created: 2026-11-24
updated: 2026-11-24
---

# Literature guide: group-aware scheduling and draft control for speculative GRPO rollouts

Search date: 2026-11-24. Every number in this guide was read from the cited paper, repository or page on that date. Where a statement is our own reading or estimate it says so. No PDFs were downloaded in this phase; `acquire-sources` does that next. The audit trail is in `audit-log-2026-11-24.json`.

## 1. Quellentabelle (gewichtet)

Weighted source table. The heading and column names are kept in the form the project tools expect.

| Grade | Autor Jahr | Kurztitel | OA/Zugang | DOI/Link |
|-------|------------|-----------|-----------|----------|
| A | Liu 2024 | turbospec | ✓ OA | [arXiv:2406.14066](https://arxiv.org/abs/2406.14066) |
| A | Zhao 2025 | sparsespec | ✓ OA | [arXiv:2512.01278](https://arxiv.org/abs/2512.01278) |
| A | Qin 2025 | seer | ✓ OA | [arXiv:2511.14617](https://arxiv.org/abs/2511.14617) |
| A | Kim 2026 | efficientrollout | ✓ OA | [arXiv:2606.18967](https://arxiv.org/abs/2606.18967) |
| A | Liu 2026 | sparsespecl | ✓ OA | [arXiv:2607.27735](https://arxiv.org/abs/2607.27735) |
| A | Xu 2026 | tailsieve | ✓ OA | [arXiv:2608.22788](https://arxiv.org/abs/2608.22788) |
| A | He 2026 | s3r | ✓ OA | [arXiv:2610.13202](https://arxiv.org/abs/2610.13202) |
| A | Zhang 2026 | arc | ✓ OA | [arXiv:2611.29156](https://arxiv.org/abs/2611.29156) |
| B | Leviathan 2023 | speculative | ✓ OA | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192) |
| B | Chen 2023 | speculative | ✓ OA | [arXiv:2302.01318](https://arxiv.org/abs/2302.01318) |
| B | Shao 2024 | deepseekmath | ✓ OA | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |
| B | Huang 2024 | specdecpp | ✓ OA | [arXiv:2405.19715](https://arxiv.org/abs/2405.19715) |
| B | Daliri 2024 | coupling | ✓ OA | [arXiv:2408.07978](https://arxiv.org/abs/2408.07978) |
| B | Sheng 2024 | hybridflow | ✓ OA | [10.1145/3689031.3696075](https://doi.org/10.1145/3689031.3696075) |
| B | Yu 2025 | dapo | ✓ OA | [arXiv:2503.14476](https://arxiv.org/abs/2503.14476) |
| B | Li 2025 | lapssd | ✓ OA | [arXiv:2505.17074](https://arxiv.org/abs/2505.17074) |
| B | Gao 2025 | rollpacker | ✓ OA | [arXiv:2509.21009](https://arxiv.org/abs/2509.21009) |
| B | Zhang 2025 | fastgrpo | ✓ OA | [arXiv:2509.21792](https://arxiv.org/abs/2509.21792) |
| B | Xu 2026b | bubblespec | ✓ OA | [arXiv:2605.08862](https://arxiv.org/abs/2605.08862) |
| B | Wang 2026 | darts | ✓ OA | [arXiv:2605.30859](https://arxiv.org/abs/2605.30859) |
| C | Graham 1969 | bounds | ◐ UB | [10.1137/0117039](https://doi.org/10.1137/0117039) |
| C | Nieberg 2010 | makespan | ✓ OA | [lecture slides](https://www.or.uni-bonn.de/lectures/ss10/scheduling_data/sched10_4.pdf) |
| C | Della Croce 2018 | lpt | ✓ OA | [arXiv:1801.05489](https://arxiv.org/abs/1801.05489) |
| C | Valluri 2026 | ssr | ✓ OA | [arXiv:2608.20359](https://arxiv.org/abs/2608.20359) |
| C | Gholipour 2026 | survey | ✓ OA | [arXiv:2609.25463](https://arxiv.org/abs/2609.25463) |

Legende. **Grade:** A core, must read; B supporting; C context. **OA/Zugang:** ● Bibliothek (already in the shared library) · ✓ OA (open, auto-downloadable) · ◐ UB (university licence) · ○ Fernleihe (manual) · ✗ (no copy located).

Counts: 8 A, 12 B, 5 C. The shared library at `/mnt/project-files/library` was queried first and is empty, so no source is marked ●. The bibkey of each row is `<surname>-<year>-<kurztitel>`, for example `he-2026-s3r`; the exception is `xu-2026-bubblespec`, listed as "Xu 2026b" to separate it from `xu-2026-tailsieve`.

## 2. Research question

In a synchronous GRPO rollout served by a sparse self-speculative engine, how much batch completion time can group-aware scheduling, per-rollout draft-length control and their joint use remove without changing the sampled distribution, and in which regimes does each lever matter? The guide therefore covers four bodies of work: speculative decoding inside RL rollouts, long-tail rollout scheduling, adaptive draft length, and the exactness of speculative sampling.

## 3. Primary sources

These are the systems the project builds on or compares against directly.

**S3R** [@he-2026-s3r]. Sparse self-speculation for GRPO rollouts on veRL 0.7.0. The paper says its rollout backend inherits the open-source implementation of Zhao et al. Setup: one node with 8 H100, four replicas with tensor parallelism 2, at most 256 decoding requests per replica, 256 prompts x 8 responses per step (512 per replica), Qwen3-1.7B and Qwen3-8B with thinking enabled, DAPO-Math-17k, temperature 1.0, caps of 16K and 24K tokens. Fixed draft length 6, sparse budget 5% with a 192-token minimum. Result for 1.7B: rollout 10.5 to 6.5 minutes (38.6% shorter), step 13.9 to 9.9 minutes, tau 5.59. The KV controller is additive-increase, multiplicative-decrease between 160 and 256 requests, driven by memory utilization and the number of paused requests waiting to be restored; under shortage it pauses the request with the smallest KV length and restores paused requests before admitting new ones. Compared with a fixed limit of 256 with offload, the controller cuts pages moved per 1K tokens from 18.0 to 1.3. Table 7 gives the break-even for Qwen3-8B at draft length 6: speculation loses even at 100% acceptance when live KV volume is at most 128K tokens, needs about 76% acceptance at 256K and about 46% at 512K. The appendix lists an adaptive draft horizon, tracking batch and context with fallback to autoregressive decoding, and KV management coordinated with group completion as future work. No code release was found.

**SparseSpec** [@zhao-2025-sparsespec]. The engine underneath. The same model drafts with sparse attention (PillarAttn) and verifies with full attention. A unified scheduler keeps requests in phase buckets and assigns a new request to the least-loaded bucket by adjusting its draft length; verification is delayed; KV is offloaded first-in first-out. Draft length 8 with 6.16 of 8 tokens accepted on average, up to 2.13x over vLLM. The public repository (`sspec-project/SparseSpec`, Apache-2.0) describes itself as a proof of concept that is not production-ready, with a custom vLLM fork under `3rdparty/vllm`, entry point `serve/run.py`, scheduler in `serve/scheduler/spec_scheduler.py`, tested on H100 with Qwen3-1.7B, 8B and 14B. It has no verl integration.

**Seer** [@qin-2025-seer]. The closest prior work on group-aware scheduling. Divided rollout over a global KV pool on 32 to 256 GPUs. One probe request per group is scheduled first; a group's length estimate is the maximum among its finished requests, initialized to the generation cap; requests are then scheduled approximately longest first with a starvation guard. Drafts come from a grouped suffix tree over sibling responses, with a per-batch draft length chosen by marginal benefit. Throughput gains of 44% to 104% over veRL. In the cumulative ablation the scheduling step moves speedup from 1.41 to 1.47, 1.42 to 1.56 and 1.16 to 1.27 on three workloads, and the paper reports that its scheduling reaches 96% of an oracle. It reports no within-group length correlation.

**ARC** [@zhang-2026-arc]. Two days old at the time of the search, and the most important reality check. Trace replay of priority ordering against first-come-first-served gives 1.02x for a static predictor, 1.08x for a re-implemented Seer probe predictor and 1.22x for an exact oracle. Online, Seer-style reordering changed rollout time by 0.83%. The paper attributes this to idle slot-time sitting in the final tail. ARC itself stops, parks and backfills groups, which changes which responses are kept, so it is outside GRASS's lossless scope.

**TailSieve** [@xu-2026-tailsieve]. Routes predicted-tail and bulk requests to different replicas with fixed speculative depths per route. Reports 1.033x for group-level longest-first, 1.167x and 1.282x for two oracle baselines, and 1.670x for the full system. Prompt-level length ranking is stable across adjacent checkpoints (AUC 0.957 to 0.985). Group size 8, 64 groups, a 16,384-token cap with about 3% truncated.

**EfficientRollout** [@kim-2026-efficientrollout]. Self-speculation with a 4-bit quantized copy of the policy as drafter, refreshed each step, with a roofline-based on/off toggle and an adaptive draft-length ladder. Rollout latency down by up to 19.6%. The released code vendors veRL 0.7.0 and vLLM 0.11.2, which makes it the fallback training stack.

**Code and data.** SparseSpec repository as above. `harrisonxliang/SparseSpec4RL` was created on 2026-11-24 with a README identical to SparseSpec's and no documented verl integration; it is not this team's, and its relation to S3R is unknown. No public S3R code was found; the S3R authors were asked by email for read access on 2026-11-24 and the plan does not wait for a reply. DAPO-Math-17k is `BytedTsinghua-SIA/DAPO-Math-17k` on Hugging Face; a mirror's card tags it at 1M to 10M rows and a community processing script de-duplicates it by prompt, so the raw set must be de-duplicated before sampling prompts.

## 4. Debates

**Does reordering rollouts pay?** Seer says yes and claims near-oracle scheduling. ARC and TailSieve, measured later and independently, put realistic predictors at 1.03x to 1.08x and oracles at 1.17x to 1.28x, and ARC sees almost nothing online. The systems differ (cluster scale, fixed per-replica slots, dynamic sampling), so the results do not transfer one to one, but the weight of evidence says the scheduling lever is modest by itself. GRASS has to measure its own ceiling before building.

**Lossless or not.** S3R, Seer, EfficientRollout and FastGRPO keep the sampling distribution. RollPacker [@gao-2025-rollpacker] regroups long-tail prompts into dedicated rounds (tail batching), DARTS [@wang-2026-darts] shapes trajectories, ARC stops and parks groups, and TailSieve changes batch composition by length. The second family gets larger speedups (RollPacker 2.03x to 2.56x over veRL) by changing what a batch contains. GRASS stays in the first family, which limits its headline number and keeps the training signal untouched.

**Where drafts come from.** Sparse self-attention (SparseSpec, S3R, SparseSpec-L [@liu-2026-sparsespecl], SSR [@valluri-2026-ssr]), a quantized self-copy (EfficientRollout), sibling responses (Seer), a learned drafter updated online (FastGRPO [@zhang-2025-fastgrpo]), and idle capacity in the tail (BubbleSpec [@xu-2026-bubblespec], which reports that such bubbles average over a third of rollout time). For sparse self-speculation every draft token costs an engine iteration, so it cannot exceed one token per iteration in the fixed-cost-dominated tail. Model-free drafts can. This is our reading and it motivates the fallback to plain decoding.

**Fixed or adaptive draft length, and for which objective.** SpecDec++ [@huang-2024-specdecpp] gains 7.2% to 11.1% over fixed lengths. TurboSpec [@liu-2024-turbospec] picks the goodput-optimal length per request and finds the optimum falls as batch size rises. SparseSpec-L maximizes expected tokens per unit cost and gains little over the best fixed length (2.79x against 2.69x). FastGRPO sizes verification by concurrency. LAPS-SD [@li-2025-lapssd] schedules speculative requests to minimize average latency at batch size 1. All optimize throughput, latency or goodput. None optimizes the completion time of a synchronous batch.

## 5. Methods

- **Trace replay and oracle ceilings.** ARC, TailSieve and Seer all bound a policy by replaying recorded lengths with a clairvoyant predictor. GRASS adopts this for every lever.
- **Scheduling theory.** For preemptive makespan on m identical machines the lower bound is the larger of the longest job and total work divided by m, and a wrap-around construction attains it [@nieberg-2010-makespan]. Without preemption, list scheduling is within 2 - 1/m and longest-first within 4/3 - 1/(3m) [@graham-1969-bounds; @dellacroce-2018-lpt]. The attribution of the wrap-around rule to McNaughton (1959) and the optimality of longest-remaining-first with preemption are textbook statements that we did not verify against a primary source.
- **Speculative sampling.** Accept a draft token x with probability min(1, p(x)/q(x)) and resample from the residual on rejection; the output is distributed exactly as the target [@leviathan-2023-speculative; @chen-2023-speculative]. Drafter-invariant sampling by Gumbel coupling makes the output a function of the target and the shared randomness only, with acceptance at least (1 - D)/(1 + D) against 1 - D for the standard rule [@daliri-2024-coupling].
- **Latency model.** S3R models a speculative cycle as k draft steps plus one verify, with (2k+1)B/(k+1) query tokens and (ks+1)M/(k+1) KV reads per iteration. GRASS reuses this form with a fixed per-iteration term.
- **Metrics in the field.** Rollout time, end-to-end step time, tokens per second per GPU, mean accepted tokens per cycle, KV pages moved, and reward curves for fidelity.

## 6. Open access

All 22 research papers are on arXiv. Graham (1969) is behind the SIAM paywall and needs a library login. The lecture slides are freely available. Direct calls to the arXiv API, Semantic Scholar and usenix.org were blocked by this session's network policy, so metadata came from arXiv abstract pages and paper text from HTML or PDF page reads.

## 7. Gaps

1. No published system uses length predictions to set speculation depth according to whether a rollout is on the critical path. This is GRASS's main opening.
2. Within-group length correlation is not reported anywhere we read. Seer gives none; TailSieve reports prompt-level ranking stability across checkpoints, which is related but different. GRASS measures it in Phase 0.
3. The speculation break-even is published for Qwen3-8B only. Qwen3-1.7B on H200 has to be profiled.
4. S3R does not state the order of pending requests, and its code is not public. The author shared a reference implementation with the team on 2026-11-26 (submission order, siblings adjacent; see `knowledge/synthesis/s3r-reference-code.md`). An "S3R" baseline on the public engine is still a reimplementation.
5. In the parts of these papers we read, distribution preservation is argued from the sampling rule and shown with reward or accuracy curves. We did not find a token-level statistical test. This should be re-checked when the PDFs are ingested.
6. Nobody reports results for small batches such as 8 groups x 4 responses, where S3R's own break-even table suggests speculation may not pay.

## 8. Recommended reading order

1. S3R, including Appendices B, C, E and F (controller, latency model, acceptance by position, break-even table).
2. SparseSpec, sections on the unified scheduler and KV offloading, then the repository README.
3. Seer, sections on context-aware scheduling and the ablation.
4. ARC, the replay analysis of ordering ceilings.
5. TailSieve, the baselines table.
6. EfficientRollout, the toggle and the released stack.
7. TurboSpec and SparseSpec-L for draft-length rules.
8. Leviathan et al. and Chen et al. for the exactness argument; Daliri et al. for coupling.
9. RollPacker, BubbleSpec, FastGRPO, DARTS, LAPS-SD and the survey for positioning.

## 9. Follow-up searches

- Whether S3R's code or the `SparseSpec4RL` repository gains a verl integration.
- StreamRL, which TailSieve uses as a baseline name and which we did not read.
- Multi-draft speculative sampling, in case tail-phase width speculation becomes a stretch goal.
- A primary source for longest-remaining-first optimality with preemption (Pinedo's textbook) and for McNaughton (1959).
- Published length statistics for Qwen3-1.7B with thinking on DAPO-Math-17k.
- Time limits and per-user GPU limits of the Engaging partitions: answered by measurement on 2026-11-24 (6 hours and 2 GPUs on `mit_normal_gpu`, 48 hours and 4 GPUs on `mit_preemptable`, per account; plan section 6).

## 10. BibTeX overview

All 25 entries are in `output/bibtex/references.bib` under the keys below.

A: `he-2026-s3r`, `zhao-2025-sparsespec`, `qin-2025-seer`, `zhang-2026-arc`, `xu-2026-tailsieve`, `kim-2026-efficientrollout`, `liu-2026-sparsespecl`, `liu-2024-turbospec`.

B: `gao-2025-rollpacker`, `xu-2026-bubblespec`, `zhang-2025-fastgrpo`, `li-2025-lapssd`, `huang-2024-specdecpp`, `leviathan-2023-speculative`, `chen-2023-speculative`, `daliri-2024-coupling`, `yu-2025-dapo`, `shao-2024-deepseekmath`, `sheng-2024-hybridflow`, `wang-2026-darts`.

C: `gholipour-2026-survey`, `valluri-2026-ssr`, `graham-1969-bounds`, `dellacroce-2018-lpt`, `nieberg-2010-makespan`.

Author lists ending in "and others" were truncated in our metadata read and are completed at ingest. Venue notes (MLSys 2026, OSDI 2026, NSDI 2026, NeurIPS 2026, ICML 2026, IJCAI 2025, COLM 2025) are as reported by arXiv comments or venue listings found by search and should be confirmed before the final report.
