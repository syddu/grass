---
title: "GRASS: group-aware placement, scheduling and draft-length control for speculative GRPO rollouts on 1, 2 and 4 GPUs"
type: plan
created: 2026-11-24
updated: 2026-11-30
status: draft
author: mixed
design: "[[grass-design]]"
---

# GRASS: Research Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `research-superpowers:executing-research-plan` to run this plan task by task. Tasks use checkbox (`- [ ]`) syntax for TodoWrite integration.

> **Status: draft.** Reoriented on Mon Nov 30 around rollouts split over 1, 2 and 4 GPUs (Sydney's words are in the Deviations Log at the end). The hypotheses are frozen on Tue Dec 1 at 12:00 Eastern, before any evaluation trace exists, and only when Sydney confirms them; until then nothing here is pre-registered. Eight deviations from the proposal that came with the reorientation are listed in section 1 (decision 9) and still need Sydney's approval; the plan is written as if she approves them. The single-GPU design of Nov 24 to 29 is kept below where it still holds (arms, tests, the record of what was measured) and marked superseded where it does not. The plan rests on full reads of S3R, SparseSpec and Seer, on the S3R reference code and on the engine code (`knowledge/synthesis/engine-notes.md`, `knowledge/synthesis/s3r-reference-code.md`).

> **Paths.** Paths that start with `output/code/`, `output/data-analysis/`, `scripts/` or `docs/` are in the repository `syddu/grass`. Paths that start with `input/` or `knowledge/` are in Sydney's project workspace; the ones a reader needs (this plan, the design, the literature guide, the engine notes, the project description) are copied into the repository under `docs/context/`. The task board and exact commands for Sydney, Alice and Rebecca are in `docs/instructions.md`; this plan is background for it.

**Research Question:** When one synchronous GRPO rollout batch is served by a sparse self-speculative engine on 1, 2 or 4 GPUs, how much of the time until the last answer finishes can group-aware request placement, draft-length control that follows the number of running requests, and their combination remove without changing what is sampled, and how does that change with the number of GPUs?

**Hypothesis (pre-registered, immutable):** H1. On 20 frozen evaluation batches of 32 prompts x 8 answers (Qwen3-1.7B with thinking, DAPO-Math-17K, 8,192-token cap), split over N = 2 and N = 4 GPUs (L40S, one engine per GPU, at most 128 running requests and a KV pool of about 295K tokens per GPU), GRASS finishes the batch sooner than the S3R-style baseline. GRASS places whole prompts on GPUs, balanced longest first on each prompt's estimated length (`groups_est`: the mean answer length of the same prompt in a second, independent trace with other seeds and the same weights, standing for the prompt's answers in an earlier epoch; nothing from the replayed answers is used) and drafts fewer tokens in the range of running requests where that is faster (engine rule `12:4,4:6`: 4 draft tokens while 5 to 12 requests run, otherwise 6). The baseline deals the answers out round robin in submission order, as S3R's reference recipe does through verl's asynchronous agent loop, and drafts 6 tokens always. A batch's time on N GPUs is that of its slowest GPU. For each N separately, the mean over batches of the paired reduction `r_b = 1 - T_GRASS,b / T_base,b` is above 0. GRASS uses the same GPU memory as the baseline, its placement work takes at most 1% of the batch time, and it passes the losslessness check L1 (section 3). L1 only catches gross changes in what is generated; that GRASS is lossless rests on the engine's verification code being the same in every arm. The size of the reduction is reported with its interval at N = 1, 2 and 4 and is not tested against a threshold.

**Falsification Criteria:** H1 is rejected at a given N (2 or 4) if the 97.5% confidence interval of the mean of `r_b` over the 20 batches (paired t, 19 degrees of freedom; 97.5% because two values of N are tested, Bonferroni) includes 0 or lies below it, or if placement takes more than 1% of the batch time on average, or if L1 fails. H1 is supported in full only if it holds at both N = 2 and N = 4, and is reported per N in any case. The estimand is the mean of per-batch ratios, not the ratio of mean times. The report gives the mean, the interval and the lowest and highest batch. Secondary hypotheses H2 to H6 and their rejection rules are in section 2.

**Stop Criterion:** Fixed sample: 20 evaluation batches, each measured at N = 1, 2 and 4, no batch added or dropped after results are seen. An N-GPU measurement is N one-GPU replays of the N shares of the batch (section 3, "How N GPUs are measured"); every arm of one batch and one N runs inside one Slurm job on one GPU, so that every comparison is paired within a job. A run that fails with a cluster or hardware error is rerun once with the baseline arm of the same batch and N, and logged. Data collection ends on Thursday 2026-12-10 at 23:59 Eastern; what is unfinished then is reported as incomplete. If GPU time runs short, cut in this order: tier-2 arms, then N = 1 beyond the baseline and GRASS, then evaluation batches 10 to 19 at N = 2 (keeping N = 4); the H1 comparison at N = 4 is never cut below 20 batches. The poster (Dec 2) reports the profiling batches, measured, labelled exploratory; the evaluation batches are for the report.

**Method:** Recorded answer lengths from dense traces of real batches drive replays in the public SparseSpec engine (fork `syddu/SparseSpec`), where each arm does the same work: the engine generates and verifies its own tokens and stops each answer at its recorded length. A batch split over N GPUs is replayed share by share on one L40S, and the batch time is the slowest share, which is how independent rollout engines behind verl behave. Arms are selected by configuration from one pinned engine commit. A trace-driven simulator with costs measured on the same engine predicts every arm before it runs, and covers the arms the engine cannot run yet (the joint policy, within-GPU priority order, draft length switched off mid-run) and the 16K cap. A per-GPU profile of where the time goes (forward passes, scheduling and bookkeeping, time with the KV pool full, time idle waiting for the slowest GPU) explains the results. A verl training run is not scheduled; it is named as future work.

**Output target:** poster (PDF due on Canvas Wednesday 2026-12-02, 23:59), presentation (Thursday 2026-12-03), and article (course final report for MIT 6.5940, due Sunday 2026-12-13)

**Language:** en

---

## First GPU results on 1, 2 and 4 GPUs (Tue Dec 1, early morning)

Profiling batches 0 to 3, one run per arm, all arms of a (batch, N) in one job in shuffled order (8 jobs, Sydney's account, Nov 30 to Dec 1; results in `results/engine_timing/l40s-mg/`). Time is the slowest GPU's engine seconds. Change against A1 (round robin, draft length 6), mean over the 4 batches, + = faster; per-batch values in brackets for batches 0, 1, 2, 3:

| Arm | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| G-D, draft rule `12:4,4:6` on rr | +1.0% (+0.7, −1.2, +4.1, +0.4) | +0.1% (+0.8, +0.5, −1.4, +0.4) | +1.0% (+6.2, +0.2, −2.0, −0.4) |
| G-P, `groups_est` | | +0.5% (−0.6, +1.1, −0.2, +1.8) | −1.7% (−1.5, −1.8, −2.1, −1.2) |
| G-P*, `groups_bal` (oracle, not claimed) | | about 0 | +0.9% (+1.1, +2.9, −1.0, +0.6) |
| GRASS, `groups_est` + rule | | 0.0% (−1.5, +1.0, +0.2, +0.4) | −2.2% (−2.7, −1.9, −1.5, −2.6) |
| C, `contig` (verl synchronous split) | | −3.4% (+1.5, +0.4, −17.0, +1.5) | −12.2% (−0.7, −12.1, −16.1, −20.1) |

- **Why whole-prompt placement loses.** Per-GPU engine logs: `groups_est` balances tokens well (batch 0, N=4: 397k to 411k per GPU) but not acceptance. Acceptance is shared within a prompt, so the GPU that gets the low-acceptance prompts (batch 0: 0.758 against 0.783 to 0.812) needs about 20% more iterations for the same tokens and finishes last. Round robin gives every GPU 2 answers of each prompt at N=4, so it averages length and acceptance.
- **Ceiling for any static placement (offline, no GPU).** A per-GPU time model fitted on the 87 finished k=6 GPU runs (seconds = 0.00207 × sum of request cycles + 0.0382 × longest request's cycles − 33.6; r = 0.997, leave-one-batch-out median error 1.9%, picks the slowest GPU in 28 of 29 placements) predicts, mean over batches 0 to 3 at N=2 / N=4: oracle free placement on true iterations +1.0 / +0.4%, oracle whole groups on true iterations +0.9 / −0.3%, whole groups on estimated iterations (estimate-trace length ÷ per-prompt tokens per cycle from another replay) +0.6 / −0.1%. Round robin's slowest GPU is 1.4% (N=2) and 3.4% (N=4) above its mean GPU, which bounds every static placement. Per-prompt mean acceptance correlates 0.95 to 0.97 between independent replays of the same prompts.
- **Reading.** H1 as written (GRASS against A1) is likely rejected at N=4. The large, consistent effect is H2 (split prompts across GPUs against verl's contiguous split). G-D averages about +1% but varies from −2.0 to +6.2% per batch. Moving work off the slowest GPU near the end is the only placement-type lever above the static ceiling; it needs cross-engine migration and is future work. The headline for the freeze is Sydney's choice (asked Dec 1, 00:00 ET).

## Where the project stands (Mon Nov 30, evening)

- **Why the reorientation.** Every lever was measured or simulated on one GPU first. There, a rollout of 256 answers is held back by memory: the KV pool holds fewer answers than the 128 slots allow, and the lower bound needs 28.6K engine iterations for memory against 11.7K for the longest answer. Fewer than 16 requests run for only 1.7% of the time. Scheduling cannot reach 5% on one GPU (headroom table, 10 profiling batches), and putting the speculation cycles in step, which the simulator liked, was 2 to 3% slower on the GPU at full scale (Nov 26). Sydney decided on Nov 30 that 1 GPU is too trivial a setting and that the main comparison is 1 against 2 against 4 GPUs (Deviations Log).
- **What changes with several GPUs (simulator, measured costs, 10 profiling batches; `results/multigpu_r1.txt`, `results/placement_r1.txt`).** The batch time falls from 613 s on one GPU to 321 s on two and 177 s on four with round-robin placement. Each GPU runs fewer requests, so the tail where few requests run is a larger part of the time, and the GPUs wait for the slowest one. Keeping a prompt's 8 answers together on one GPU, as verl's synchronous rollout does, is 3.1% slower than round robin at 2 GPUs and 13.4% slower at 4 (batches from 1.3 to 26.1% slower), because siblings have similar lengths (intraclass correlation 0.83). Balancing whole prompts on their mean length gains 0.4% and 1.7% over round robin; balancing on every answer's true length, a ceiling, 1.0% and 2.7%. Choosing one draft length for the whole GPU from the number of running requests gains 1.4%, 3.8% and 6.2% at 1, 2 and 4 GPUs in the simulator, but most of that comes from requests falling into step after a switch, which the GPU did not confirm.
- **What the GPU says about draft length (L40S grid, Nov 30, `results/engine_timing/l40s-dla`, `-dlb`).** With 1 to 4 requests running, plain decoding is fastest; with 8, draft length 4; with 16 to 32, draft length 6. With 4 GPUs the tail with few requests is long, so the lever should matter more there. The engine fork now shortens the draft of a starting cycle by a rule on the number of running requests (fork commit e90ffc2, `serve/scheduler/draft_rule.py`, `GRASS_DRAFT_BY_ACTIVE`); switching speculation off mid-run would need a deeper change and is simulator-only.
- **Code ready for the GPU runs.** `grass/placement.py` (contig, rr, groups, groups_bal, prompt, true), replays of one share of a batch (`profile_engine.py --shards --shard --placement --draft-rule`), and the replay loop over shares, placements and arms (`slurm/engine_profile.sbatch`, `GRASS_SHARDS`, `GRASS_PLACEMENTS`). Unit tests pass. The branch is not merged to `main` yet.
- **Nothing measured with more than one share yet.** No evaluation trace exists.

## Record up to Nov 26 (single-GPU design)

- **Team.** Sydney, Alice and Rebecca each run experiments on their own Engaging account. Tasks and exact commands for Alice and Rebecca are in the repository's `docs/instructions.md`; results come back through git (section 7).
- **Code.** Repository `syddu/grass` (private) and the engine fork `syddu/SparseSpec` (public, branch `grass`). Written and tested off-cluster: schemas, prompt preparation, dense trace generation, plain-decoding timing and the cost-model fit, workload statistics, the iteration-level simulator, the policies for all arms A0 to A14 with the draft-length controller of A9 to A13 (`grass/draft_control.py`), the censored length predictors of A6 and A7, the headroom table (`headroom.py`, Task 8), and the engine timing run with its per-iteration log, log reduction and cost fit (Task 7).
- **Data.** Prompt sets frozen and committed (10 profiling and 20 evaluation batches of 32 prompts). All 10 profiling batches are traced (2,560 responses, 22.4M tokens).
- **First measurements, one L40S.** Plain decoding in stock vLLM fits the linear cost model with 0.7% held-out error (Task 7). Profiling batch 0 under the 8,192 cap: mean length 6,350 tokens, 35% of responses at the cap. Over all 10 profiling batches (Task 5, `results/workload.json`): mean length 6,435 tokens and 46.8% of responses at the 8,192 cap (17.4% at 16,384), intraclass correlation of log length 0.83 (95% interval 0.79 to 0.86), 74% of prompts with at least one response at the cap and 23% with all eight. The load bound exceeds the longest request in 10 of 10 batches in R1 (median factor 1.56) and in 5 of 5 in R2 (1.58), and in none in R3 (0.78).
- **First look at headroom (one batch, provisional costs; `knowledge/synthesis/first-headroom-look.md`, copied to `docs/context/`).** The simulated S3R-style baseline finishes batch 0 in 531 s against 1,126 s for plain decoding. Scheduling with clairvoyant lengths gains 2.2% over it, the realistic predictors nothing, and the best fixed draft length is flat around 6. The reason is structural: with a cost that is linear in tokens, order changes only the number of iterations and the KV transfers, not the attention work. If the 10-batch table and the engine's measured costs confirm this, gate G0 applies fallback F3. What would change it: a larger per-iteration overhead in the engine than in stock vLLM, the cost of KV transfers, and how verify cost scales with draft length, all measured in Task 7, which therefore comes first.
- **Engine.** Builds and runs on an L40S, plain decoding and sparse self-speculation, in 16-request smoke tests (Task 3). That needed a small patch to the FlashInfer fork and a memory share of 0.80, which gives a KV pool of 295K tokens, the R1 budget. The first 256-request replays with offload have run on an L40S (below); they are also the 256-request check due Sat Nov 28. The engine timing grid is assigned (`docs/instructions.md`, second round) and has not run yet. The H200 build and smoke tests pass, with the host store reduced to 0.5 GPU pools. Reading the source for the timing run turned up three things the simulator does not model yet (`knowledge/synthesis/engine-notes.md`): query tokens are padded to the sizes of captured CUDA graphs, a speculative cycle takes `k + 2` iterations with asynchronous scheduling, and offloaded KV lives in a pinned host store of fixed size, 1.5 GPU pools by default. The simulator now takes the engine's cost form and tracks the host store; its predictions for the replays are written down before they run (`knowledge/synthesis/first-headroom-look.md`).
- **Predictors, one batch.** At snapshots of equal progress the group-aware model ranks responses about as well as Seer's maximum of finished siblings and no better, with better-calibrated probabilities; no predictor has rank information before the first responses finish, after 1,024 tokens (Task 6, same note). The 10-batch scores decide.
- **First engine replays.** Profiling batch 0 at draft length 6 took 585 s and 33,041 iterations on an L40S; the simulator had predicted 526 to 566 s and 33,542 iterations. Plain decoding took 1,105 s (predicted 1,126 s). A verify step costs about one pass over the cache, so speculation pays on this card, by a factor of 1.9 in single runs. With the engine stopping by itself the two runs took 606 s and 1,123 s, and the lengths the engine generates match the recorded traces (mean 6,392 against 6,350 tokens), so replays with recorded lengths stand in for live rollouts. The engine timing code and the H200 engine build both work.
- **Where the time goes.** In the measured replay and in the simulator alike, the engine admits nothing while a request is paused, the last requests start late, and the last quarter of the run is those late starters in a pool that empties. That tail is what a scheduler can recover in R1, about 10% of the baseline's time at most.
- **Measured engine costs.** A cost model fitted on the four replays reproduces each within 0.2% (`results/engine_cost_l40s.json`): a verify step at draft length 6 costs 1.4 passes over the cache, KV transfers are negligible, and the fixed part of a forward pass is a third of the speculative run. How cost changes with draft length is not identified until the timing grid and the replays at other draft lengths exist.
- **Every arm on all 10 profiling batches.** With the measured costs and A1's controller as in the reference code (rerun Nov 26), the planned GRASS-J (A12) gains -0.5% over A1 in R1, -0.5% in R1-16K and 2.4% in R2; the best variant found (one waiting order for queued and paused requests, with draft control) 2.4%, 1.8% and 2.5%; the same with true lengths 4.3%, 4.4% and 3.2%. A1 is 9.3%, 7.3% and 7.3% above the lower bound, so premise P0 fails and a 5% gain is out of reach of scheduling in every regime; H1 was reworded accordingly (section 1). Group information does not help in any arm, shadow prices add nothing, and one draft length per batch does better than one per rollout (`knowledge/synthesis/first-headroom-look.md`).
- **Cycles in step.** Outside the plan's arm list: if all running requests share the phase of the speculation cycle, the simulator with the measured costs gains 5.0% in R1 and 6.7% in R3, because the wait iteration needs no forward pass and padding shrinks. SparseSpec argues and measures the opposite on its hardware, and three cost assumptions behind the number are unmeasured. The engine's default spreads requests over the phases even when they start together, and its own `naive` assignment leaves about 3 of 8 requests out of step, so the engine fork has `batch_policy="step"` (fork commit 547005c: new and restored requests in one phase; rules tested without a GPU). Predictions were written before the runs (`results/step_prediction_l40s.json`: 6 to 7.5% in synchronized batches, 5.4% in a replay with restored requests back in step). Measured on the L40S by Nov 26: in step is 4.4% and 5.5% faster than `greedy` at 16 and 64 requests with short contexts, but slower at R1 scale once both run at the same memory share (0.75) with every pass in a captured graph: 40.2 against 39.1 s in the grid at 128 requests (+3.0%) and 611.5 against 598.0 s in the replay of batch 0 (+2.3%), one run each. In step there are 12% fewer forward passes but 5% more forward time, so one verify pass over the whole batch costs more than the linear cost model says. The simulator's gains from cycles in step (5 to 7% in every workload shape) are therefore not expected engine gains. Ordering by predicted length gains nothing with any realistic predictor (same note).
- **S3R reference implementation.** Received from the author on Nov 26 and read, not run (`knowledge/synthesis/s3r-reference-code.md`). It confirms how the plan reads S3R's scheduler (controller constants, smallest-KV pause, last-paused-first restore, no admission while anything is paused, siblings submitted adjacent) and fixes one open choice: the concurrency limit starts each rollout at its upper end. Its backoff condition is narrower than the paper's (section 3); in the simulator neither difference moves the baseline by more than 0.4%. It contains no group-aware admission, no length prediction and no draft-length control. The authors' own ablation puts the controller's gain over a fixed limit at 5.8% in throughput.
- **Gate G0 decides what the project claims.** The evidence so far supports fallback F3: the measured decomposition, the lower bound, why group information and ordering gain little, and the small gains of one waiting order and per-batch draft length. Cycles in step as the main intervention is not supported at R1 scale.
- **Not started.** The scheduling changes in the engine (Task 9 onward).

## How this plan answers the gaps in the proposal

| Gap | Where it is answered |
|---|---|
| 1. Why longest-predicted-first would beat S3R, and which bottleneck | Design, "Gap 1": the critical path under a concurrency limit. Tested by premise check P0 (Task 8), H1 and H2. |
| 2. 8 x 4 is too small for tail effects | Regimes R1 and R3 in the engine, R2 and the 16K cap in the simulator (section 3); H5 predicts what happens at 8 x 4. |
| 3. Joint optimization is vague | Design, "Gap 4 and Gap 3": shadow-priced draft length with a stated search space and algorithm. Arms A11 to A13, Task 16, H4. |
| 4. Per-request draft lengths in batched verification | Design, same section: no padding in a flat-batched engine, to be confirmed in code (Task 3). A9 against A10 decides; fallback F4. |
| 5. Seer already predicts group length | Design, "Gap 5": comparison table. Seer-style arm A5 and clairvoyant arms A8, A13; H3. |
| 6. Losslessness needs a concrete test | Tests T1 to T3 in section 3 (Task 18). T1 and T2 are part of H1. |
| 7. Overhead target, KV restore, timeline, fallbacks | Overhead metric and 1% target in section 3; restore against re-prefill measured in Task 7; milestones in section 4; fallbacks in section 5; work allocation in section 7. |

## 1. Decisions

| # | Question | Status on 2026-11-24 |
|---|---|---|
| 1 | Presentation slot | **Answered: Thursday Dec 3.** The timeline is rebuilt around it (section 4). |
| 2 | Starting code | **Answered: the public SparseSpec engine with an S3R-style baseline; `harrisonxliang/SparseSpec4RL` is not the team's.** On Nov 26 the S3R author sent Sydney a reference implementation (anonymized repository `S3R-7666`, there titled SpecTide: a verl fork with a newer SparseSpec engine under `3rdparty/SparseSpec`), with the remark that it differs a little from how the paper's experiments were run. Its admission controller and recipe settings now define A1 (section 3, "What S3R specifies"); the experiments stay on the public engine fork, and running the reference code itself is row F9 in section 5. Sydney decided the same day that its files may be reused, with the authors cited in the report; an unmodified copy is the branch `s3r-reference` of the private repository `syddu/grass` (commit e3c349b). What was read is in `knowledge/synthesis/s3r-reference-code.md`. |
| 3 | Compute | **Answered: standard Engaging access.** Facts and consequences in section 6. |
| 4 | Configuration | **Delegated to this plan.** Main regime: 32 prompts x 8 responses on one L40S with at most 128 active requests. Reasons in section 3. |
| 5 | Evidence | **Accepted: engine-level replay is primary**, pending Sydney's read of how a verl run differs (section 3, "Replay and verl"). |
| 6 | Who does what | **Answered: all three run experiments, each on their own Engaging account** (Sydney, 2026-11-24). Code is written in one repository in three worktrees; Alice and Rebecca work from exact command lists in the repository's `docs/instructions.md` (section 7). Whether they also take over worktrees is decided at gate G0. |
| 7 | Form of H1 | **Answered twice.** Sydney first kept the 5% threshold (2026-11-24, afternoon), then replaced it the same evening with "a speedup with minimal tradeoffs in extra compute and memory", after the headroom table on the profiling batches showed that scheduling cannot reach 5% in any regime. The change was made before the freeze and before any evaluation trace existed; the report says so. The wording is precise about pairing (same job, mean of per-batch ratios), and H1b tests against a stronger simple baseline. The freeze is set for Tue Dec 1, 12:00, after gate G0 has fixed which variant A12 is; the plan stays `draft` until Sydney confirms then. |

| 8 | Number of GPUs | **Answered: 1, 2 and 4 GPUs, with 2 and 4 the settings that matter and 1 the reference** (Sydney, 2026-11-30). Simulate and run only what Engaging can give: each account has 2 GPUs on `mit_normal_gpu` (6 hours) and 4 on `mit_preemptable` (48 hours, can be stopped). Because the GPUs of one rollout do not talk to each other, N GPUs are measured as N one-GPU replays (section 3), so no job needs more than one GPU. 8 GPUs appear in the simulator only. Placement of requests on GPUs is a lever of its own. |
| 9 | Deviations from the proposal that come with decision 8 | **Proposed on 2026-11-30, waiting for Sydney's approval; this plan assumes approval.** (1) Group-aware scheduling also decides which GPU each answer goes to; ordering within a GPU stays. (2) The main batch is 32 x 8, not 8 x 4; 8 x 4 stays as a secondary point. (3) Rollout time is measured, not training-step time, by replaying real batches with recorded lengths. (4) The 16K cap and other concurrency limits are simulated only. (5) On the GPU the draft length can only be shortened mid-run, not switched off; the full version runs in the simulator. (6) The joint method runs in the simulator for the poster; on the GPU, "both" runs before the poster, joint only for the report if time allows. (7) Within-GPU priority order runs in the simulator for the poster; it needs a new admission hook in the engine. (8) A lighter losslessness check (L1, section 3) replaces tests T1 and T2. Everything else in the proposal stays: group-aware scheduling, adaptive draft length, both independently and joint, the S3R baseline, with and without group information, dense decoding, a tuned fixed draft length, and the 8,192 cap. |

Still needed from Sydney: approval of decision 9, and on Tue Dec 1 confirmation that the hypotheses and falsification criteria can be frozen as they then stand.

## 2. Secondary hypotheses (pre-registered together with H1)

Each is tested at the 5% level (two-sided paired t over the 20 evaluation batches, 19 degrees of freedom) without multiplicity correction and is labelled secondary in the report. Arms and the settings N are defined in section 3. Everything not listed here is exploratory.

| ID | Statement | Rejected if |
|---|---|---|
| H2, keep groups apart | At N = 4, round-robin placement (the baseline) is faster than keeping each prompt's answers together in contiguous chunks (`contig`, verl's synchronous rollout), both with draft length 6: mean `1 - T_base / T_contig` above 0. Simulated: 13.4%. | The 95% interval of the mean includes 0 or lies below it. |
| H3, placement alone | At N = 4, `groups_bal` placement with draft length 6 (arm G-P) is faster than the baseline. Simulated: 1.7%. | The interval of the mean of `1 - T_G-P / T_base` includes 0 or lies below it. |
| H4, draft rule alone | At N = 4, the baseline placement with the draft rule (arm G-D) is faster than the baseline. | The interval of the mean of `1 - T_G-D / T_base` includes 0 or lies below it. |
| H5, more GPUs, more gain | The gain of GRASS over the baseline grows with N: mean `r_b` at N = 4 above mean `r_b` at N = 2, and at N = 2 above N = 1. | The paired difference of `r_b` between N = 4 and N = 2 has an interval that includes 0 or lies below it, or the same for N = 2 against N = 1. |
| H6, model validity | The simulator, with the costs measured before the freeze and its predictions written into `results/predictions_eval.json` before the first evaluation run, predicts the mean batch time of every GPU-measured arm at every N within 10%, and gets the sign right for every pair of arms whose measured means differ by more than 3%. | Any arm is off by more than 10%, or any such sign is wrong. |

Two questions from the proposal are answered in the simulator only and reported as simulated, with no test: whether the joint policy (arm G-J) beats "both independently" (GRASS), and whether group information helps within one GPU (arms A5 to A7 of the single-GPU design, at N = 1, 2 and 4). The prediction for joint against both is a difference below 1%, because across GPUs compute saved on one GPU cannot be spent on another.

What the report can claim under each outcome:

| Outcome | Claim |
|---|---|
| H1 holds at N = 2 and 4 | GRASS shortens multi-GPU speculative rollouts by a stated percentage, at no memory cost and negligible scheduling cost, without changing what is sampled; the per-GPU profile and the simulator explain where the time comes from and why it grows with N. |
| H1 holds at 4 only | As above for 4 GPUs; at 2 GPUs the gain is within noise, and the report says how large it could be at most. |
| H1 fails | No measurable gain over S3R's own placement at this scale. The report still gives the measured cost of keeping groups together (H2), the ceilings from the simulator, the per-GPU profile, and the settings where each lever does or does not pay. |

## 3. Definitions

### Settings and arms (from Nov 30)

**Settings.** The same 20 evaluation batches of 32 prompts x 8 answers (256 requests) at N = 1, 2 and 4 L40S GPUs, one engine per GPU, each with R1's limits: at most 128 running requests, memory share 0.80 (KV pool about 295K tokens), host store for paused KV as in R1, 8,192-token cap. The batch is fixed and the number of GPUs grows, as when a training run is given more GPUs for the same batch; per GPU that is 256, 128 and 64 requests. N = 8 and the same load per GPU at every N (512 requests over 2 GPUs, 1,024 over 4) are simulator-only sensitivity points. 8 x 4 (R3) stays a secondary point: measured at N = 1 on profiling batches (Nov 30) and simulated otherwise.

**How N GPUs are measured.** In verl, a rollout batch is split over independent engine replicas that do not exchange anything while they generate, and the training step waits for the last one. So a batch at N GPUs is replayed as its N shares, one after the other on one GPU of one job, and its time is `T = max over shares of the share's completion time`. The idle time of the other GPUs, `T - T_share`, is reported as time lost to imbalance. Placement is computed before the replay from the batch's recorded lengths and prompt lengths (`output/code/grass/placement.py`). What this leaves out, and the report says so: weight synchronization and anything else outside generation, and contention between replicas on one node (none for separate GPUs).

**Arms measured on the GPU.** All use S3R's admission controller and pause and restore rules as in the reference code (A1 of the single-GPU design), the engine's `greedy` phase assignment, sparse budget 5% with a 192-token minimum, and one pinned engine commit.

| ID | Name | Placement over GPUs | Draft length | N | Tier |
|---|---|---|---|---|---|
| A1 | S3R-style baseline | `rr`: answers dealt out round robin in submission order, siblings spread (verl's asynchronous agent loop, as in S3R's reference recipe) | 6, always | 1, 2, 4 | 1 |
| C | verl synchronous split | `contig`: contiguous chunks in submission order, a prompt's 8 answers together (verl's `DataProto.chunk`) | 6 | 2, 4 | 1 |
| G-P | group-aware placement only | `groups_est`: whole prompts, balanced longest first on the prompt's mean length in an independent trace | 6 | 2, 4 | 1 |
| G-P* | placement with an ideal estimate (ceiling, not claimed) | `groups_bal`: as G-P, on the mean length of the replayed answers themselves | 6 and the rule | 2, 4 | 1 |
| G-D | draft rule only | `rr` | rule `12:4,4:6`: a starting cycle drafts 4 tokens while 5 to 12 requests run, otherwise 6 | 1, 2, 4 | 1 |
| GRASS | both, chosen independently | `groups_est` | rule `12:4,4:6` | 2, 4 (at N = 1 it is G-D) | 1 |
| A2 | tuned fixed draft length | `rr` | the better of 4 and 6 at N = 4 on profiling batches 1 to 3 (Task M2), fixed before the freeze | 2, 4 | 2 |
| A0 | dense decoding | `rr` | none | 1 | 2 |

Tier 1 runs on all 20 evaluation batches; tier 2 on evaluation batches 0 to 9 (A2) and 0 to 4 (A0), with A1 rerun in the same job for pairing.

Why these definitions:

- The baseline's placement. S3R's reference recipe runs the rollout through verl's asynchronous agent loop, where each worker sends requests to the server it has sent the fewest to, a count that only grows; with siblings submitted adjacent, that deals them out round robin. verl's synchronous rollout instead splits the batch into contiguous chunks, which keeps groups together. A1 follows S3R; C is reported because it is verl's default and because the difference between them is a group effect (H2).
- The estimate in `groups_est`. In training, the same prompt comes back every epoch, and its earlier answers give an estimate of how long its answers run. GRASS uses the mean answer length of the prompt in a second trace of the same batch, generated with other seeds (`gen_traces.py --seed-offset 1`) and the same weights, so it uses nothing from the answers being replayed. This is still optimistic: between real epochs the policy changes and lengths drift; the report says so. With an intraclass correlation of 0.83, two independent means of 8 answers should correlate at about 0.97. `groups_bal` on the replayed answers' own mean (G-P*) is a ceiling, run next to it on the GPU and not claimed; the simulator also runs a poorer estimate (the mean of 2 random answers of 8). Prior art, cited in the report and not claimed as new: TailSieve's "Group LPT" baseline places whole groups longest first on historical mean length (1.00x to 1.23x over atomic uniform routing, its Table 1), RhymeRL balances workers on a prompt's previous-epoch median length, and AM-Thinking-v1 spreads a prompt's samples over instances; the report's contribution for placement is the measurement in a sparse self-speculative engine at 1, 2 and 4 GPUs.
- The draft rule was fixed on Nov 30 from the L40S grid at 1 to 32 synchronized requests, before any multi-GPU replay (engine seconds, single runs): at 1 request plain 52.8, k=2 60.9, k=4 60.4, k=6 53.0; at 4 requests plain 72.2, k=2 89.0, k=4 81.4, k=6 77.3; at 8 requests k=2 98.6, k=4 92.2, k=6 97.6; at 16 requests k=4 112.2, k=6 109.0. Plain decoding would be best at 1 to 4 requests, but the engine cannot switch speculation off mid-run, and among draft lengths 2 to 6 the best is 6 at 1 to 4 requests, 4 at 8 and 6 from 16. A first version of the rule (`12:4,4:2`, same day) drafted 2 tokens at 4 or fewer, which the grid shows is the slowest choice there; it was corrected before any run used it. Because only the band of 5 to 12 running requests changes, the expected gain is small; the rule changes the draft length of a cycle when it starts and never touches verification (fork commit e90ffc2).

**Arms in the simulator only** (same costs, same batches, N = 1, 2, 4 and 8): every GPU arm above, as predictions written before the GPU runs (H6); G-J, the joint policy: placement and the draft length of each GPU chosen together, by predicting each GPU's finish time under its own draft lengths and moving whole prompts from GPUs predicted to finish late to GPUs predicted to finish early; G-S, within-GPU priority order (the single-GPU GRASS-S, A7, with and without sibling features, A6) on top of GRASS; draft length switched off per request (A10's controller); and `groups_bal` on the noisy estimate, `prompt` and `true` placement (ceiling).

**What is measured and what is simulated.** Every number on the poster and in the report is labelled measured (L40S replay), simulated (simulator with measured costs) or estimated. Measured: A0, A1, A2, C, G-P, G-P*, G-D, GRASS, at the N given above. Simulated: G-J, G-S, A5 to A7, A10, N = 8, equal load per GPU, the 16K cap, the noisy placement estimate and the ceilings.

### Where the time goes (profiling of bottlenecks)

Every replay writes the engine's per-iteration log, reduced to windows of 64 iterations (`grass/engine_log.py`): running and paused requests, KV pool use, forward-pass time and the time outside it. From these, `analysis/profile_breakdown.py` (Task M4) splits each GPU's time into: forward passes; scheduling and bookkeeping outside the forward pass (including GRASS's own work); iterations with the KV pool full and requests paused or waiting (memory-bound); iterations with fewer than 16 requests running (the tail); and, at N > 1, idle time waiting for the slowest GPU. It is reported per arm and per N, averaged over batches, next to the simulator's split. Three figures come from these window logs (Sydney, Nov 30: a per-GPU time breakdown and a view of what runs on each GPU with its time and memory are enough; no kernel profiler): (1) a per-GPU timeline for one batch at N = 4, A1 against GRASS, each GPU's bar coloured by phase: KV pool full, normal, fewer than 16 running, idle waiting for the slowest GPU; (2) running requests and KV pool occupancy (share of the pool) over time per GPU, at N = 1 and N = 4; (3) stacked bars per N and arm: forward passes, bookkeeping, idle waiting for the slowest GPU. Memory is shown as KV pool occupancy, because the GPU memory each engine holds is fixed by the memory share. The logs already have what the figures need per window of 64 iterations: end time (`t_end_last`), running requests (`active_mean`), KV pool use (`kv_full_mean`, `offloaded_mean`, `gpu_free_min`) and forward and bookkeeping time (`s_forward`, `s_admit`, `s_prepare`, `s_update`, `s_tail`).

### Losslessness check L1 (part of H1)

Placement changes only which GPU serves an answer; the draft rule changes only how many tokens a cycle drafts, and verification by the engine's rejection sampling is the same code in every arm. L1 checks that nothing else changes. On profiling batches 0 and 1 at N = 1, A1 and GRASS run with natural lengths (the engine stops at end of sequence). L1 passes if the two answer-length distributions are not different at the 1% level (two-sample Kolmogorov-Smirnov over 512 answers per arm) and the mean answer length differs by less than 5%. Accepted tokens per drafted token are reported for both arms as a description; they differ by construction, because GRASS drafts fewer tokens when few requests run. It replaces T1 and T2 of the single-GPU design (decision 9, item 8). Its power is coarse: it detects a shift of about 10% in mean length, not a subtle bias in the sampler.

### Statistics (from Nov 30)

For each batch b, setting N and arm, `T_arm,b,N` is the slowest share, and `r_b = 1 - T_arm,b,N / T_A1,b,N`. Report mean, standard deviation, the paired t interval (97.5% for H1, 95% for H2 to H5) and a 10,000-sample bootstrap interval. All arms of one batch and one N run in one job on one GPU, in an order shuffled with a seed fixed by batch and N (seed `1000 x batch + N`, `slurm/engine_profile.sbatch`), after the job's shakedown runs, so that drift within a job (warm-up, temperature, node load) does not favour one arm; a tier-2 job reruns A1. The run-to-run spread of one share is taken from the repeated replays of profiling batch 0 already on disk and reported; because a batch's time is a maximum over shares, noise lengthens every arm's time a little, equally in expectation. Every evaluation run uses the engine commit pinned in the repository at the freeze; a change after that voids the affected runs, which are rerun and logged. No outlier is removed.

### Single-GPU design (Nov 24 to 29; superseded where it conflicts with the above)

The regimes, arms, evaluation modes, metrics, tests T1 to T3 and statistics below were written for one GPU. Arm IDs A0 to A14 keep their meaning in the simulator; the evaluation is the one defined above.


### Regimes

| ID | Batch | Card and limit | Token cap | Where | Batches |
|---|---|---|---|---|---|
| R1, main | 32 x 8 = 256 requests | one L40S (44 GB); at most 128 active; KV budget about 300K tokens, so memory binds | 8,192 | engine and simulator | 20 |
| R3, proposal scale | 8 x 4 = 32 requests: first 8 prompts and first 4 responses of each R1 batch | one L40S; nothing binds | 8,192 | engine and simulator | 20 |
| R2, large KV | 64 x 8 = 512 requests (two R1 batches merged) | H200-class budget of about 1M KV tokens; at most 256 active | 8,192 | simulator only | 10 |
| R1-16K | as R1 | as R1 | 16,384 | simulator only | 10 |

Why R1 is on an L40S at half of S3R's per-replica load:

- Availability. Standard Engaging access gives each person 2 GPUs for 6 hours on `mit_normal_gpu`. The ORCD documentation says H200 jobs can wait a few hours and L40S cards are much more readily available, and it asks users to reserve H200s for jobs that need the memory. With a presentation on Dec 3, the main results cannot sit behind the H200 queue.
- Same ratios as S3R. One S3R replica holds 512 requests (2,048 per step over 4 replicas of 2 GPUs each; the reference implementation's recipe confirms the numbers, and its request routing deals a prompt's 8 siblings out over the replicas) against at most 256 decoding slots with a 16K cap, and its KV memory is roughly 0.3 of the worst-case demand of 256 full-length requests (our estimate from two 80 GB cards). R1 holds 256 requests against 128 slots with an 8K cap, and 300K KV tokens against a worst case of 128 x 8,192 = 1.05M, which is 0.29. Queueing pressure and memory pressure match; absolute KV volume is about a quarter.
- Speed of iteration. The simulator with the measured plain-decoding cost model puts a dense run of profiling batch 0 in R1 at about 19 minutes (24,700 iterations, because the 300K-token KV budget, not the 128 slots, limits how many requests are active). Speculative arms should be faster; S3R reports 1.62x. At 12 to 19 minutes per run, one job runs a warm-up and the 8 tier-1 arms of a batch in 2 to 3 hours, inside the 6-hour limit. If the noise pilot calls for double runs, tier 1 is split over two jobs per batch, each with its own A1, as tier 2 already is.

R2 and R1-16K are simulator-only: the schedule to Dec 13 has no room for a second engine regime. R2 matches S3R's slot count and absolute KV volume but not its memory pressure (1M tokens against a worst case of 256 x 8,192 = 2.1M is 0.48, not 0.3), so it is a sensitivity point, not a replica of S3R. The simulator's claims for these two regimes rest on H2 holding in R1 and are labelled simulated. If the engine runs on an H200 (Task 3) and one is free after the paired wave, A0, A1 and A12 are run in R2 as an unplanned extra and reported as exploratory.

The 8,192 cap is primary as in the proposal. Dense traces are generated once at 16,384 and truncated for the 8K workload.

### Arms

| ID | Name | Admission | Pause victim | Draft length | Predictor | Tier |
|---|---|---|---|---|---|---|
| A0 | Dense | group order | smallest KV | none | none | 1 |
| A1 | S3R-style | group order | smallest KV | fixed 6 | none | 1 |
| A2 | Tuned fixed k | group order | smallest KV | best fixed value from {2, 4, 6, 8, 10} on profiling batches | none | 1 |
| A3 | Random order | random | smallest KV | fixed 6 | none | 2 |
| A4 | Stratified only | group-interleaved, then first come | smallest KV | fixed 6 | none | 2 |
| A5 | GRASS-S with Seer's estimator | stratified, then longest predicted remaining first | most slack per GB | fixed 6 | maximum of finished siblings, initialized to the cap | 2 |
| A6 | GRASS-S, group-blind | same | same | fixed 6 | censored model without sibling features | 2 |
| A7 | GRASS-S | same | same | fixed 6 | censored group-aware model | 1 |
| A8 | GRASS-S, clairvoyant | same | same | fixed 6 | true lengths from the trace | 2 |
| A9 | GRASS-B | group order | smallest KV | one value for the whole batch from {0, 2, 4, 6, 8, 10}, throughput weights | none | 2 |
| A10 | GRASS-D | group order | smallest KV | per rollout, weights 1/B | none | 1 |
| A11 | GRASS-I | as A7 | as A7 | as A10 | group-aware | 2 |
| A12 | GRASS-J | as A7, priority in iterations | as A7 | per rollout, shadow-price weights | group-aware | 1 |
| A13 | GRASS-J, clairvoyant | as A12 | as A12 | as A12 | true lengths | 1 |
| A14 | Strong simple baseline | group-interleaved, then group order | smallest KV | as A2 | none | 1 |

Tier 1 (A0, A1, A2, A7, A10, A12, A13, A14) runs on all 20 R1 batches. Tier 2 (A3, A4, A5, A6, A8, A9, A11) runs on the first 10, with A1 rerun in the same job for pairing. In R3: A0, A1, A2, A7, A10, A12.

Rules that keep the baseline fair:

- Submission order. "Group order" is the order a GRPO trainer submits a batch: prompt by prompt, the 8 siblings of a prompt adjacent, admitted first come, first served. Task 2 checks this against S3R's text and Task 3 against the engine; if S3R states a different order, A1 follows S3R and the difference is logged. A3 (random) and A4 (interleaved) show how much plain reordering is worth, and A14 puts the best plain reordering together with the best fixed draft length, so H1b tests whether prediction and adaptation add anything beyond that.
- One admission path. In the final evaluation every arm, baseline included, is admitted by the same engine hook, which orders the engine's waiting queue once per iteration with a key from `policies.py` (arrival index for group order). The AIMD controller sets how many requests may run; the hook only chooses which. Nothing depends on network timing, so runs are repeatable. The client-side controller of Task 10 is used only for the Dec 3 preview and for fallback F1.
- Equal tuning. A1's free constants (the AIMD limit range and step, halved from S3R's published 160 to 256 and 5 for the half-size batch) and each GRASS arm's constants are tuned on the same 5 profiling batches with the same budget of 8 configurations per arm, and all are fixed at the code freeze. A1 is also run once with S3R's constants scaled exactly by one half, and the better of the two is used.
- What "fixed 6" means. SparseSpec assigns a new request's first draft length to balance its phase buckets. A1 keeps whatever the engine does by default with the draft length set to 6, which is S3R's configuration as we read it; Task 3 records the exact behaviour in `engine-notes.md`.
- One code version. All arms are selected by a configuration file from one tagged commit (`eval-v1`, Tue Dec 8, 12:00). No evaluation batch is run before that tag exists.

Which variant A12 is: per-rollout draft length if, at gate G0, the simulator shows at least 2% further gain over the per-batch choice and Task 3 found that a single request can run with draft length 0 inside a speculative batch; otherwise the per-batch choice (A9's controller with A12's weights). This is written into `g0-decision.md` on Nov 30 and is part of what is frozen on Dec 1. Gate G1 cannot change it.

All arms keep S3R's AIMD concurrency controller, sparse budget 5% with a 192-token minimum, CPU offload for paused requests, and restore before admit.

What S3R specifies and what is our choice (from the full read of the paper, version 2, and of the engine code):

- Specified by S3R, and the same in the reference implementation (`serve/scheduler/dynamic_admission.py` and the main recipe `recipe/SSRL/hybrid/1B_exp`): the AIMD constants (limit 160 to 256, step 5, factor 0.7, utilization band 0.8 to 0.95, and a threshold of 3 on the number of paused requests, compared strictly, so it takes at least 4 paused); the branches are checked in order, low utilization first, so the limit can grow while requests are waiting; lowering the limit never evicts; the pause victim is the smallest-KV eligible request; restore comes before admit; draft length 6 is fixed and speculation is never switched off.
- Not in the paper, taken from the reference implementation: the limit starts every rollout at the upper end of its range (the configured cap) and is reset for each rollout; it is updated once per engine iteration and bounds restores and admissions alike; utilization is the KV tokens held by running requests over the pool's capacity; a trainer step's requests arrive with the siblings of a prompt adjacent (`repeat(interleave=True)`) and wait in one pending list; pending requests are admitted in list order, one per iteration, and only while nothing is paused; the most recently paused request is restored first; new requests get their phase from the engine's `greedy` assignment. The public engine's admission, pause and restore code is the same; it only lacks the controller.
- Where the paper and the reference code disagree: the paper's rule (its Eq. 18) backs off when utilization is high or more than 3 requests are paused; the code backs off only when both hold. A1 uses whichever of the two finishes the profiling batches sooner, as one of its 8 tuning configurations, and the report names it. In the simulator (R1, 10 profiling batches, measured costs, 2026-11-26) the code's rule makes A1 0.3% faster than the paper's, no controller at all 0.4% faster, and the starting value changes nothing; the gain of one waiting order (F2) over A1 goes from 2.0% to 1.7% and with true lengths from 3.75% to 3.55%.
- Our choice: the halved range for R1 (the limit starts at 128).
- Where R1 differs from the reference recipe, stated in the report: one L40S against two H100s with tensor parallelism 2 per replica; the 8,192 cap against 16,384; memory share 0.80 against 0.85; 256 requests in one engine with all 8 siblings of a prompt against 512 per replica with about 2 of 8 (four replicas behind verl's least-requests balancer, as read from the code; the reference's own two-GPU example is one replica and holds all 8); and the public engine at the fork's commit against the newer engine in the reference (lazily captured CUDA graphs up to 2.5 times the batch limit, a 512K verify buffer, a fused sampler).
- The engine has one global draft length and delays verification by one iteration, so a verifying request needs k + 2 iterations per cycle, not k + 1. The cost model and the simulator use the engine's count.

### Evaluation modes

| Mode | How | Valid for | Used for |
|---|---|---|---|
| Length-forced replay | Each request is submitted with end-of-sequence ignored and `max_tokens` set to its recorded length, so every arm generates the same lengths. No engine change. The run samples its own tokens, and whatever it writes after its own natural stop is not model-typical text, so speculation acceptance would be biased. | Admission order and pausing in dense mode only | Dec 3 preview; fallback F6 for dense scheduling comparisons |
| Token-forced replay | The engine does all real work but commits the recorded token at every position; a draft position counts as accepted with probability `min(1, q(x)/p(x))` for the recorded token x, with seeded coins. | All arms, including draft-length control | Final results (Task 13 onward) |
| Free-running | The real sampler, nothing forced. | Losslessness tests and validity checks | T2, T3, replay validity |

vLLM 0.12.0 lists `max_tokens`, `min_tokens`, `ignore_eos` and `seed` among its sampling parameters (member list read on 2026-11-24). The cluster runs vLLM 0.11.2 (Engaging's glibc 2.28 cannot install the 0.12.0 wheel); its source has the same four parameters, gives each of the `n` samples of a request the seed `seed + index`, and keeps a request's random generator across preemption (read in the 0.11.2 source package on 2026-11-24). The engine has no such parameters: a request stops at end-of-sequence or at its `desired_output_length` (see `knowledge/synthesis/engine-notes.md`).

### Replay and verl

verl is the training framework that S3R, EfficientRollout and the proposal build on. One verl GRPO step loads the current policy into the rollout engine, generates all responses, scores them, and updates the policy. Engine-level replay isolates the generation part with fixed weights and recorded outputs. What a verl run adds: the policy changes every step, so lengths and acceptance drift; step time includes scoring and the update (in S3R's 1.7B runs the rollout falls from 10.5 to 6.5 minutes and the whole step from 13.9 to 9.9, so a 1.62x faster rollout is a 1.39x faster step); and reward curves show that training is not hurt. What it costs: the SparseSpec engine has to run inside verl as a rollout backend, which the reference implementation provides (`verl/workers/rollout/sparsespec_rollout`) but which is not installed on Engaging, needs two GPUs per replica as configured, and comes with an install sequence its README calls unverified on a fresh machine; training needs its own GPU memory; and arms cannot be compared on identical batches because their policies diverge. Replay therefore answers "how much faster is the rollout on the same work", and verl answers "does that survive in a training loop". The plan uses replay as primary evidence and keeps 5 to 10 verl steps as a stretch after Dec 3, now with the reference implementation's recipe (`recipe/SSRL`) instead of an integration of our own.

### Metrics

- Primary: batch completion time, the wall time from submitting a batch to a warm engine until its last response finishes.
- Mechanism: engine iterations per batch; mean iteration time; iterations that the last-finishing 5% of requests spent queued or paused; share of tokens produced in plain decoding; share of speculative cycles whose measured cost per token exceeded the model's plain-decoding cost.
- Speculation: mean tokens per cycle; acceptance by draft position.
- Memory: KV pages moved per 1K generated tokens; offload episodes; re-offload rate.
- Overhead: scheduler time as a share of wall time (target at most 1%); 99th percentile decision time (target at most 1 ms).
- Predictor: Spearman correlation between predicted and true remaining length at 10%, 25% and 50% of the rollout; cap-hit AUC.
- Headroom closed: `(T_A1 - T_arm) / (T_A1 - T_A13)`.

### Losslessness tests

These definitions are part of the pre-registration, because H1 depends on T1 and T2.

| Test | Data | Pass criterion |
|---|---|---|
| T1, verifier and KV integrity | Every token-forced replay run. For each committed token, the absolute difference between the log-probability the verifier computes and the one stored in the dense trace. The reference is the S3R-style baseline A1, which uses the same sparse-draft and full-verify kernels as GRASS; dense decoding A0 is reported for context only, because its kernels and batch shapes differ | For every GRASS arm on the same batches: the 99th percentile of the difference is at most 1.5 times A1's, the rate of differences above 0.5 nats is not above A1's by more than 1e-5 per token, and no single request has a mean difference above 10 times A1's per-request median (a request whose KV was corrupted by a pause or restore shows up this way). Before the freeze the factor 1.5 is checked by comparing A3 (random order) against A1 on 3 profiling batches; if A3 itself exceeds it, the factor is raised to A3's ratio plus 20% and that number is frozen. T1 cannot see sampler errors, because the tokens are forced; that is T2's job |
| T2, sampler exactness | Free-running A12 with the real sampler on evaluation batches 1 to 4 (at least 2M committed tokens; counts reported separately for draft-accepted, resampled and plain-decoded tokens). Two statistics over committed tokens: the surprisal statistic `z1 = sum_t [ -log p_t(x_t) - H(p_t) ] / sqrt( sum_t Var_p[-log p] )`, and, over drafted positions only, the drafter-direction statistic `z2 = sum_t [ log(q_t(x_t)/p_t(x_t)) + KL(p_t || q_t) ] / sd`, which has mean zero exactly when tokens are distributed as the target `p_t` and moves fastest when they lean towards the drafter `q_t` | `abs(z1) < 3` and `abs(z2) < 3`. Controls, each on the same four batches: dense sampling must pass z1; an accept-all sampler must fail both; a subtly wrong sampler that resamples rejected positions from `p` instead of the residual must fail z2. If a control behaves differently, the test is declared uninformative and H1 is reported as inconclusive on losslessness. The smallest bias the test detects at 80% power, as a mixture weight towards `q`, is computed on profiling batches and frozen with the hypotheses |
| T3, outcome distributions (not part of H1) | Free-running A12 against the dense traces of the same four batches, 1,024 responses each | No rejection at the 1% level for response length (KS), accuracy (two-proportion) and mean log-probability. Resolution is coarse: about 6 points of accuracy and about 10% of mean length |

### Statistics

For each batch b and arm, `r_b = 1 - T_arm,b / T_A1,b`. Report mean, standard deviation, 95% paired t interval and a 10,000-sample bootstrap interval. All tier-1 arms of one batch run in random order inside one Slurm job on the same GPU, after one discarded warm-up run; a tier-2 job reruns A1 so that every comparison is paired within a job. Run-to-run noise is measured before the freeze by running A1 three times on each of 3 profiling batches (Task 9). Acceptance coins in replay are seeded per batch, request and position, so all arms share the same random numbers. Every evaluation run uses the tagged commit `eval-v1`; a change after the tag voids all evaluation runs of the affected arms and of A1 in the same jobs, which are rerun and logged as a deviation. No outlier is removed.

## Data Sources

- `input/description/TinyML_Proposal.pdf`: *on disk*. The submitted proposal.
- [[he-2026-s3r]], [[zhao-2025-sparsespec]], [[qin-2025-seer]], [[zhang-2026-arc]], [[xu-2026-tailsieve]], [[kim-2026-efficientrollout]], [[liu-2026-sparsespecl]], [[liu-2024-turbospec]]: *on disk* since 2026-11-24 at `/mnt/project-files/library/pdf/<bibkey>.pdf` (grade A in `input/bibliography/literaturguide.md`); ingest in progress for the first three.
- The 12 grade-B sources in the literature guide: *acquire pending*, ingested on demand.
- Model `Qwen/Qwen3-1.7B` (Hugging Face): *downloaded by the first job on each account into its scratch cache*. Config read on 2026-11-24: 28 layers, 8 KV heads, head dimension 128, bf16, so 114,688 bytes of KV per token.
- Dataset `BytedTsinghua-SIA/DAPO-Math-17k` (Hugging Face): *downloaded and de-duplicated 2026-11-24* (1,791,700 rows, 17,398 distinct prompts); the 30 x 32 sampled prompts are committed in `output/data-analysis/prompts/` with `dataset_info.json` and a manifest hash.
- Engine `github.com/sspec-project/SparseSpec` (Apache-2.0; its own offline batch runner under `serve/`, with a vLLM fork only for baselines; tested by its authors on H100), used through the fork `github.com/syddu/SparseSpec`: *cloned 2026-11-24*, a submodule at `output/code/SparseSpec/`; paths written `engine:<path>` below are relative to that clone.
- Shared project code: `output/code/grass/` (*schemas, cost model, workload statistics, simulator and the first policies written; predictors, draft-length controller and client still to write*). Predictors, policies and the cost model live here once and are imported by both the simulator and the engine hooks, so the two cannot drift apart.
- `github.com/furiosa-ai/EfficientRollout`: *clone pending, only under fallback F1*. No verl run is scheduled.
- Dense traces, 30 batches x 256 responses: *profiling batches being generated since 2026-11-24, evaluation batches only after the freeze* (Task 4), in Engaging scratch storage, with a second copy outside scratch (home or pool storage) made as soon as each split is complete, because scratch can be purged.
- Published reference numbers from S3R (tau, speedup, break-even table, transfer volumes): *in the literature guide*.
- Hardware: MIT Engaging, standard access: *available* (section 6).

## Tasks

A (engine), B (data and scheduling) and C (cost model and control) name the three worktrees in section 7. Jobs are split over the three accounts as section 7 says. Tasks without a letter are done on `main`. Each task has a due date and a check that says when it is done.

### Phase 0: measure before building (Tue Nov 24 to Mon Nov 30)

### Task 1: Acquire source PDFs (grade A done 2026-11-24; grade B after Dec 3)
**Files:** `/mnt/project-files/library/pdf/*.pdf`, `input/bibliography/acquisition-todo.md`

- [x] The 8 grade-A PDFs are in the library (downloaded and title-checked on 2026-11-24)
- [ ] Run `acquire-sources` on the B rows of `input/bibliography/literaturguide.md` (all open access on arXiv)
- [ ] Download Graham (1969) through the MIT library only if the report cites it directly

### Task 2: Ingest the grade-A sources (SparseSpec and S3R by Sun Nov 29, Seer by Mon Nov 30, the rest after Dec 3)
**Files:** `knowledge/sources/*.md`, `output/bibtex/references.bib`

- [ ] Ingest [[zhao-2025-sparsespec]] with focus "unified scheduler, phase buckets, KV offload, what the public code supports"
- [ ] Ingest [[he-2026-s3r]] with focus "controller rules, latency model, break-even table, what the paper leaves open". Confirm from the PDF: the order of pending requests, whether speculation is ever switched off, and whether per-position acceptance is a survival rate
- [ ] Ingest [[qin-2025-seer]] with focus "length estimate, probe requests, scheduling ablation"
- [ ] After Dec 3: ingest [[zhang-2026-arc]], [[xu-2026-tailsieve]], [[kim-2026-efficientrollout]], [[liu-2026-sparsespecl]], [[liu-2024-turbospec]]
- [ ] Complete author lists that end in "and others" and confirm venue notes in `output/bibtex/references.bib`

### Task 3: Environment and engine reading (A, due Fri Nov 27; hard check Sat Nov 28)
**Files:** `output/code/SparseSpec/` (clone), `knowledge/synthesis/engine-notes.md`, `output/data-analysis/results/cluster.json`

- [x] Record the limits Slurm reports for `mit_normal_gpu` and `mit_preemptable`. Measured 2026-11-24: 6 hours and 2 GPUs per account on the first, 48 hours and 4 GPUs on the second (section 6 and the repository's `docs/day1-engaging.md`; no `cluster.json` was written)
- [ ] Build the engine (Python 3.12, CUDA 12.9, PyTorch 2.8.0) once per GPU type with `slurm/engine_build.sbatch`, on an L40S (architecture 8.9) and on an H200 (9.0a, the authors' target), and run its 16-request smoke test with Qwen3-1.7B with and without speculation. Check: the log shows `BUILD OK` and both `SMOKE OK` lines. The build skips the vLLM fork: its only use is one import for multi-GPU all-reduce, which the fork's `grass` branch (commit 1e0ad7f) makes lazy. State on Tue Nov 24: on an L40S the build and both smoke tests pass (jobs 30372994 and 30374450). Two things were needed. The FlashInfer fork's attention kernel launches two thread blocks per SM cooperatively, which fits on H100 and H200 but not on an L40S; `scripts/engaging/patches/flashinfer-ctas-per-sm.patch` uses one per SM there. And at the engine's default `--mem_fraction 0.9` the speculative path ran out of GPU memory during CUDA graph capture; the jobs use 0.80 on an L40S (`GRASS_MEM_FRACTION` in `engine_env.sh`), which leaves a KV pool of 295K tokens. Smoke-test figures, 16 requests at a 2,048-token cap, not results: plain decoding 1,510 output tokens per second, speculation with draft length 6 at 1,277 with 84.6% of drafted tokens accepted; at this small KV volume speculation is not expected to pay. The captured CUDA graphs were 52% padding in the speculative run, to look at before the timing grid. The H200 job runs on `mit_preemptable`, because H200 requests on `mit_normal_gpu` wait for days; the build passes there and the smoke tests have not finished. The engine pins a host store of 1.5 GPU pools for offloaded KV at start, about 180 GiB on an H200, more than the job requests; `engine_env.sh` sets 0.5 pools on that card through `GRASS_HOST_KV_FACTOR`, which the fork reads from commit c795e99
- [x] First read of `engine:serve/scheduler/scheduler.py`, `spec_scheduler.py` and `run.py` done off-cluster on 2026-11-24 (`knowledge/synthesis/engine-notes.md`): offline batch runner, list-order admission, smallest-KV pause, last-paused-first restore, one global draft length, no AIMD, per-request output caps
- [ ] On the cluster, confirm what the read could not: flat batching of verify tokens, whether a draft length of 0 is possible for one request inside a speculative batch, and which stages use CUDA graphs. Settled by reading: a normal run never reaches the GPU table in `model_perf.py` (only the deprecated `--perf_sim` path called it), so no L40S entry is needed; requests are a list handed to an offline runner with no streaming; admission takes the head of the pending list; the offload victim is the smallest-KV active request; the draft length is one global value; output caps are per request; seeding is global (`knowledge/synthesis/engine-notes.md`)
- [x] Search the engine and its FlashInfer fork for kernels that need an H100-class GPU. Found one limit, not a missing instruction: the cooperative launch above, fixed by the patch. An H200 job is queued so that fallback F8 is not waiting if the speculative path fails on an L40S
- [ ] Run 256 requests with at most 128 active and KV offload enabled on an L40S. Check: the batch completes. If this is not true by Sat Nov 28, trigger fallback F1 (or F8 if it works on an H200 only)

### Task 4: Prompt sets and dense traces (B, profiling traces due Fri Nov 27, evaluation traces due Fri Dec 4)
**Files:** `output/data-analysis/prompts/profiling.jsonl`, `output/data-analysis/prompts/evaluation.jsonl`, `output/data-analysis/prompts/MANIFEST.sha256`, `$GRASS_SCRATCH/traces/<split>-batchNN-16k.parquet` (one file per batch, in each account's scratch on Engaging, not in git), `output/data-analysis/results/lengths/<split>-batchNN.csv` (per-response length tables, in git), `output/data-analysis/gen_traces.py`, `output/data-analysis/export_lengths.py`

- [x] Load the dataset, de-duplicate by prompt, record the count and licence in `knowledge/synthesis/engine-notes.md`
- [x] Sample 30 x 32 distinct prompts with seed 20261124: 10 profiling batches and 20 evaluation batches. Write the manifest hash. From this point the evaluation prompts are frozen (committed 2026-11-24, `prompts/MANIFEST.sha256`)
- [ ] Generate 8 dense responses per prompt (temperature 1.0, no top-p or top-k, thinking enabled, cap 16,384) with stock vLLM 0.11.2, storing token ids, the log-probability of each sampled token, finish reason and seed. Profiling batches first
- [x] Time the first batch and update the GPU-hour estimate in section 6. Done 2026-11-24: profiling batch 0 took 37 minutes on an L40S (2.02M tokens, mean length 7,895 under the 16,384 cap, 30 of 256 responses at that cap); section 6 updated
- [ ] Export the per-response length tables with `export_lengths.py` to `results/lengths/` and commit them, so that Tasks 5, 6 and 8 run from git on any account. Evaluation tables only after the freeze
- [ ] Reproducibility check: Alice's and Rebecca's accounts regenerate profiling batch 0 with the same seeds; compare the three length tables (`results/repro/`). Record the share of identical responses in `knowledge/synthesis/engine-notes.md`
- [ ] Derive the 8,192-cap workload by truncating each trace. Check: 7,680 responses in total, none missing

### Task 5: Workload statistics (B, due Sat Nov 28)
**Files:** `output/data-analysis/workload_stats.py`, `output/data-analysis/results/workload.json`, `output/data-analysis/figures/length-dist.pdf`

- [ ] Length distribution on profiling traces: mean, median, 90th and 99th percentile, cap-hit rate at 8,192 and 16,384
- [ ] Within-group structure: intraclass correlation of log length, and the share of cap hits explained by the prompt
- [ ] The two bounds for R1, R2 and R3 in iterations: longest request, and total work divided by the concurrency limit. Report their ratio per batch

### Task 6: Predictors (B, due Sun Nov 29)
**Files:** `output/code/grass/predictors.py`, `output/data-analysis/eval_predictors.py`, `output/data-analysis/results/predictor_eval.json`

- [x] Implement the censored random-effects predictor, its group-blind variant, the Seer-style predictor and the clairvoyant predictor behind one interface (`grass/predictors.py`, `grass/policies.py`; 2026-11-24)
- [ ] Fit and evaluate by cross-validation over prompts, all siblings of a prompt in one fold (`eval_predictors.py`, written 2026-11-24, 4 folds). Snapshots are taken at equal progress, every response having generated the same number of tokens (0 to 6,144) and finished ones visible to their siblings, so that the scores do not depend on a scheduling policy. Run on batch 0 only so far; rerun on all 10 profiling batches
- [ ] Report Spearman correlation and cap-hit AUC, computed inside folds and averaged, with Brier score, length error and a calibration table. A still-queued request is a response at progress 0. If calibration of the censored model is poor (expected against observed cap-hit rate off by more than 10 points in any fifth), add the gradient-boosted quantile variant. First scores, batch 0 (`knowledge/synthesis/first-headroom-look.md`): no predictor has rank information before 2,048 tokens, and from there the group-aware model ranks about as well as Seer's estimate and no better, with better probabilities; calibration is off by more than 10 points in the upper fifths

### Task 7: Cost model (C, provisional due Wed Nov 25, measured due Sun Nov 29)
**Files:** `output/code/grass/cost_model.py`, `output/code/grass/engine_log.py`, `output/code/grass/engine_cost.py`, `output/data-analysis/profile_engine.py`, `output/data-analysis/fit_engine_cost.py`, `output/data-analysis/slurm/engine_profile.sbatch`, `output/data-analysis/results/engine_timing/<gpu>/`, `output/data-analysis/results/cost_model.json`, `output/data-analysis/results/acceptance.json`, `output/data-analysis/results/restore.json`, `output/data-analysis/figures/breakeven-map.pdf`

- [ ] Provisional model (code written and tested on synthetic data 2026-11-24: `grass/cost_model.py`, `time_dense.py`, `fit_cost_model.py`; first cluster run 2026-11-24, job 30370036, L40S: `theta0` 6.22 ms, `theta1` 24.4 µs per query token, `theta2` 0.159 µs per KV token read, held-out median absolute relative error 0.7% on 198 grid cells, so the linear form holds for plain decoding; H200 run and a second L40S run for the spread are on Rebecca's and Alice's accounts): time plain decoding in stock vLLM on an L40S over batch sizes 1 to 128, with one streamed synchronized run per batch size giving iteration time against context length, take the form of the speculative stage costs from S3R's latency model (its equations 20 and 21; its numbers are for Qwen3-8B on H100 and are not used), and hand `cost_model.json` to B marked provisional
- [ ] Measured model (code written and tested on synthetic logs 2026-11-24; not yet run on a GPU). Grid: synchronized batches of 1, 4, 16, 32, 48, 64, 96 and 128 requests, plain decoding and draft lengths 2, 4, 6, 8 and 10, each request decoding a fixed number of tokens with end-of-sequence ignored, so that one run covers every context length up to 8,192 tokens or up to what fits in the KV pool. Batch sizes 48 and 96 are there because they are not CUDA-graph sizes. The engine fork writes one row per iteration (`GRASS_ITER_LOG`), `grass.engine_log` reduces it to windows of 64 iterations, and those small tables are committed under `results/engine_timing/`
- [ ] Fit (`grass.engine_cost`): window time as a non-negative combination of forward passes, iterations without one, query tokens as executed after padding, KV tokens read in full, KV tokens read by draft steps, the extra cost of multi-token verification, KV tokens moved and active requests. Report error on a held-out fifth of the windows and, per run, measured against predicted time. If the median absolute error exceeds 10%, replace the model with a lookup table over batch size and KV volume. The simulator then takes the fitted form, including padding and the `k + 2` cycle
- [ ] Replays of profiling batch 0 on the engine with its own admission and offloading, 256 requests and at most 128 active: recorded lengths at draft lengths 0, 2, 4, 6, 8 and 10, and the engine's own stopping at 0 and 6. They give whole-batch time on the engine, a test of the fit on iterations it has not seen, the cost of moving KV, and the length distribution of the engine's own sampling against the vLLM traces
- [ ] Break-even map for Qwen3-1.7B on the L40S: the acceptance needed for speculation to match plain decoding as a function of live KV volume, in the form of S3R's Table 7. Repeat on an H200 when one is allocated
- [ ] Acceptance by draft position up to 10, overall and by context-length bin, from free-running speculative runs at draft length 10 on profiling prompts
- [ ] Offload and restore time per KV token from the replays (the `moved` coefficient of the fit); re-prefill time from the prefill iterations of the same logs

### Task 8: Simulator and ceilings (B, with costs from C; due Mon Nov 30)
**Files:** `output/code/grass/policies.py`, `output/code/grass/sim/simulator.py`, `output/data-analysis/results/headroom.json`, `knowledge/synthesis/g0-decision.md`

- [ ] Iteration-level simulator: trace lengths, acceptance model, cost model, memory budget and a policy go in; completion time, iteration count, transfers and per-request waiting come out. Written and unit-tested (`grass/sim/simulator.py`); arms A0, A1, A3, A4, A5 and A8 run on profiling batch 0 in R1. Not yet modelled: the time cost of moving KV between GPU and host, which is zero until Task 7 measures it
- [x] Policies for arms A0 to A14 as pure functions of a state snapshot (`grass/policies.py`; A9 to A13 use `grass/draft_control.py`, written 2026-11-24). A5 uses Seer's estimator as its paper defines it (the cap until a first sibling finishes, then the longest finished sibling), with remaining work taken as that estimate minus the request's own progress; it does not copy Seer's probe-first scheduler, and the report says so
- [ ] Report the gap between A5 and the clairvoyant A8 at G0: Seer's own ablation has its estimator at 96% of an oracle's throughput, so the room for a better predictor may be small
- [ ] Headroom table on profiling batches for R1, R2 and R3: lower bound, every arm, and the premise check P0 (`headroom.py`, written 2026-11-24; first run on 4 batches in R1 with the provisional model, see `first-headroom-look`). It also runs waiting-order variants that are not in the arm list (F1, F2), as candidates for the gate. All 10 batches with the provisional cost model by Sun Nov 29, final version with the measured model by Mon Nov 30
- [ ] **Gate G0 (Mon Nov 30, Sydney, 30 minutes).** Write `g0-decision.md` using these rules:
  - Excess of A1 over the lower bound in R1 at least 10%: proceed as planned. Between 5% and 10%: proceed and move effort from scheduling to draft control. Under 5%: fallback F3
  - Clairvoyant scheduling (A8) gains under 3% in R1: keep stratified admission only and test longest-first in R2
  - Intraclass correlation under 0.15 and sibling features add under 0.02 Spearman: fallback F2
  - Clairvoyant draft control gains under 2% in every regime, or per-rollout choice gains under 2% over per-batch choice, or Task 3 found no per-request draft length 0: fallback F4. Either way, write down which variant A12 is
- [ ] **Freeze (Tue Dec 1, 12:00).** Sydney confirms H1, H1b, H2 to H5, the falsification criteria, the T1 factor and the T2 detectable bias as they stand after G0; set `status: pre-registered`. The evaluation traces are generated only after this (Task 4, due Dec 4)

### Phase 1 from Nov 30: 1, 2 and 4 GPUs (supersedes Tasks 9 to 21 where they conflict)

Tasks 1 to 8 below are done or ongoing. Tasks 9 to 21 were written for one GPU; their checks still hold where they do not conflict with Tasks M1 to M8, which come first. Commands for each person are in `docs/instructions.md`.

### Task M1: Code to `main` and engine at the pinned commit (Sydney, Mon Nov 30 evening)
**Files:** `output/code/grass/placement.py`, `output/data-analysis/profile_engine.py`, `output/data-analysis/slurm/engine_profile.sbatch`, engine fork commit e90ffc2
- [ ] Merge the branch with placement, shares and the draft rule into `main` (pull request; Sydney's word)
- [ ] Each account pulls `main`; the replay job checks the engine source out at the pinned commit by itself (no rebuild)
Check: one share of profiling batch 0 at N = 4 with GRASS runs and writes its `.json` on each account.

### Task M2: Profiling-batch replays at N = 1, 2, 4 (all three, Mon Nov 30 night to Tue Dec 1 morning)
**Files:** `output/data-analysis/results/engine_timing/l40s-mg/`
- [ ] Second, independent traces of profiling batches 0 to 9 (`--seed-offset 1`), length tables in `results/lengths-est/`, before the replays that need them
- [ ] Profiling batches 0 to 9, tier-1 arms, two jobs per batch (N = 1 and 2; N = 4), split over the three accounts
- [ ] A2's draft length: 4 against 6 at N = 4 on profiling batches 1 to 3 (part of the same jobs)
Check: every batch has all shares of every tier-1 arm at every N. These are measured but exploratory (not the pre-registered sample), and they are the poster's GPU numbers.

### Task M3: Simulator: full ablation and predictions (Claude, Mon Nov 30 to Tue Dec 1, 11:00)
**Files:** `output/data-analysis/placement_sim.py`, `output/data-analysis/multigpu_sim.py`, `output/data-analysis/results/placement_ablation_r1.txt`, `output/data-analysis/results/predictions_eval.json`
- [ ] Every GPU arm, G-J, G-S, the noisy placement estimate and the ceilings at N = 1, 2, 4, 8 on the 10 profiling batches
- [ ] The engine's draft rule itself in the simulator (not only A9's controller)
- [ ] Predictions for the 20 evaluation batches written and committed before the freeze (H6)
Check: the prediction file's commit predates the first evaluation trace.

### Task M4: Where the time goes (Claude, Tue Dec 1)
**Files:** `output/data-analysis/analysis/profile_breakdown.py`, `output/data-analysis/figures/profile-breakdown.pdf`
- [ ] Per GPU and arm: forward passes, bookkeeping, memory-bound, tail below 16 running, idle waiting for the slowest GPU
- [ ] Figures: per-GPU timeline at N = 4, running requests and KV occupancy over time, stacked time bars per N and arm
Check: the parts add up to each share's completion time within 1%.

### Task M5: Losslessness check L1 (Rebecca's account, Tue Dec 1)
**Files:** `output/data-analysis/results/lossless_l1.json`
- [ ] A1 and GRASS with natural lengths on profiling batches 0 and 1 at N = 1
Check: the KS test and the acceptance comparison of section 3 are computed and reported.

### Task M6: Evaluation traces (after the freeze, Tue Dec 1 afternoon)
**Files:** `$GRASS_SCRATCH/traces/evaluation-batchNN-16k.parquet`, `output/data-analysis/results/lengths/evaluation-batchNN.csv`
- [ ] 20 evaluation batches traced on `mit_preemptable`, and a second independent trace of each for the placement estimate, split over the three accounts, length tables committed
Check: no evaluation trace or length table has a time stamp before the freeze.

### Task M7: Evaluation replays (Tue Dec 1 evening to Sun Dec 6; data freeze Thu Dec 10)
**Files:** `output/data-analysis/results/engine_timing/l40s-eval/`
- [ ] Tier 1 on 20 batches at N = 1, 2, 4; tier 2 as in section 3
Check: every (batch, N) job has every arm's shares; failures rerun once with A1 and logged.

### Task M8: Poster, presentation and report (Sydney, with Claude)
- [ ] Poster results freeze Wed Dec 2, 18:00 Eastern: profiling-batch GPU results, simulator ablation, profile breakdown, every number labelled measured or simulated; evaluation-batch results included only if complete for N = 4
- [ ] Presentation Thu Dec 3
- [ ] Report from the evaluation batches, with H1 to H6 marked confirmed, rejected or incomplete, due Sun Dec 13

### Phase 1: first engine results and the presentation (Sat Nov 28 to Thu Dec 3)

### Task 9: S3R-style baseline and instrumentation (A, due Tue Dec 1)
**Files:** `engine:serve/scheduler/s3r_style.py`, `engine:serve/instrument/iter_log.py`, `output/data-analysis/results/baseline-check.json`

- [ ] AIMD controller with the R1 constants, written to the behaviour of the reference implementation's `dynamic_admission.py` and its call sites (start at the upper limit, reset per run, one update per iteration, the limit applied to restores and admissions), with a unit test that checks our controller against the reference rule on recorded utilization sequences; smallest-KV pause with CPU offload; restore before admit; first-come admission; fixed draft length 6. Reference files may be reused with attribution (Sydney, Nov 26). The engine fork is public and the reference is not released, so a file of theirs goes into the fork only when Sydney says so; until then the controller is our own code matching theirs
- [ ] A1 against the same engine with the controller off (fixed limit 128) on 2 profiling batches: completion time and KV pages moved per generated token. The authors report 92.8% fewer pages moved and 5.8% more generation throughput for the controller at 256 requests; in R1 KV transfers take about 2 s of 585 s, so a smaller gain is expected, and the number is reported either way
- [ ] Per-iteration log: time, active requests, query tokens, KV tokens read, stage mix, concurrency limit, memory, offloads. Scheduler decision timings. The log of Task 7 (`engine:serve/scheduler/iter_log.py`) already holds all of these except the concurrency limit and decision timings, which arrive with the AIMD controller
- [ ] Tune A1's AIMD constants on 5 profiling batches (8 configurations, including S3R's constants scaled by one half) and record the choice
- [ ] Noise pilot: A1 three times on each of 3 profiling batches; report the run-to-run standard deviation of completion time (decides single or double runs, see the stop criterion)
- [ ] Sanity checks on 2 profiling batches: mean tokens per cycle compared with S3R's 5.59 (a mean over a whole training run at a 16K cap, with per-position survival falling from about 95% to about 60%; a gap above 0.6 is investigated), and faster than A0 in R1. S3R's rollout is 1.62x faster than dense (1.56x pooled generation speedup) on H100 at a larger KV volume, so a smaller factor is expected here; a factor below 1.1 is investigated for at most one day, then documented, and A2 becomes the reference baseline alongside A1

### Task 10: Client-side admission controller and length-forced replay (B, due Tue Dec 1)
**Files:** `output/code/grass/client/admission.py`, `output/code/grass/client/length_replay.py`, `output/data-analysis/results/admission-preview.json`

- [ ] Client that keeps at most the slot limit in flight, reads streamed progress, and picks the next request with a policy from `policies.py`
- [ ] Length-forced submission: end-of-sequence ignored and `max_tokens` set to the recorded length. In the engine this exists from fork commit c795e99 (`--ignore_eos` with per-request output lengths; `profile_engine.py replay`)
- [ ] Run the admission orders of A1, A3, A4, A5, A7 and A8 on 5 profiling batches in R1 in dense mode only (speculation acceptance is biased under length-forced replay), in the engine through the admission hook of Task 14 if it is ready, otherwise with the client-side controller against stock vLLM (the engine is an offline runner, so nothing outside its process can steer admission)
- [ ] Check: every arm generates exactly the recorded lengths; completion times are compared with the simulator's predictions for the same batches

### Task 11: Per-batch speculation switch (C and A; moved after Dec 3, done as the first step of Task 15)
**Files:** `engine:serve/scheduler/grass_hooks.py`, `output/data-analysis/results/switch-preview.json`

- [ ] A runtime switch that turns speculation off for the whole batch when live KV volume is below the measured break-even and on above it
- [ ] Run against A0 and A1 on 3 profiling batches in R1 and R3 with length-forced replay

### Task 12: Presentation (Sydney; Thu Dec 3)
**Files:** `output/presentation/talk.qmd`, `output/data-analysis/figures/*.pdf`

- [ ] Check the required length and format on the course page and record them in `input/description/project-description.md`
- [ ] Must have (all exist by Mon Nov 30 if Phase 0 holds): the bottleneck and the makespan model; measured length distribution, cap-hit rate and within-group correlation; the measured break-even map; the headroom table per lever; the GRASS design
- [ ] Should have: baseline sanity numbers from Task 9; admission results from Task 10
- [ ] Results freeze Wed Dec 2 at 12:00. Rehearsal Wed Dec 2 evening, in front of a classmate or teammate if possible
- [ ] Label every number as measured in the engine, simulated, or estimated

### Phase 2: final evidence and the report (Fri Dec 4 to Sun Dec 13)

### Task 13: Token-forced replay harness (A, due Sat Dec 5)
**Files:** `engine:serve/replay/forced_replay.py`, `output/data-analysis/results/replay-check.json`, `knowledge/synthesis/g1-decision.md`

- [ ] Replay mode: commit the recorded token at every position; count draft position j as accepted with probability `min(1, q_j(x) / p_j(x))` for the recorded token x, using seeded coins
- [ ] Log the difference between the verified log-probability and the trace log-probability of every committed token (input to T1)
- [ ] Validity check on 2 profiling batches, on the mechanism and not on makespan (free-running arms sample different responses, so their makespans differ by length noise): acceptance by draft position within 2 points of a free-running run of the same prompts; measured iteration time within 5% of a free-running iteration with the same logged batch state (active requests, query tokens, KV tokens read); steady-state committed tokens per second within 5%. If it fails, use fallback F6
- [ ] **Gate G1 (Sat Dec 5, Sydney, 30 minutes).** Inputs: baseline checks, the replay check, the preview from Task 10, simulator against engine as a preview of H2, and feedback from the presentation. Decide between token-forced replay and fallback F6, and what is cut from tier 2. G1 cannot redefine or drop A12. Write `g1-decision.md`

### Task 14: GRASS-S in full (B for the policy, A for the engine hook; due Sun Dec 6)
**Files:** `output/code/grass/policies.py`, `engine:serve/scheduler/grass_hooks.py`

- [ ] Admission as an engine hook that orders the waiting queue once per iteration with a key from `policies.py`; every arm uses it (group order for the baselines)
- [ ] Slack-per-GB pause victim with cap-hit protection and a hysteresis window as an engine hook; constants tuned on 5 profiling batches, 8 configurations
- [ ] Check on 5 profiling batches in R1: runs complete, scheduler overhead under 1% of wall time, completion time compared with the simulator's prediction

### Task 15: GRASS-B and GRASS-D (C for the controller, A for the engine path; due Sun Dec 6)
**Files:** `output/code/grass/policies.py`, `engine:serve/scheduler/grass_hooks.py`

- [ ] Per-batch switch and per-batch choice (A9), decision every 32 iterations and at events
- [ ] Only if G0 fixed A12 as per-rollout: plain-decoding path for a single rollout inside a speculative batch (draft length 0), then per-rollout choice with weights 1/B (A10). Otherwise A10 is the per-batch choice with a per-rollout estimate of acceptance, and is reported as such
- [ ] Online acceptance estimate per rollout with the profiling prior
- [ ] Check on 5 profiling batches in R1 and R3: runs complete; A9 and A10 are never slower than the better of A0 and A1 by more than 3%

### Task 16: GRASS-J, pilot and code freeze (C for the weights, B for the priority key; due Tue Dec 8, 12:00)
**Files:** `output/code/grass/policies.py`, `output/data-analysis/run_eval.py`, `output/data-analysis/configs/arms/A0.json` to `A14.json`, `output/data-analysis/results/pilot.json`

- [ ] Shadow-price weights from the two-bound rule; priority key in iterations using the chosen draft length; constants tuned on 5 profiling batches, 8 configurations (due Mon Dec 7)
- [ ] One configuration file per arm; `run_eval.py` runs a list of arms on one batch in random order after a warm-up run
- [ ] Pilot on 3 profiling batches with all 15 arms: every arm completes, T1 logging works, simulator against engine is within 10% (preview of H2)
- [ ] Compute and record the T1 factor check (A3 against A1) and the T2 detectable bias if not done before Dec 1
- [ ] Tag the commit `eval-v1` on `main` and in the engine fork. From here on, no change to any arm

### Task 17: Evaluation runs (due Thu Dec 10)
**Files:** `output/data-analysis/runs/R1/<batch>/<arm>/`, `output/data-analysis/runs/R3/<batch>/<arm>/`, `output/data-analysis/results/eval-all.json`

- [ ] Paired wave, Tue Dec 8 evening to Wed Dec 9: one job per evaluation batch with the 8 tier-1 arms (about 1 hour per job, 2 jobs at a time, 10 to 12 hours of wall time, our estimate)
- [ ] Check: 8 arms x 20 batches complete, each with an iteration log and T1 differences
- [ ] Wed Dec 9 to Thu Dec 10: R3 (6 arms x 20 batches, short runs), then tier 2 (7 arms plus A1 on the first 10 batches)
- [ ] **Data freeze: Thu Dec 10, 23:59 Eastern**

### Task 18: Losslessness (C; sampler logging lives in the engine, worktree A; due Thu Dec 10)
**Files:** `engine:serve/replay/sampler_log.py`, `output/data-analysis/lossless_tests.py`, `output/data-analysis/results/lossless.json`

- [ ] Sampler logging in the engine: for each committed token its path (draft-accepted, resampled, plain), `log p`, entropy and variance of `-log p`, and for drafted positions `log q` and `KL(p || q)`
- [ ] T1 from all token-forced replay runs: every arm against A1, per-token and per-request criteria
- [ ] Free-running A12 on evaluation batches 1 to 4 with the real sampler; `z1` and `z2`
- [ ] Controls on the same four batches: dense sampling, the accept-all sampler, and the resample-from-`p` sampler
- [ ] T3: length (KS), accuracy (two-proportion) and mean log-probability for free-running A12 against the dense traces of the same four batches

### Task 19: Analysis (due Fri Dec 11)
**Files:** `output/data-analysis/analysis/main_table.py`, `output/data-analysis/analysis/regime_map.py`, `output/data-analysis/results/hypotheses.json`, `output/data-analysis/figures/*.pdf`

- [ ] Main table: every arm in R1 with mean reduction and both intervals; headroom closed
- [ ] H1 to H5: statistic, interval, verdict (confirmed, rejected, inconclusive). For H2, a table of simulated against measured mean completion time for every tier-1 arm in R1
- [ ] Mechanism figure: completion time split into fixed, variable and transfer parts per arm, from the iteration logs
- [ ] Regime map: gain of each lever against the ratio of the two bounds and against live KV volume, simulator curves with engine points from R1, R2 and R3
- [ ] Overhead and memory tables

### Task 20: Synthesize (due Fri Dec 11)
**Files:** `knowledge/synthesis/grass-results.md`, `knowledge/synthesis/regime-map.md`

- [ ] Results page: what was confirmed, rejected or left open, each with its number and source file
- [ ] Regime-map page: when to schedule, when to adapt draft length, when to switch speculation off
- [ ] Cite at least 10 sources from `output/bibtex/references.bib`
- [ ] Set `status: stable` after Sydney's review

### Task 21: Report (draft Sat Dec 12, submit Sun Dec 13)
**Files:** `output/article/article.qmd`

- [ ] Read the final-report format on the course page and record the page limit in `input/description/project-description.md`
- [ ] Confirm `python3 scripts/lint-wiki.py` exits 0
- [ ] Draft via `drafting-manuscript`, 3,500 to 4,500 words of body text, citations as `[@bibkey]`. Sections: system and method; workload, prediction and scheduling results; cost model, draft control, losslessness and limits. Write the method section on Dec 10 and 11 while the last runs finish
- [ ] One constructive and one adversarial review pass via `requesting-peer-review` if time allows on Dec 12

## 4. Milestones

| Date | Milestone |
|---|---|
| Tue Nov 24 to Sun Nov 29 | Done: repository, engine fork, prompt sets, profiling traces, measured cost model, engine replays on an L40S, single-GPU headroom table |
| Mon Nov 30 | Done: draft-length grid on the L40S, draft rule in the engine, placement and share replays, multi-GPU and placement simulations; reorientation to 1, 2 and 4 GPUs. Evening: branch merged (M1), profiling-batch replays submitted (M2) |
| Tue Dec 1, 11:00 | Simulator predictions for the evaluation batches committed (M3) |
| Tue Dec 1, 12:00 | Hypotheses frozen by Sydney (`status: pre-registered`); evaluation traces start (M6) |
| Tue Dec 1, evening | Profiling-batch replays complete; profile breakdown; L1; evaluation replays start |
| Wed Dec 2, 18:00 | Poster results freeze; poster PDF on Canvas by 23:59 |
| **Thu Dec 3** | **Presentation** |
| Sun Dec 6 | Evaluation replays, tier 1, complete |
| Thu Dec 10 | Data freeze: tier 2 and reruns |
| Sat Dec 12 | Full report draft |
| **Sun Dec 13** | **Report submitted** |

The schedule to the poster has one night of slack at most. What protects it is that the poster's GPU numbers come from profiling batches, which can run before the freeze, and that the simulator results already exist. If the profiling-batch replays are late, the poster shows N = 4 first, then N = 2.

### Single-GPU milestones (Nov 24 plan, superseded)


| Date | Milestone |
|---|---|
| Tue Nov 24 | Done: repository and engine fork created, interfaces on `main`, prompt sets frozen, first profiling batch and the plain-decoding cost model measured, engine built on an L40S, email to the S3R authors sent |
| Sat Nov 28 | Hard check: the engine finishes 256 requests with 128 active and offload on an L40S |
| Mon Nov 30 | Gate G0: workload statistics, predictor quality, measured break-even map, headroom table; A12's variant fixed. The presentation's must-have content exists |
| Tue Dec 1, 12:00 | Hypotheses frozen by Sydney (`status: pre-registered`) |
| Tue Dec 1 | Baseline tuned and sanity-checked; dense admission results on 5 profiling batches |
| Wed Dec 2, 12:00 | Results freeze for the presentation; rehearsal in the evening |
| **Thu Dec 3** | **Presentation** |
| Sat Dec 5 | Gate G1: token-forced replay validated |
| Sun Dec 6 | Engine hooks, GRASS-S and the draft controller merged |
| Mon Dec 7 | GRASS-J weights; pilot of all arms on 3 profiling batches |
| Tue Dec 8, 12:00 | Code freeze, tag `eval-v1`; paired wave starts in the evening |
| Wed Dec 9 | Paired wave complete: 8 tier-1 arms on 20 batches |
| Thu Dec 10 | Data freeze: R3, tier 2, losslessness |
| Sat Dec 12 | Full report draft |
| **Sun Dec 13** | **Report submitted** |

The schedule has almost no slack, and Thanksgiving falls inside Phase 0. What protects the presentation is that its must-have content needs only stock vLLM, the traces and the simulator; the engine adds the measured break-even map and the previews. Phase 2 is the part most likely to slip: four days for the replay harness, two engine hooks and the draft controller is a lot for one person. Minimum result for the report if it does: everything through G0, plus A0, A1, A2, A7 and A12 (in its per-batch form if the per-rollout path is not ready) on all 20 evaluation batches in R1, so that H1 is still tested as registered or, if A12's registered variant could not be built, reported as not tested with the per-batch result labelled exploratory.

## 5. Risks and fallbacks

| ID | Trigger | Fallback |
|---|---|---|
| F1 | By Sat Nov 28 the engine cannot finish 256 requests with 128 active and offload on any card | Results come from the simulator, calibrated on our stock-vLLM timings and the form of S3R's latency model, plus the admission controller of Task 10 against stock vLLM; or move to the EfficientRollout stack |
| F2 | Gate G0 finds a weak group signal | GRASS arms A11 to A13 use the group-blind predictor. H3 is still tested with A5 to A7 and reported with the measured correlation |
| F3 | Gate G0 finds under 5% excess over the lower bound in R1 | Emphasis moves to draft control, to R2 and R3, and to the regime map; H1 is still tested and reported |
| F4 | At G0: per-rollout draft length gains under 2% in the simulator, or the engine cannot run one request with draft length 0 | A12 is registered in its per-batch form. Decided only at G0, before the freeze |
| F5 | The registered per-rollout A12 is not working by the code freeze on Dec 8 | H1 is reported as not tested; the per-batch variant runs in its place and is labelled exploratory |
| F6 | The token-forced replay check fails or the harness is late | Length-forced replay in dense mode for the scheduling comparison (A0 with each admission order), and unpaired free-running comparisons on all 20 batches for arms that speculate; H1 is then tested unpaired and reported with that loss of power |
| F7 | H2 fails in R1 | Simulator-only claims for R2 and the 16K cap are dropped from the conclusions and shown as untested model output |
| F8 | The engine runs on H200 but not on L40S | R1 moves to an H200 with the same batch and the KV budget capped at 34 GB, so the ratios are unchanged; expect queue waits |
| F9 | The S3R author shared a reference implementation (Nov 26) | A1 follows its controller and settings on our engine fork (Task 9); nothing before Dec 3 waits for more. After Dec 3, at most two days go into building the reference's engine (`3rdparty/SparseSpec` on the branch `s3r-reference`) on Engaging and running it standalone on profiling batch 0 at R1 settings. If it runs, A1 on that engine is reported next to A1 on ours, as a check that the older engine does not weaken the baseline; it is outside the hypotheses. If it does not, the report cites the exchange and names the engine version used. The verl recipe stays a stretch |
| F10 | Someone loses more than a day, or a worktree falls more than a day behind its merge point | Apply the cut order in section 7, "If time runs short"; the H1 comparison and the Dec 3 must-have content are never cut |

## 6. Compute

What standard Engaging access provides, from the ORCD documentation read on 2026-11-24:

| Partition | Limit per person | Time limit | Cards |
|---|---|---|---|
| `mit_normal_gpu` | 2 GPUs, 32 cores, 515 GB memory (measured 2026-11-24) | 6 hours (measured) | L40S 44 GB, 4 per node on 53 nodes; H200, 8 per node on 13 nodes; one H100 node; B200 nodes |
| `mit_preemptable` | 4 GPUs, 1024 cores (measured 2026-11-24) | 48 hours; jobs can be stopped at any time by the nodes' owners and should use `--requeue` | A100, L40S, H100, H200 and others |

Request a card with `-G l40s:1` or `-G h200:1`; without a type the scheduler gives an L40S. The documentation says H200 jobs can wait a few hours, longer near conference deadlines, that L40S cards are much more readily available, and that heavy use lowers a person's fair-share priority. It recommends 6 to 8 cores per GPU for deep learning and about twice the GPU memory in host RAM; KV offload needs more, so request 200 GB of host RAM per L40S job.

Consequences for the plan: the limits are per account. Each of the three accounts (Sydney, Alice, Rebecca) can hold at most 2 timing jobs at once on `mit_normal_gpu`, because a preempted timing run is wasted, plus up to 4 trace or profiling jobs on `mit_preemptable`; `slurm/submit.sh` (section 7) enforces the limit per account. Worktrees do not add GPUs, accounts do. On 2026-11-24 an H200 request on `mit_normal_gpu` had a start estimate four days out, so short H200 jobs go to `mit_preemptable`.

Measured on 2026-11-24 (one L40S, stock vLLM 0.11.2): profiling batch 0, 256 responses under the 16,384 cap, took 37 minutes for 2.02M generated tokens (about 900 tokens per second), with 30 of 256 responses at the cap and no vLLM preemptions. Thirty trace batches are therefore about 19 L40S-hours.

Planned runs, estimated at 12 to 19 minutes per R1 run (section 3, "Speed of iteration"; the upper end is the simulated dense run, the lower end assumes S3R's speed-up): paired wave 160 runs plus 20 warm-ups, 36 to 57 L40S-hours; tier 2 about 80 runs, 16 to 25; R3 about 3; tuning, noise pilot and the all-arm pilot about 75 runs, 15 to 24; traces 19 (measured rate); cost profiling about 5; losslessness runs and controls about 5. Total about 100 to 140 GPU-hours, perhaps 200 with reruns and debugging. The timing runs need `mit_normal_gpu`: with three accounts that is 6 GPUs, so the 20 paired jobs of 2 to 3 hours each take about 10 hours of wall time, and the 20 evaluation trace batches about two hours on `mit_preemptable` after the freeze. Splitting the paired wave by batch across accounts leaves the pairing unchanged, because every arm of a batch still runs inside one job on one GPU. Evaluation waves are submitted the evening before they are due. On one account the same runs would take about three times as long, which is why the experiments are split.

**Compute from Nov 30 (1, 2 and 4 GPUs).** An N-GPU measurement needs one GPU, because the shares are replayed one after the other, so every job is a one-GPU L40S job and fits `mit_normal_gpu`. A 4-GPU job on `mit_preemptable` would measure the same thing with the shares in parallel, but can be stopped, and the shares would then sit on different cards; it is not needed. Per batch, from the simulated times (613, 321 and 177 s per share at N = 1, 2 and 4) plus about 1.5 minutes of engine start per run: N = 1 with 2 tier-1 arms about 25 minutes; N = 2 with 8 placement and draft-length combinations x 2 shares about 1 hour 50 minutes; N = 4 with 8 combinations x 4 shares about 2 hours 25 minutes (`contig` with the draft rule comes with the replay loop and is exploratory); about 4.5 hours per batch in all, in two jobs. Second traces for the placement estimate: about 37 minutes per batch, so about 6 hours for the 10 profiling batches and 12 for the 20 evaluation batches, on `mit_preemptable`, inside one 6-hour job if needed, or three jobs. Profiling batches 0 to 9: about 45 GPU-hours. Evaluation batches, tier 1: about 90 GPU-hours; tier 2 about 15. With three accounts and 2 GPUs each on `mit_normal_gpu` (6 at a time), the profiling wave takes about 6 hours of wall time and the evaluation wave about 11. Evaluation traces: 20 batches at about 37 minutes each, on up to 12 GPUs of `mit_preemptable`, about 1.5 hours.

## 7. Work allocation: three worktrees, three accounts

The code is written in one repository in three git worktrees, each of which can be driven by its own coding agent, with Sydney reviewing, merging and taking the gate decisions. Worktrees split the code, not the GPUs or the decisions: G0 and G1 are Sydney's calls. The experiments are split over three Engaging accounts (decision 6).

### People and accounts

Alice and Rebecca run jobs on their own accounts from the task board `docs/instructions.md` in the repository, which is rewritten as results come in. Their results return through git: small files under `output/data-analysis/results/` and a status log `docs/status/<name>.md`. Trace files stay in each account's scratch; `export_lengths.py` writes the per-response length tables that are committed and that the statistics, predictors and simulator read.

| When | Sydney's account | Alice's account | Rebecca's account |
|---|---|---|---|
| Tue Nov 24 | 10 profiling trace batches; L40S dense timing; engine build and tests on L40S and H200 | Setup; profiling batch 0 again (reproducibility check); engine builds on L40S and H200; second L40S dense timing | Setup; profiling batch 0 again (reproducibility check); H200 dense timing |
| Tue Nov 24 evening to Wed Nov 25 | Replays of profiling batch 0 on the engine: recorded lengths at draft length 6 and plain decoding, then the engine's own stopping (Task 7) | Engine timing grid on an L40S, then on an H200 (Task 7) | Engine build on an L40S; replays of profiling batch 0 at draft lengths 2, 4, 8 and 10 (Task 7) |
| Wed Nov 25 to Sun Nov 29 | Engine work (Task 9), baseline sanity runs | Tuning runs for A1 on 5 profiling batches (Task 9) | Fixed draft lengths on 5 profiling batches; noise pilot (Task 9) |
| Tue Dec 1, after the freeze | Evaluation trace batches 0 to 6 | Batches 7 to 13 | Batches 14 to 19 |
| Tue Dec 8 and Wed Dec 9 | Paired evaluation wave, batches split the same way, every arm of a batch inside one job on one GPU | same | same |

The reproducibility check answers whether the same seeds give the same traces on another account and node. If they do, a batch can be replayed on any account by regenerating it there; if they do not, each account replays only the batches it generated, or the trace files are copied.

No evaluation trace is generated on any account before the freeze on Tue Dec 1, 12:00.

Whether Alice and Rebecca also take over worktrees (code) is decided at gate G0 on Mon Nov 30; the three worktrees below map onto three people one to one.

### Repository

One repository on Engaging, created on Tue Nov 24, holds everything that goes into the final code release. Its tree is the same as this project's `output/code/` and `output/data-analysis/`, so every path in the tasks means the same file in both places; results and figures are copied back here for the talk and the report.

| Path in the repo | What | In git? |
|---|---|---|
| `output/code/SparseSpec/` | The engine fork, as a git submodule on its own branch | yes (submodule) |
| `output/code/grass/` | Shared package: predictors, policies, cost model, simulator, client-side admission controller | yes |
| `output/code/grass/schemas/` | The five interfaces below, as Python dataclasses plus a JSON example each | yes |
| `output/data-analysis/*.py`, `analysis/`, `slurm/` | Trace generation, profiling, evaluation and analysis scripts; Slurm job files | yes |
| `output/data-analysis/results/`, `figures/` | Small JSON results and figures | yes |
| `output/data-analysis/traces/`, `runs/` | Traces and run logs | no: kept in Engaging scratch storage, with `MANIFEST.sha256` and the scratch path in git |

### Worktrees

| Worktree | Branch | Tasks | Files it owns |
|---|---|---|---|
| A, engine | `wt/engine` | 3, 9, 13, engine side of 11, 14, 15 and 18 | everything under `output/code/SparseSpec/` |
| B, data and scheduling | `wt/data` | 4, 5, 6, 8, 10, policy side of 14 | `grass/predictors.py`, `grass/policies.py`, `grass/sim/`, `grass/client/`, trace and statistics scripts |
| C, cost model and control | `wt/cost` | 7, 11 and 15 (controller side), 17 weights, 18 | `grass/cost_model.py`, the draft-length controller, profiling and losslessness scripts |

Rules that keep merges cheap: every file has exactly one owning worktree; the five interfaces change only on `main`, and every worktree rebases after such a change; each worktree merges into `main` only at the merge points below or when its check passes. Tasks 1, 2, 12, 16, 17 job submission, 19, 20 and 21 are done by Sydney on `main`.

Five interfaces, written on `main` before any worktree branches off:

1. Trace schema: one row per response with batch, prompt and sample ids, token ids, per-token log-probabilities, finish reason, length.
2. Cost-model file: `theta0`, `theta1`, `theta2`, an optional lookup table, and a `provisional` flag.
3. State snapshot passed to every policy and predictor: per request its group, status, tokens so far, context length, acceptance counts; plus slot limit, memory used and queue.
4. Iteration-log schema written by the engine and by the simulator in the same columns.
5. Run directory layout: `output/data-analysis/runs/<regime>/<batch>/<arm>/` with the commit hash, config and logs.

### Merge points

| Date | Into `main` | Who rebases on it |
|---|---|---|
| Tue Nov 24 | Repository skeleton and the five interfaces | all three branch off |
| Wed Nov 25 | C: provisional cost model | B |
| Fri Nov 27 | A: working build, engine notes | C, to run the cost grid in the engine |
| Sun Nov 29 | C: measured cost model, acceptance, restore times | B, for the final headroom table |
| Mon Nov 30 | B: simulator and headroom table (gate G0) | all |
| Tue Dec 1 | A: S3R-style baseline; B: admission controller and length-forced replay | all |
| Wed Dec 2, 12:00 | Tag `talk-v1`: results shown on Dec 3 | none |
| Sat Dec 5 | A: token-forced replay harness (gate G1) | all |
| Sun Dec 6 | A: engine hooks; B: GRASS-S policy; C: GRASS-B and GRASS-D controller | all |
| Mon Dec 7 | C: joint weights for GRASS-J; all-arm pilot on profiling batches | B |
| Tue Dec 8, 12:00 | Tag `eval-v1`: the one code version for every evaluation run | none |
| Thu Dec 10, 23:59 | Tag `data-freeze` | none |

### GPU use per account

One account gives at most 2 GPUs on `mit_normal_gpu` and 4 on `mit_preemptable` (section 6), however many worktrees are open; three accounts give three times that. Timing runs go only to `mit_normal_gpu`, at most 2 at a time; trace generation and profiling sweeps go to `mit_preemptable` with `--requeue`. All jobs are submitted through one script, `output/data-analysis/slurm/submit.sh`, which refuses to queue a third `mit_normal_gpu` job, so agents in different worktrees cannot crowd each other out.

### Day by day until the presentation

| Day | Sydney starts or reviews | A, engine | B, data and scheduling | C, cost model and control |
|---|---|---|---|---|
| Tue Nov 24 | Create the repo, write the interfaces, open the worktrees | Submit the SparseSpec build on an L40S | Download model and dataset, de-duplicate, freeze prompt sets, submit profiling traces | Time plain decoding in stock vLLM |
| Wed Nov 25 | Review and merge the provisional cost model | Example script runs; read the scheduler | Trace loader and statistics script | Provisional cost model |
| Thu Nov 26 | Thanksgiving: nothing scheduled; trace jobs run unattended | | | |
| Fri Nov 27 | Merge the build; start the deck skeleton | Engine notes; first 256-request run | Profiling traces complete; workload statistics | Cost grid in the engine |
| Sat Nov 28 | Hard check on the engine | Start the S3R-style baseline | Predictors; simulator core | Measured cost model; break-even map |
| Sun Nov 29 | Merge the measured cost model; read the S3R and SparseSpec notes | AIMD, pause rule, iteration log | Simulator policies; first headroom table | Acceptance by position; restore times |
| Mon Nov 30 | Gate G0; deck: model, break-even map, ceilings | Baseline sanity runs | Final headroom table; admission controller | Fix whatever G0 flags in the cost model |
| Tue Dec 1 | Merge baseline and admission controller; deck draft | Baseline sanity done | Admission arms on 5 profiling batches | Start the plain-decoding path (Task 15) |
| Wed Dec 2 | Results freeze at 12:00; deck final; rehearsal in the evening | | Scheduling figures | |
| Thu Dec 3 | Presentation | | | |

If the worktrees are run by hand rather than by agents, the same order holds, but only one column moves at a time: A first each day, because everything else waits on the engine, then B, then C.

### If time runs short

Cut in this order before Dec 3: the engine version of Task 10 (run it against stock vLLM), then the measured break-even map on the engine (show the provisional one from stock vLLM and S3R's tables, labelled as such). After Dec 3, follow the cut order in the stop criterion. None of these cuts touches the H1 comparison.

Sydney checks the course's rule on individual contributions and records how each person is credited in `input/description/project-description.md`.

## Verification

From Nov 30, the project is complete when:
- [ ] Simulator predictions for every GPU arm at N = 1, 2 and 4 on the evaluation batches are committed before the first evaluation trace
- [ ] Profiling batches 0 to 9 have all shares of every tier-1 arm at N = 1, 2 and 4 (poster)
- [ ] Evaluation batches 0 to 19 have all shares of every tier-1 arm at N = 1, 2 and 4, each batch and N in one job, from the engine commit pinned at the freeze
- [ ] `results/hypotheses.json` marks H1 (at N = 2 and at N = 4) and H2 to H6 as confirmed, rejected or incomplete, with statistic and interval
- [ ] `results/lossless_l1.json` reports L1
- [ ] The per-GPU time breakdown exists for every tier-1 arm and N, and placement time is reported against the 1% target
- [ ] The poster (Dec 2), the presentation (Dec 3) and the report (Dec 13) label every number measured, simulated or estimated
- [ ] Every deviation from this plan is in `knowledge/_meta/log.md`

The single-GPU checklist of Nov 24 follows; its items about tier-1 arms A0 to A14, tests T1 to T3 and the tag `eval-v1` are superseded by the list above.

The project is complete when:
- [ ] `python3 scripts/lint-wiki.py` exits 0
- [ ] 8 grade-A sources are ingested with `status: review` or `stable`
- [ ] `output/data-analysis/prompts/MANIFEST.sha256` predates the first evaluation run
- [ ] Traces for 30 batches x 256 responses exist with token ids and log-probabilities
- [ ] `results/cost_model.json` reports held-out error, and the 1.7B break-even map exists for the L40S
- [ ] `results/headroom.json` covers R1, R2, R3 and the 16K cap
- [ ] `knowledge/synthesis/g0-decision.md` and `g1-decision.md` exist
- [ ] The presentation was given on Dec 3 with every number labelled measured, simulated or estimated
- [ ] Baseline and replay checks are reported in `results/baseline-check.json` and `results/replay-check.json`
- [ ] R1 tier 1 is complete: 8 arms x 20 batches, all from the tag `eval-v1`, each batch's arms in one job
- [ ] `results/hypotheses.json` marks each of H1, H1b and H2 to H5 as confirmed, rejected, or "inconclusive, exploratory", with statistic and interval
- [ ] `results/lossless.json` reports T1, T2 with its three controls and the detectable bias, and T3
- [ ] Scheduler overhead is reported against the 1% target
- [ ] `make render` in `output/article/` produces the report PDF without errors
- [ ] Every deviation from this plan is in `knowledge/_meta/log.md`

## Deviations Log

Append to `knowledge/_meta/log.md` whenever scope, method, or data sources change after pre-registration. Reference the plan slug `grass-plan`.

### 2026-11-30: reorientation to 1, 2 and 4 GPUs (before the freeze)

Sydney's words (project chat and this thread, Nov 30): "what??? why were u simulating only on one gpu?? isn't the point of scheduling to do it over multiple??"; "Onnly simulate what makes sense for my compute. like if i can get 2 gpus easily with engaging do that. or if 4 is possible too"; "Can u pls reorient the plan cuz i want to do it on 2 or 4 depending on what resources are available. 1 makes no sense and is too trivial. or Maybe we can do 1, 2, AND 4 and compare the results"; "should stay pretty clsoe to the original proposal except with multiple GPUs now, and any other changes you might recommend now, tell me."

What changed: the research question, H1 and the secondary hypotheses now compare 1, 2 and 4 GPUs, with request placement over GPUs as a lever; the main arms are A1, C, G-P, G-D and GRASS (section 3); the losslessness tests T1 and T2 are replaced by L1; the joint policy and within-GPU priority are simulator-only for the poster; the timeline is rebuilt around the poster on Dec 2. Why: on one GPU the rollout is memory-bound and scheduling cannot reach 5% (headroom table); several GPUs is the setting S3R's own recipe uses and where group effects across GPUs appear. What was known when it changed: the single-GPU engine replays and grids on profiling batches, and the multi-GPU and placement simulations on profiling batches; no evaluation trace existed. Eight deviations from the proposal are listed in decision 9 and await Sydney's approval. The same entry goes into `knowledge/_meta/log.md`.

Revised the same evening, before the freeze, after a review by the plan thread: GRASS's placement now uses a per-prompt estimate from an independent second trace (`groups_est`) instead of the replayed answers' own mean, which is kept as a ceiling (G-P*); arms within a job run in a seeded shuffled order; H1 says that L1 only catches gross changes.

Corrected the same evening, before the freeze and before any run used it: the draft rule `12:4,4:2` became `12:4,4:6`, because on the L40S grid draft length 2 is slower than 6 at 1 to 8 running requests (section 3).
