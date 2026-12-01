---
title: "Can one cost model that picks GPU placement and draft length together beat the two levers applied separately, and from how many GPUs on?"
type: design
created: 2026-12-01
updated: 2026-12-01
tags: [ml-systems, llm-inference, speculative-decoding, grpo, scheduling, multi-gpu]
status: draft
author: mixed
---

# GRASS-J: design of the joint algorithm

Status: draft, written overnight on Dec 1 for the noon freeze, not yet approved by Sydney. It extends `grass-design.md` and does not replace it. Every number below is labelled measured (real L40S runs) or simulated (CPU model). Code: `output/data-analysis/joint_sim.py`, results `results/joint_sim_r1.txt` and `results/joint_sim_r1_corrected.txt`, branch `claude/project-thread-knic26`.

## The short version

- **What the proposal promised.** A joint method in which one cost model picks scheduling and draft length together, tested against each lever alone and against the two simply stacked.
- **Recommendation.** Build candidate J2 below, "planned joint". Before a rollout it uses two numbers per prompt from the previous epoch (how long its answers ran, and how often its drafts were accepted) to predict every GPU's finish time. It then chooses where each answer goes and each GPU's draft length for its final stretch, so that the slowest GPU finishes as early as possible.
- **Expected size (simulated, 4 profiling batches).** Nothing at 1 to 8 GPUs. At 16 GPUs +1.1% to +3.1%, at 32 GPUs +3.4% to +4.9%. The two ends of each range come from two versions of the simulator's cost for short drafts (see "How far to trust the simulator").
- **First measurements (Dec 1, partial) back the cautious end.** Placement gains match the predictions (+1.8% at 16 GPUs, +4.2% on the one 32-GPU batch so far). The fixed draft rule loses 1 to 3% on real GPUs, so the joint method keeps draft length 6 everywhere on this workload; see "First measured check".
- **Does joint beat stacking?** Only partly. The two levers are close to additive, so there is no large extra gain from combining them cleverly. The joint method's real advantage is safety: its cost model declines to shorten drafts where that would lose time, which a fixed rule cannot do. Under the cautious cost version it beats stacking by 2.3 points at 32 GPUs (all 4 batches positive); under the optimistic version the two are tied.
- **The larger prize is out of reach of any plan made before the rollout.** With perfect knowledge of every single answer the gain would be +8% to +12% at 32 GPUs. Per-prompt estimates capture about two fifths of that, because answers to the same prompt still differ (one hits the token cap, its sibling stops early).

## Research Question

In a synchronous GRPO rollout (32 prompts, 8 answers each) split over N GPUs that each run a sparse self-speculative engine, does a single cost model that chooses (a) which GPU each answer goes to and (b) each GPU's draft length finish the rollout sooner than

1. the baseline (answers dealt out one at a time, draft length 6),
2. each lever alone, and
3. the two levers stacked without a shared model,

and how does the answer change from 1 to 32 GPUs?

The question can be answered in the negative. "Joint equals stacked within noise, and both gain only from 16 GPUs up" is a possible and reportable outcome; the simulator currently suggests something close to it.

Terms used below:

- **Baseline.** The S3R-style method: answers dealt to GPUs in turn (round robin), every speculation cycle drafts 6 tokens. It is run at every GPU count; 1 GPU is the reference point of the curve, not the baseline.
- **Draft length.** How many tokens the cheap pass guesses before the full model checks them.
- **Acceptance.** How many of those guesses the full model keeps. We measure it as tokens gained per cycle.
- **Step.** One engine iteration (one forward pass over everything running on that GPU). A cycle with draft length k takes k + 2 steps.
- **Tail.** The last stretch of a GPU's run, when only a few answers are still going.
- **Rollout time.** The time until the slowest GPU finishes, since training waits for all of them.

## Relevance / state of the field (brief)

- **Our own results so far.** At 1 to 4 GPUs, measured on the L40S, neither lever moves the rollout time by more than about 1%, and keeping a prompt's answers together is 12% slower at 4 GPUs. In the simulator, placement on per-prompt length estimates starts to pay at 16 GPUs or more.
- **Prior art for the parts.** Balancing workers on a prompt's previous-epoch length is in RhymeRL; shortening drafts as the batch changes is in TurboSpec and others (`grass-prior-art` notes, Nov 30).
- **Closest joint work.** TailSieve (Xu et al., arXiv 2608.22788, read from the PDF on Dec 1) routes the prompts expected to be longest to dedicated low-concurrency "tail" GPUs and gives that route a deeper speculation setting. It reports up to 1.67x from routing and 2.59x with speculation, against a baseline that keeps groups together.
- **What is different here.** TailSieve predicts from length alone and sends the likely-long prompts to reserved tail GPUs. GRASS-J uses a second per-prompt signal that is specific to speculative decoding, the acceptance rate, to predict steps instead of tokens. It keeps every GPU in use, and it chooses the draft length from the same prediction. We do not claim that joint routing and speculation is new; the acceptance signal and the shared cost model are the contribution.

## What the design rests on

Four observations, the first three new on Dec 1.

1. **From 8 GPUs up, memory stops being the limit and the slowest answer takes over.** With 32 or fewer answers per GPU, everything fits in GPU memory at once. A GPU then needs as many steps as its slowest answer, and each step has a fixed cost of about 5.9 ms whatever else is running. In the measured grid, one answer run to the 8,192-token cap takes 53 s alone, 8 such answers together take 98 s and 32 take about 122 s. So most of a GPU's time is set by one answer, and the rest by how much company it has.
2. **Steps, not tokens, are the right unit, and acceptance is predictable per prompt.** An answer's steps are its length divided by its tokens per cycle. Tokens per cycle range from 4.8 to 6.6 across prompts (measured, batches 0 to 3). A prompt's mean correlates 0.94 to 0.96 between two independent replays. Long answers also have lower acceptance (correlation −0.3 to −0.55 within a batch), so the answers that set the rollout time are slow twice over.
3. **Dealing answers out in turn stops mixing prompts at high GPU counts.** At 32 GPUs, round robin gives GPUs 0 to 7 one answer each of the same 8 prompts, GPUs 8 to 15 another 8, and so on. Four sets of prompts never mix. If one set is hard, its 8 GPUs are all slow. This is the part a group-aware placement can fix.
4. **Answers to one prompt still differ.** The per-prompt upper-quartile length from an independent run correlates only 0.72 with the actual answer lengths. Nothing known before the rollout tells which sibling will hit the cap.

## Method

### The shared cost model

For a GPU holding a set of answers, with each answer's length L and tokens per cycle tau(k) at draft length k:

```
steps of an answer      = L / tau(k) * (k + 2)
steps of the GPU        = the larger of: its slowest answer's steps, or what memory forces (KV area / pool)
seconds of the GPU      = 5.9 ms * steps of the GPU  +  sum over answers of their per-cycle work
rollout time            = the slowest GPU's seconds
```

While more than 12 answers run on a GPU the draft length is 6; below that it is the GPU's own tail draft length. The per-cycle work uses the engine cost fitted on the L40S replays. With true lengths and acceptance, this model reproduces the simulator within about 4%. It needs two estimates per prompt, both available from the previous training epoch: answer length (we use the upper quartile of the prompt's 8 earlier answers) and tokens per cycle (the mean over them).

### Approaches considered

| | Candidate | How it works | Why it might beat stacking | What it needs |
|---|---|---|---|---|
| J1 | Steps-balanced placement + the common draft rule | Place answers so every GPU's predicted time is equal, same number of answers per GPU, using predicted steps. Draft length follows the existing fixed rule (4 tokens while 5 to 12 answers run, else 6). | Placement finally accounts for acceptance, which today's placement (PR 6) ignores. | Placement code only. |
| J2 | **Planned joint (recommended)** | Same placement, but the model also picks each GPU's tail draft length (2, 4 or 6; the simulation also allowed 8, and the planned choice never picked it), and the placement is scored with that choice included. | One model decides both. It shortens the draft only on GPUs where its prediction says that helps, so it cannot lose where the fixed rule loses. Placement knows that a GPU full of low-acceptance answers will be run differently. | Placement code plus one draft setting per GPU, which the engine already accepts at start-up. |
| J3 | Planned placement + online draft | As J2, but each GPU re-picks its tail draft length whenever an answer finishes, using the acceptance it has actually observed for the answers still running. | It corrects the per-prompt estimate with per-answer evidence, the one piece of information that arrives during the rollout. | A small engine change (the draft rule reads the per-request counters). |

Considered and set aside:

- **Holding short answers back and handing them to whichever GPU frees up first.** This would use real finish times instead of predictions, and could reach into the per-answer gap. It needs a dispatcher across engines, and our way of measuring N GPUs (replaying each GPU's share on one real GPU) cannot represent it. Future work.
- **Moving a running answer to another GPU.** Same reason; Seer does this with a shared memory pool.
- **Reserving tail GPUs as TailSieve does.** It is the published method, and with only 8 answers per GPU at 32 GPUs every GPU already runs at low concurrency.

### Simulated comparison

Change in rollout time against the baseline at the same GPU count, + = faster. Mean over profiling batches 0 to 3. Each answer's acceptance is the one measured for it on the L40S; the estimates come from independent runs. Two values per cell: optimistic / cautious cost for short drafts.

| Method | 1 to 4 GPUs | 8 GPUs | 16 GPUs | 32 GPUs |
|---|---|---|---|---|
| Draft rule alone | 0 to +0.2 / 0 | +0.1 / −0.1 | +1.4 / −0.1 | +3.7 / −0.8 |
| Placement alone (PR 6, on length) | 0 | 0 | +1.4 | +2.3 |
| Stacked (PR 6 + rule) | 0 to +0.2 / 0 | +0.1 / −0.1 | +2.8 / +0.5 | +5.8 / +1.3 |
| J1 steps placement + rule | 0 to +0.2 / 0 | +0.2 / −0.1 | +2.5 / +0.4 | +6.3 / +2.1 |
| **J2 planned joint** | 0 to +0.3 / 0 | +0.9 / 0 | **+3.1 / +1.1** | **+4.9 / +3.4** |
| J3 planned + online draft | 0 to +0.5 / 0 | +1.1 / +0.1 | +3.5 / +1.4 | +5.4 / +3.8 |
| Ceiling: J2 with every answer's true length and acceptance | 0 at 1 GPU, +1.2 to +1.7 at 2 and 4 | +2.4 / +1.5 | +7.6 / +5.8 | +12.0 / +8.1 |

Reading the table:

- **GPU count is the main effect.** Below 16 GPUs nothing gains, including the ceiling. This matches the measured 1, 2 and 4 GPU results.
- **Joint against stacked.** With the optimistic cost, J2 minus stacked is +0.7, +0.2 and −0.9 points at 8, 16 and 32 GPUs, which is a tie given the spread. With the cautious cost it is +0.2, +0.6 and +2.3 points, and positive in all 4 batches at 32 GPUs. The gain comes from the model keeping draft length 6 where shortening does not pay, and from balancing on steps.
- **Batch-to-batch spread is large.** Placement gains range from −3% to +7% between batches at 16 and 32 GPUs. Four batches cannot separate J1, J2 and J3 from each other.
- **J3 adds about 0.4 points over J2** in both cost versions. That is too little to justify an engine change before the poster.

### Why J2

- It is the method the proposal describes: one cost model, both decisions.
- It is the only candidate that never falls below stacking by more than noise in either cost version.
- It needs no engine change: a placement table and one draft setting per GPU.
- J1 is its fallback (drop the per-GPU draft choice), and J3 is its extension (refresh the choice online), so choosing J2 closes no door.

### How far to trust the simulator

- **Placement numbers are fairly safe.** With each answer's measured acceptance, the simulator reproduces the measured L40S grid (1 to 32 answers) within 3% at draft length 6 and for plain decoding.
- **Draft-length numbers are not.** The engine cost was fitted only on draft length 6 and plain decoding. Against the grid, the simulator is 2 to 12% too fast at draft length 4 and 5 to 14% too fast at draft length 2. The "cautious" version adds a penalty per step for short drafts so that the grid is matched within about 5% at draft lengths 2 and 4. That penalty rests on five single runs per draft length.
- **The two versions disagree about the existing draft rule,** which makes it a clean test (next section).
- **Four batches.** Only batches 0 to 3 have a measured acceptance per answer.

### Predictions for the replays running now

The 8, 16 and 32 GPU replays of batches 0 to 3 (baseline, PR 6 placement, prompts kept together, baseline + draft rule) are expected between about 10 AM and 2 PM ET on Dec 1; the 16 and 32 GPU ones may land after the noon freeze. Written down before any of them finished:

| Arm against the baseline | 8 GPUs | 16 GPUs | 32 GPUs |
|---|---|---|---|
| PR 6 placement | 0.0% | +1.4% (batches −3.2, +5.6, +3.8, −0.7) | +2.3% (batches 0.0, +3.9, +4.5, +0.8) |
| Draft rule, optimistic cost | +0.1% | +1.4% | +3.7% |
| Draft rule, cautious cost | −0.1% | −0.1% | −0.8% |

If the measured draft rule lands near the optimistic row, short drafts pay in the tail and J2's draft half is worth about as much as the rule. If it lands near the cautious row, a fixed rule is not safe at high GPU counts and the cost-model guard is what makes the joint method better than stacking. Either way the result picks the cost version J2 should use.

### First measured check (Dec 1, 10 AM ET; partial, single runs, not yet committed)

From the replays on real L40S GPUs, reported by the experiments thread. Change against the baseline, + = faster.

| Arm | 8 GPUs | 16 GPUs | 32 GPUs |
|---|---|---|---|
| PR 6 placement, measured | +0.3% (4 batches) | +1.8% (batches 1 to 3: +4.7, +1.3, −0.6) | +4.2% (batch 1 only) |
| PR 6 placement, predicted | 0.0% | +1.4% (batches 1 to 3: +5.6, +3.8, −0.7) | +3.9% for batch 1 |
| Draft rule, measured | −2.9% (4 batches, all negative) | −0.8% (batches 1 to 3) | pending |
| Draft rule, predicted optimistic / cautious | +0.1 / −0.1 | +1.4 / −0.1 | +3.7 / −0.8 |
| Stacked (PR 6 + rule), measured | −0.9% | +0.4% | pending |
| Stacked, predicted optimistic / cautious | +0.1 / −0.1 | +2.8 / +0.5 | +5.8 / +1.3 |

What this settles:

- **Placement predictions hold** in size and in which batches gain. Group-aware placement does pay from 16 GPUs up on real hardware, so far.
- **The fixed draft rule loses time** at 8 and 16 GPUs. The cautious cost version is the right one, and it is still too kind: the rule loses 1 to 3% where it predicts about 0. Something about changing the draft length mid-run costs more than either version models.
- **Consequence for J2.** It uses the cautious cost, and a draft length other than 6 is chosen only if the model predicts a saving above 3% of that GPU's time (`grass.joint.DRAFT_MARGIN`). On batches 0 to 3 the model then keeps draft length 6 on every GPU at every GPU count. On this workload the joint method's decision is therefore: place by predicted steps, and leave the draft length alone.
- **Updated expectation.** GRASS-J: about +1% at 16 GPUs and +3% at 32 (the cautious column). It should beat the stacked arm, because the stacked arm carries the rule's loss. It is not yet distinguishable from PR 6's placement alone (simulated +1.1 against +1.4 at 16 GPUs, +3.4 against +2.3 at 32), so the acceptance signal's own contribution is unproven.

## Data Sources / Material Basis

- Length traces of the 10 profiling batches (`results/lengths`) and the independent second trace of batches 0 to 3 (`results/lengths-est`).
- Measured per-answer cycles and tokens from the 1, 2 and 4 GPU replays (`results/engine_timing/l40s-mg`, 200 runs), and the draft-length grid at 1 to 32 answers (`l40s-dla`, `l40s-dlb`).
- The 8, 16 and 32 GPU replays in progress (the 16 and 32 GPU ones may finish after the noon freeze).
- For the evaluation batches, J2 needs a length estimate and an acceptance estimate per prompt from a run that is independent of the one being timed. Those do not exist yet for the 20 evaluation batches.

## Output Target

☐ Book chapter   ☐ Journal article   ☐ Grant proposal   ☒ Talk (poster, Dec 2; presentation Dec 8)   ☒ Other (course report, Dec 13)

## Expected Results

- **Meaningful positive.** At 16 and 32 GPUs, J2 is faster than the baseline in measured replays, and at least as fast as stacked. The gain grows with GPU count along one curve from 1 to 32.
- **Null.** J2 equals stacked within noise, or equals the baseline. Then the finding is that the two levers do not interact, and that what limits both is variation between answers to the same prompt, with the ceiling row as evidence.
- **Suggested wording for the freeze** (Sydney's decision): primary, "GRASS-J is faster than the baseline at 16 and 32 GPUs"; secondary, "its gain grows with GPU count from 1 to 32"; exploratory, "GRASS-J is at least as fast as the two levers stacked". I would not freeze "joint beats stacked" as a primary hypothesis: the simulator puts the difference between −0.9 and +2.3 points.

## Ethical / Methodological Risks

- **Estimates that are too good.** In the simulation the acceptance estimate comes from a replay of the same answers, which is closer to the truth than a previous epoch under a changing policy would be. TailSieve reports that a prompt's tendency to run long persists across policy updates; for acceptance we have no evidence across updates.
- **Fitting on the test.** The short-draft penalty and the choice of the upper quartile were made on batches 0 to 3. They must be fixed before any evaluation batch is read.
- **N GPUs are emulated.** Each GPU's share is replayed alone on one real GPU. This is exact for independent engines and leaves out only communication after generation.
- **Planning time.** The placement search takes 2 to 4 s in Python, more than 1% of a 90 s rollout. It only needs last epoch's numbers, so it can run before the rollout starts; the plan must state that and measure it.
- **The output distribution** is unchanged by construction: placement and draft length do not alter what the verified model samples.

## Feasibility

- **Code.** The cost model and placement exist in `joint_sim.py` and move into `grass/placement.py` as a new kind. The replay script needs a per-GPU draft setting and a table of per-prompt acceptance. About half a day, all testable off-cluster.
- **Runs.** One more arm set at 8, 16 and 32 GPUs on batches 0 to 3: stacked (PR 6 + rule), J1 and J2. The baseline and single-lever arms are already running. About 12 jobs of 2 to 3 hours. None is submitted without Sydney's written approval.
- **Dates.** Poster PDF Dec 2, 23:59. Simulated J2 numbers and the measured single-lever arms can go on the poster; measured J2 arms can follow for the Dec 8 presentation and the Dec 13 report.

## Scope Boundaries (what is NOT investigated)

- No dispatch during the rollout, no moving of running answers between GPUs, no reserved tail GPUs.
- No per-answer draft length (measured earlier: 0.3 to 0.4% over the best common length).
- No switching to plain decoding mid-run (needs a deeper engine change).
- No training run across policy updates; estimates come from independent replays of the same policy.
- No GPU counts above 32, no model other than Qwen3-1.7B, no card other than the L40S.

## Next Step

After Sydney's sign-off: hand off to writing-research-plan to add the joint arms, their hypotheses and the run list to `input/ideas/grass-plan.md` before the noon freeze.
