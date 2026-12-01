---
title: "GRASS-J: joint placement and draft length from one cost model, at 1 to 32 GPUs"
type: plan
created: 2026-12-01
updated: 2026-12-01
status: draft
author: mixed
design: "[[grass-joint-design]]"
---

# GRASS-J: Research Plan (addendum to `grass-plan.md`)

> **For agentic workers:** REQUIRED SUB-SKILL: Use `research-superpowers:executing-research-plan` to run this plan task by task. Tasks use checkbox (`- [ ]`) syntax for TodoWrite integration.

> **Status: draft.** Written on Tue Dec 1 from a design that Sydney has not yet approved (`knowledge/_meta/gate-overrides.log`). Nothing here is pre-registered until Sydney confirms the hypothesis and the falsification criteria below. It adds the joint method and the 8, 16 and 32 GPU settings to `grass-plan.md` and changes nothing else in it: definitions, the way N GPUs are measured, the statistics and the losslessness check L1 are that plan's. No cluster job in this plan is submitted without Sydney's written approval in the thread.

> **On hold since Tue Dec 1, 10:30 ET; this text will be revised before any freeze.** Sydney pointed out that the running-count draft schedule `12:4,4:6` is not the adaptive draft length of proposal section 2.2, so the "draft rule alone" and "stacked" arms below are not the proposal's variants, and GRASS-J as pinned below (draft length 6 in practice) is not the final method. A per-answer controller (draft length per answer and cycle from its observed acceptance and the measured cycle cost; `output/data-analysis/adaptive_sim.py`, `results/adaptive_sim_r1.txt`) is with Sydney for approval. The revision will (1) rename the arms to the proposal's five variants, (2) describe the engine change and its losslessness check, (3) list the controller's constants as frozen, and (4) replace "one run per arm" by a design with a stated minimum detectable effect: two runs of the same share differ because the engine samples new text every run (SD of the rollout-level difference 1.0% at N = 2 and 2.0% at N = 4 on 32 pairs, larger above), so the number of replicate runs per arm and batch is to be set from an A/A measurement on profiling batches at N = 8, 16 and 32.

**Research Question:** When one synchronous GRPO rollout batch (32 prompts x 8 answers) is split over 1 to 32 GPUs, does a single cost model that chooses each answer's GPU and each GPU's draft length finish the batch sooner than the baseline, than each lever alone, and than the two levers stacked, and how does that change with the number of GPUs?

**Hypothesis (to be pre-registered; wording is a proposal until Sydney confirms it):** J-H1. On the 20 frozen evaluation batches (Qwen3-1.7B with thinking, DAPO-Math-17K, 8,192-token cap), split over N = 16 and N = 32 L40S GPUs with one engine per GPU, GRASS-J finishes the batch sooner than the S3R-style baseline at the same N. The baseline deals answers out round robin and always drafts 6 tokens. GRASS-J is the method of `output/code/grass/joint.py` at commit `a431338` (file blob `de5eab53ed17`), called as `joint.plan(planner, N, groups=prompts)` with the constants listed below. Before the rollout, a cost model predicts each GPU's finish time from two numbers per prompt, both taken from an independent earlier run of the same prompts and never from the answers being timed: the upper quartile of the prompt's answer lengths, and the mean tokens gained per speculation cycle. Answers are placed with the same number on every GPU, and no more of one prompt's answers on a GPU than round robin would give it, so that the largest predicted finish time is smallest. Each GPU drafts 6 tokens while more than 12 of its answers are running. Below that it drafts 2, 4 or 6, chosen by the same model with the cautious short-draft cost, and a length other than 6 only if the predicted saving exceeds 3% of that GPU's time. A batch's time is that of its slowest GPU. For each N separately, the mean over batches of `r_b = 1 - T_GRASS-J,b / T_base,b` is above 0. The planning runs before the rollout, and L1 passes.

**What J-H1 tests in practice.** With the cautious cost and the 3% margin, the planner kept draft length 6 on every GPU of profiling batches 0 to 3 at every N, and it is expected to do the same on most evaluation batches. J-H1 is then a test of the placement: balancing predicted engine steps (length divided by tokens per cycle) instead of dealing answers out in turn. The run records each GPU's chosen draft length, and the report states on how many GPUs it differed from 6. Whether the acceptance signal adds anything over a length-only placement is J-H5 below, not J-H1.

**Frozen constants of GRASS-J** (changing any of them after the freeze is a deviation): `TAIL = 12`, `K_BULK = 6`, `K_TAIL = (2, 4, 6)`, `SHORT_DRAFT_S = ((2, 0.00075), (4, 0.00045), (8, 0.00015))` seconds per iteration, `DRAFT_MARGIN = 0.03`, the S3R survival curve in `SURVIVAL`; engine cost coefficients `output/data-analysis/results/engine_cost_l40s.json` (`["all"]["coef"]`, blob `0aaa56242ff5`); planning KV budget 295,000 tokens; length estimate = the 0.75 quantile of a prompt's lengths in the estimate trace; acceptance estimate = the prompt's mean tokens per cycle in a 1-GPU replay of that estimate trace at draft length 6; equal counts per GPU; siblings spread.

**Falsification Criteria:** J-H1 is rejected at a given N (16 or 32) if the 97.5% confidence interval of the mean of `r_b` over the 20 batches (paired t, 19 degrees of freedom; 97.5% because two values of N are tested) includes 0 or lies below it, or if L1 fails. It is reported per N. Secondary, each with a 95% paired t interval and reported whatever the outcome:

- **J-H2 (grows with GPU count).** The mean of `r_b` for GRASS-J at N = 32 is larger than at N = 4. Rejected if the interval of the per-batch difference `r_b(32) - r_b(4)` includes 0 or lies below it.
- **J-H3 (joint against stacked, exploratory).** GRASS-J is at least as fast as the stacked arm (PR 6 placement plus the common draft rule `12:4,4:6`) at N = 32. Reported as the mean and interval of `1 - T_GRASS-J,b / T_stacked,b`; no pass or fail is claimed, because the simulator puts this difference between -0.9 and +2.3 points.
- **J-H4 (no gain at small N, a prediction of the cost model).** At N = 1, 2, 4 and 8 the mean of `r_b` for GRASS-J lies within ±1%.
- **J-H5 (does the acceptance signal add to a length-only placement).** At N = 16 and N = 32, on all 20 batches, the mean and 95% paired t interval of `1 - T_GRASS-J,b / T_prompt_est,b`, where `prompt_est` is the PR 6 placement (longest first on a per-prompt length estimate, draft length 6). It is the only arm that isolates what the tokens-per-cycle estimate contributes. The simulator cannot tell the two apart on batches 0 to 3, so no direction is claimed; an interval that includes 0 is reported as "no measurable contribution of the acceptance signal".

**Slow-node rule (fixed before any evaluation run, applied without looking at arm times).** All arms of one batch and N run in one job on one node, so a node that is slow throughout does not change `r_b`. What can change it is a slowdown during part of a job. Every share replay therefore logs its node (`node` in the run's JSON), and its full-load seconds per iteration are computed from its window table (`<name>.csv`): seconds divided by iterations over the 64-iteration windows in which none of the share's answers has finished, leaving out the first window. A share replay whose value lies more than 15% above the median of the same arm's share replays in that job is flagged. When any arm's replay of share index s is flagged, share s is rerun once for every arm of that batch and N, in one new job on another node, and the rerun times replace the originals for all arms of that share; this holds also when the flagged replay is the baseline's. The same job replays one reference share, the baseline's lowest-numbered share that was not flagged, and every rerun time is multiplied by the ratio of the reference share's original time to its rerun time, so that a different node speed cancels. The flagging uses only node and seconds per iteration, is done by a script before any arm is compared, and every replaced run is listed in the report. If a rerun or the reference is flagged again in the new job, the original times of that share are kept and the batch is marked in the report.

**Stop Criterion:** Fixed sample: the 20 evaluation batches at N = 16 and N = 32 with three arms on all 20 batches (baseline, PR 6 placement alone, GRASS-J) and two more on evaluation batches 0 to 9 only (draft rule alone, stacked; both are already measured as losses on the profiling batches), all arms of one batch and N inside one Slurm job in the shuffled order of `grass-plan.md`. N = 1, 2, 4 and 8 run the baseline and GRASS-J on evaluation batches 0 to 9 only. Data collection ends with the main plan's on Thu 2026-12-10, 23:59 Eastern. If GPU time runs short, cut in this order: N = 8, then N = 1 to 4 for GRASS-J, then batches 10 to 19 at N = 16; N = 32 is never cut below 20 batches for the baseline, PR 6 placement and GRASS-J. No evaluation replay starts before Task J4's check has passed. How these runs rank against the main plan's H1 runs is decided in `grass-plan.md`, not here.

**Method:** The cost model, the placement search and the simulated comparison exist (`output/data-analysis/joint_sim.py`). They move into the library, the replay script learns to give each GPU its own draft setting, and the same engine replays that measure the other arms measure GRASS-J. The short-draft cost in the model is fixed before the freeze from profiling data only: the L40S draft-length grid and, if they arrive in time, the measured draft-rule arm of the 8, 16 and 32 GPU profiling replays.

**Output target:** poster (PDF due Wed 2026-12-02, 23:59: simulated GRASS-J and whatever profiling replays exist, labelled), presentation (Tue 2026-12-08), article (course report, due Sun 2026-12-13)

**Language:** en

---

## Data Sources

- Profiling length traces, batches 0 to 9: `output/data-analysis/results/lengths/` (on disk).
- Independent estimate traces, batches 0 to 3: `results/lengths-est/` (on disk); batches 4 to 9 and the 20 evaluation batches: not generated yet (`gen_traces.py --seed-offset 1`).
- Measured per-answer cycles, batches 0 to 3 at N = 1, 2, 4: `results/engine_timing/l40s-mg/` (on disk).
- Draft-length grid, 1 to 32 answers: `results/engine_timing/l40s-dla/`, `l40s-dlb/` (on disk).
- Profiling replays at N = 8, 16, 32, batches 0 to 3: running since Dec 1, about 06:40 UTC; the 16 and 32 GPU ones may finish after the noon freeze.
- Per-prompt acceptance estimates: `results/acceptance-est/` for profiling batches 0 to 3 (on disk, from the Nov 30 1-GPU replays); for the evaluation batches they do not exist, Task J4 and J6 produce them.
- Sources: [@he-2026-s3r], [@zhao-2025-sparsespec], [@xu-2026-tailsieve] (all on disk in `library/pdf/`).

## Tasks

### Task J1: Fix the cost model before the freeze (Claude, Tue Dec 1 by 11:00 ET)
**Files:** `output/data-analysis/joint_sim.py`, `output/data-analysis/results/joint_sim_r1.txt`, `results/joint_sim_r1_corrected.txt`

- [x] Simulate baseline, each lever alone, stacked, J1, J2, J3 and the ceiling at N = 1 to 32 on batches 0 to 3
- [x] Check the simulator against the draft-length grid with matched acceptance
- [x] Write predictions for the N = 8, 16, 32 profiling replays into the design
- [x] Measured draft-rule arm (Dec 1, 10 AM ET, partial): −2.9% at N = 8 (4 batches), −0.8% at N = 16 (3 batches), below even the cautious prediction. Decision: GRASS-J plans with the cautious cost (`SHORT_DRAFT_S`) and changes a GPU's draft length only for a predicted saving above 3% (`DRAFT_MARGIN`); on batches 0 to 3 it then keeps draft length 6 on every GPU. Recorded in `knowledge/_meta/log.md`

### Task J2: Placement and planner in the library (Claude, Tue Dec 1; done)
**Files:** `output/code/grass/joint.py`, `tests/test_joint.py`, `output/data-analysis/results/joint_planning_time.txt`

- [x] Move `Planner`, `lpt` and `improve` from `joint_sim.py` to `grass/joint.py`, numpy only; `joint.plan` returns index arrays, one tail draft length per GPU and the predicted seconds
- [x] `joint.plan(..., groups=)` keeps a prompt's answers spread: no GPU gets more of them than round robin would give it
- [x] Tests: equal counts per GPU; siblings spread; the predicted slowest GPU is never slower than under round robin on the planner's own inputs; deterministic output
- [x] Planning time at N = 1 to 32: at most 2.8 s per batch in Python (0.1 to 0.2 s at N <= 8); it uses only last epoch's numbers, so it runs before the rollout

### Task J3: Replay script support (Claude, Tue Dec 1; done, not yet run on a GPU)
**Files:** `output/data-analysis/profile_engine.py`, `output/data-analysis/slurm/engine_profile.sbatch`, `output/data-analysis/acceptance_table.py`, `tests/test_profile_engine.py`

- [x] `--placement joint_est` with `--estimate-table` (lengths) and `--acceptance-table` (tokens per cycle per prompt)
- [x] `--draft-rule joint`: the script sets `GRASS_DRAFT_BY_ACTIVE="12:<k>"` for the share from the plan (no engine change; `k` is 2, 4 or 6)
- [x] The run's JSON records the chosen draft length, the resolved rule and the predicted seconds of the share and of the rollout
- [x] `GRASS_COMBOS` in the sbatch file lists arm/placement pairs explicitly; the GRASS-J arm is `forced:6:greedy:joint/joint_est`, the stacked arm `forced:6:greedy:12x4,4x6/prompt_est`
- [x] Tests of the argument handling without a GPU

### Task J4: Per-prompt acceptance from an independent run
**Files:** `output/data-analysis/acceptance_table.py`, `results/acceptance-est/profiling-batchNN.csv`

- [x] `acceptance_table.py`: per-prompt mean tokens per cycle from a 1-GPU replay's JSON
- [x] Profiling batches 0 to 3: tables made from the 1-GPU replays of Nov 30 (`l40s-mg/replay-bNN-forced-k06.json`). They are earlier runs than any GRASS-J replay, but of the same answers, so they are closer to the truth than a previous epoch would be
- [ ] **Mandatory before any evaluation replay** (needs Sydney's approval to submit): one 1-GPU replay per batch of the estimate trace at draft length 6, about 10 minutes of GPU each, for profiling batches 0 to 3: `GRASS_SET=replay GRASS_TAG=est GRASS_LENGTH_DIR=results/lengths-est GRASS_BATCH_ID=<0..3> GRASS_SHARDS=1 GRASS_COMBOS="forced:6/rr" slurm/submit.sh sweep slurm/engine_profile.sbatch`, then `acceptance_table.py` on each
- [ ] **Gate:** over the 128 prompts of batches 0 to 3, the per-prompt mean tokens per cycle from the estimate-trace replay correlate at least 0.8 (Pearson) with those of the timed 1-GPU replays of Nov 30. If the gate fails, no evaluation replay of GRASS-J starts; Sydney is told, and the fallback is a deviation entry that drops the acceptance signal (GRASS-J then plans on lengths only)
- [ ] Evaluation batches: both per-prompt tables come from the estimate trace (`gen_traces.py --seed-offset 1`) and a 1-GPU replay of that trace, never from the answers being timed. The Nov 30 tables of the second bullet are used for profiling runs only

### Task J5: Profiling replays of the joint arms (needs Sydney's approval to submit)
**Files:** `results/engine_timing/l40s-mgj/`

- [ ] Batches 0 to 3 at N = 16 and N = 32, three arms in one job each (baseline rerun in the same job so the comparison is paired): 8 jobs, from `output/data-analysis` after `git pull`:
  `GRASS_SET=replay GRASS_TAG=mgj GRASS_BATCH_ID=<0..3> GRASS_SHARDS=<16|32> GRASS_COMBOS="forced:6/rr forced:6:greedy:12x4,4x6/prompt_est forced:6:greedy:joint/joint_est" slurm/submit.sh sweep slurm/engine_profile.sbatch`
- [ ] Compare with `results/joint_sim_r1*.txt` per batch; report the simulator's error for each arm

### Task J6: Evaluation replays (after the freeze and Task M6 of the main plan; needs Sydney's approval)
**Files:** `results/engine_timing/l40s-eval/`

- [ ] Only after Task J4's gate has passed
- [ ] Estimate traces (`--seed-offset 1`), their 1-GPU replays and the two per-prompt tables for the 20 evaluation batches
- [ ] N = 16 and N = 32, 20 batches: three arms on batches 10 to 19, five on batches 0 to 9; 40 jobs, each kept under the 6-hour limit (split by arm if five arms do not fit)
- [ ] Slow-node script (`output/data-analysis/slow_node.py`, to be written and tested before the first evaluation job) run on every finished job before any arm comparison; reruns submitted once
- [ ] N = 1, 2, 4, 8, baseline and GRASS-J, batches 0 to 9: 40 shorter jobs

### Task J7: Analysis (Claude, by Fri Dec 11)
**Files:** `output/data-analysis/joint_analysis.py`, `results/joint_eval.txt`, `output/data-analysis/figures/joint_gain_by_gpus.pdf`

- [ ] J-H1 to J-H5 with the intervals defined above, the number of GPUs whose planned draft length differed from 6, and the list of runs replaced under the slow-node rule, plus per-batch lowest and highest
- [ ] One figure: change against the baseline by GPU count for each arm, measured and simulated on the same axes
- [ ] Synthesis page `knowledge/synthesis/joint-result.md` for the report

## Verification

The addendum is complete when:
- [ ] `PYTHONPATH=output/code python -m pytest tests -q` passes with the new tests
- [x] `results/joint_planning_time.txt` exists and states whether planning fits before the rollout
- [ ] Task J4's gate has a recorded outcome, dated before the first evaluation replay
- [ ] Every J-H hypothesis is marked supported, rejected, or "not run" with the reason
- [ ] The poster labels every GRASS-J number as simulated or measured

## Deviations Log

Append to `knowledge/_meta/log.md` whenever scope, method, or data sources change after pre-registration. Reference `grass-joint-plan`.
