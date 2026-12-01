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

**Research Question:** When one synchronous GRPO rollout batch (32 prompts x 8 answers) is split over 1 to 32 GPUs, does a single cost model that chooses each answer's GPU and each GPU's draft length finish the batch sooner than the baseline, than each lever alone, and than the two levers stacked, and how does that change with the number of GPUs?

**Hypothesis (to be pre-registered; wording is a proposal until Sydney confirms it):** J-H1. On the 20 frozen evaluation batches (Qwen3-1.7B with thinking, DAPO-Math-17K, 8,192-token cap), split over N = 16 and N = 32 L40S GPUs with one engine per GPU, GRASS-J finishes the batch sooner than the S3R-style baseline at the same N. GRASS-J is candidate J2 of the design: before the rollout, a cost model predicts each GPU's finish time from two per-prompt estimates taken from an independent earlier run of the same prompts (the upper quartile of the prompt's answer lengths, and the mean tokens gained per speculation cycle); answers are placed with the same number on every GPU so that the largest predicted finish time is smallest; and each GPU drafts 2, 4 or 6 tokens once at most 12 of its answers are still running, whichever the same model predicts to be fastest for that GPU, and 6 before that. The baseline deals answers out round robin and always drafts 6. A batch's time is that of its slowest GPU. For each N separately, the mean over batches of `r_b = 1 - T_GRASS-J,b / T_base,b` is above 0. Nothing from the replayed answers is used to plan, the planning runs before the rollout, and L1 passes.

**Falsification Criteria:** J-H1 is rejected at a given N (16 or 32) if the 97.5% confidence interval of the mean of `r_b` over the 20 batches (paired t, 19 degrees of freedom; 97.5% because two values of N are tested) includes 0 or lies below it, or if L1 fails. It is reported per N. Secondary, each with a 95% paired t interval and reported whatever the outcome:

- **J-H2 (grows with GPU count).** The mean of `r_b` for GRASS-J at N = 32 is larger than at N = 4. Rejected if the interval of the per-batch difference `r_b(32) - r_b(4)` includes 0 or lies below it.
- **J-H3 (joint against stacked, exploratory).** GRASS-J is at least as fast as the stacked arm (PR 6 placement plus the common draft rule `12:4,4:6`) at N = 32. Reported as the mean and interval of `1 - T_GRASS-J,b / T_stacked,b`; no pass or fail is claimed, because the simulator puts this difference between -0.9 and +2.3 points.
- **J-H4 (no gain at small N, a prediction of the cost model).** At N = 1, 2, 4 and 8 the mean of `r_b` for GRASS-J lies within ±1%.

**Stop Criterion:** Fixed sample: the 20 evaluation batches at N = 16 and N = 32 with five arms (baseline, draft rule alone, PR 6 placement alone, stacked, GRASS-J), all arms of one batch and N inside one Slurm job in the shuffled order of `grass-plan.md`. N = 1, 2, 4 and 8 run the baseline and GRASS-J on evaluation batches 0 to 9 only. Data collection ends with the main plan's on Thu 2026-12-10, 23:59 Eastern. If GPU time runs short, cut in this order: N = 8, then N = 1 to 4 for GRASS-J, then batches 10 to 19 at N = 16; N = 32 is never cut below 20 batches. The main plan's H1 runs keep priority over all of these.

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
- Per-prompt acceptance estimates for the evaluation batches: do not exist; Task J4 produces them.
- Sources: [@he-2026-s3r], [@zhao-2025-sparsespec], [@xu-2026-tailsieve] (all on disk in `library/pdf/`).

## Tasks

### Task J1: Fix the cost model before the freeze (Claude, Tue Dec 1 by 11:00 ET)
**Files:** `output/data-analysis/joint_sim.py`, `output/data-analysis/results/joint_sim_r1.txt`, `results/joint_sim_r1_corrected.txt`

- [x] Simulate baseline, each lever alone, stacked, J1, J2, J3 and the ceiling at N = 1 to 32 on batches 0 to 3
- [x] Check the simulator against the draft-length grid with matched acceptance
- [x] Write predictions for the N = 8, 16, 32 profiling replays into the design
- [ ] If the measured draft-rule arm at N = 8 arrives before 11:00 ET, compare it with both predictions and choose the short-draft cost; otherwise keep the cautious version (`SHORT_DRAFT_S`) and record that choice in `knowledge/_meta/log.md`

### Task J2: Placement and planner in the library (Claude, Tue Dec 1)
**Files:** `output/code/grass/placement.py`, `output/code/grass/joint.py`, `tests/test_joint.py`

- [ ] Move `Planner`, `lpt` and `improve` from `joint_sim.py` to `grass/joint.py`, numpy only
- [ ] Add placement kind `joint_est` to `grass/placement.py`: takes per-prompt length and tokens-per-cycle tables, returns index arrays and one tail draft length per GPU
- [ ] Tests: equal counts per GPU; siblings of a prompt spread when N >= 8; the predicted slowest GPU is never slower than under round robin on the planner's own inputs; deterministic output
- [ ] Measure planning time at N = 4, 16, 32 and write it to `results/joint_planning_time.txt`

### Task J3: Replay script support (Claude, Tue Dec 1 to Wed Dec 2)
**Files:** `output/data-analysis/profile_engine.py`, `output/data-analysis/slurm/engine_profile.sbatch`, `tests/test_profile_engine.py`

- [ ] `--placement joint_est` with `--estimate-table` (lengths) and `--acceptance-table` (tokens per cycle per prompt)
- [ ] Per-share draft setting: the script sets `GRASS_DRAFT_BY_ACTIVE="12:<k>"` for the share from the planner's choice (no engine change; `k` is 2, 4 or 6)
- [ ] Record the chosen draft length and the predicted seconds of each share in the run's JSON
- [ ] Add arm names `stacked` and `grassj` to the sbatch loop; test the argument handling without a GPU

### Task J4: Per-prompt acceptance from an independent run (needs Sydney's approval to submit)
**Files:** `output/data-analysis/acceptance_table.py`, `results/acceptance-est/profiling-batchNN.csv`

- [ ] Write `acceptance_table.py`: per-prompt mean tokens per cycle from a replay's JSON
- [ ] Profiling batches 0 to 3: one 1-GPU replay each of the estimate trace (`results/lengths-est`) at draft length 6, about 10 minutes of GPU each
- [ ] Check: the per-prompt means correlate at least 0.8 with those of the timed replays in `l40s-mg`; if not, report it to Sydney before any GRASS-J run, because the method's second signal would not carry over to independent answers

### Task J5: Profiling replays of the joint arms (needs Sydney's approval to submit)
**Files:** `results/engine_timing/l40s-mg/`

- [ ] Batches 0 to 3 at N = 16 and N = 32, arms baseline, stacked, GRASS-J: 8 jobs
- [ ] Compare with `results/joint_sim_r1*.txt` per batch; report the simulator's error for each arm

### Task J6: Evaluation replays (after the freeze and Task M6 of the main plan; needs Sydney's approval)
**Files:** `results/engine_timing/l40s-eval/`

- [ ] Estimate traces and acceptance tables for the 20 evaluation batches
- [ ] N = 16 and N = 32, five arms, 20 batches: 40 jobs
- [ ] N = 1, 2, 4, 8, baseline and GRASS-J, batches 0 to 9: 40 short jobs

### Task J7: Analysis (Claude, by Fri Dec 11)
**Files:** `output/data-analysis/joint_analysis.py`, `results/joint_eval.txt`, `output/data-analysis/figures/joint_gain_by_gpus.pdf`

- [ ] J-H1 to J-H4 with the intervals defined above, plus per-batch lowest and highest
- [ ] One figure: change against the baseline by GPU count for each arm, measured and simulated on the same axes
- [ ] Synthesis page `knowledge/synthesis/joint-result.md` for the report

## Verification

The addendum is complete when:
- [ ] `PYTHONPATH=output/code python -m pytest tests -q` passes with the new tests
- [ ] `results/joint_planning_time.txt` exists and states whether planning fits before the rollout
- [ ] Task J4's correlation check has a recorded outcome
- [ ] Every J-H hypothesis is marked supported, rejected, or "not run" with the reason
- [ ] The poster labels every GRASS-J number as simulated or measured

## Deviations Log

Append to `knowledge/_meta/log.md` whenever scope, method, or data sources change after pre-registration. Reference `grass-joint-plan`.
