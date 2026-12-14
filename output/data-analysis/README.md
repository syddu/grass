# Experiment and analysis scripts

Run every script from this folder (`cd output/data-analysis`) with the package on the path:
`PYTHONPATH=../code python <script>.py --help`. Paths such as `results/...` are relative to here.
The package itself (placement policies, GRASS joint placement, predictors, cost models, simulator) is in
`../code/grass/`.

Batch sets: `profiling` = the paper's **validation** batches (0-9, used to tune the methods);
`evaluation` = the **test** batches (numbered 0-9 here, 10-19 in the paper).

## 1. Main pipeline (what `../../reproduce.sh` runs)

| Step | Script | What it does |
|---|---|---|
| Prompts | `prepare_prompts.py` | De-duplicates DAPO-Math-17k and freezes the prompt sets in `prompts/` (already done; checksums in `prompts/MANIFEST.sha256`) |
| Traces | `gen_traces.py` (`slurm/gen_traces.sbatch`) | Samples 8 answers per prompt with stock vLLM; the answer lengths fix each run's work |
| | `export_lengths.py` | Writes the small per-answer length tables (`results/lengths/`, `results/lengths-est/`) |
| | `acceptance_table.py` | Per-prompt tokens per speculation round, used by GRASS (joint) |
| Engine runs | `profile_engine.py` (`slurm/engine_profile.sbatch`, `slurm/adaptive_test.sbatch`) | One SparseSpec engine run on one GPU's share of a batch, for any method and placement |
| | `fit_live_cost.py` | Step costs learned from the run's own earlier timings, for adaptive draft length |
| | `suspect.py` | Flags runs disturbed by a slow node, so `slurm/run_all.sh` reruns them |
| | `adaptive_test_report.py` | Correctness check of adaptive draft length (same tokens as direct decoding at temperature 0) |
| Orchestration | `slurm/run_all.sh`, `slurm/submit.sh` | Submits every experiment, resubmits what failed, reruns slow-node runs |
| Results | `poster_table.py` | Every run → `results/poster/speedups.csv` and `summary.csv` |
| | `make_figures.py` | Summary tables → `figures/` (speed-up figures, LaTeX/Markdown table) |

## 2. Cost models (inputs to the simulator and to GRASS)

| Script | What it does |
|---|---|
| `time_dense.py` (`slurm/time_dense.sbatch`), `fit_cost_model.py` | Plain-decoding timings in stock vLLM and a linear per-iteration cost model |
| `fit_engine_cost.py` | Cost model of the SparseSpec engine from its per-iteration log |
| `fit_cycle_cost.py` | Cost of one draft step and one verification on the L40S |

## 3. Simulation studies (design-stage, not needed to reproduce the paper's measurements)

| Script | Question it answers |
|---|---|
| `headroom.py` | How much any scheduler could gain on these workloads (every policy in the simulator) |
| `placement_sim.py`, `multigpu_sim.py`, `many_gpu_sim.py` | Which answer-to-GPU placement balances GPUs best, at 1-32 GPUs |
| `shape_sweep.py` | How the gain changes with the workload's length distribution |
| `joint_sim.py`, `joint_adaptive_sim.py` | Candidate joint (GRASS) algorithms, before choosing one |
| `adaptive_sim.py`, `acceptance_memory.py` | Adaptive draft length simulated from measured acceptance; how long to remember an answer's acceptance |
| `acceptance_spread.py`, `acceptance_groups.py`, `calibrate_acceptance_spread.py` | How much acceptance differs between answers and between prompts |
| `predict_replay.py`, `predict_step.py` | Simulator predictions written before engine runs, to test the simulator |
| `eval_predictors.py`, `workload_stats.py` | Length-predictor accuracy and workload statistics |

Their outputs are the small files directly in `results/` (`*.json`, `*.txt`).
