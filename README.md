# GRASS

Group-aware scheduling and makespan-aware draft-length control for sparse self-speculative
decoding in synchronous GRPO rollouts. Final project for MIT 6.5940 (Fall 2026).

The baseline is an S3R-style scheduler reimplemented on the public
[SparseSpec](https://github.com/sspec-project/SparseSpec) engine (used through the `grass` branch of the fork
[syddu/SparseSpec](https://github.com/syddu/SparseSpec), the submodule `output/code/SparseSpec`). This repository holds the code, small results, the
instructions for the three people running experiments, and copies of the research plan, design and
literature guide (`docs/context/`).

## Layout

| Path | What |
|---|---|
| `output/code/grass/` | Shared package: schemas, predictors, policies, cost model, simulator, client-side admission controller |
| `output/code/grass/schemas/` | The five shared interfaces (trace row, cost-model file, state snapshot, iteration log, run directory) |
| `output/code/SparseSpec/` | Engine, as a git submodule pinned to the fork's `grass` branch. Cluster builds clone it per GPU type into scratch |
| `output/data-analysis/` | Trace generation, profiling, evaluation and analysis scripts; `slurm/` job files |
| `output/data-analysis/results/`, `figures/` | Small results and figures: cost-model fits, timing tables, length tables, engine timing runs reduced to window tables |
| `scripts/engaging/` | Environment setup on MIT Engaging |
| `tests/` | Unit tests (`pytest`) |
| `docs/instructions.md` | What Alice and Rebecca run on their Engaging accounts, with exact commands; the task board |
| `docs/day1-engaging.md` | Cluster facts, setup and job rules |
| `docs/context/` | Copies of the plan, design, literature guide, engine notes and project description |
| `docs/status/` | One status log per person, pushed with their results |

Traces and run logs are not in git. They live in each account's scratch storage on the cluster; the
per-response length tables exported from them are in `output/data-analysis/results/lengths/`. Prompt sets
are pinned by `output/data-analysis/prompts/MANIFEST.sha256`.

## Branches

`main` holds the interfaces, merged work, results and status logs. Code is divided into three areas, each
with one owner and its own branch when work in it starts: `wt/engine` (engine fork and hooks), `wt/data`
(traces, predictors, simulator, admission controller), `wt/cost` (cost model, draft-length controller,
losslessness tests). Each file has one owning area; the schemas change only on `main`.

## Quick start

```bash
pip install -e ".[dev]"
pytest
```

Cluster steps are in [docs/day1-engaging.md](docs/day1-engaging.md). What each person runs is in
[docs/instructions.md](docs/instructions.md).
