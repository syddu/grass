# Poster figures: suggested captions

Made by `output/data-analysis/poster_figures.py` from `results/poster/summary.csv` and
`speedups.csv` (rows with used = 1 only). PDF is vector; PNG is 300 dpi.
Speed-up = S3R rollout time / method rollout time − 1. Batches are 32 prompts × 8 answers
(Qwen3-1.7B, DAPO-Math), measured on L40S GPUs, single run per batch.

**Fig. 1 (fig1_speedup_vs_gpus).** Rollout speed-up over the S3R baseline versus the number of GPUs
a batch is split over (mean ± SE over batches 0–8). Joint optimization (GRASS) is the fastest at
32 GPUs (+15.8%), but its lead over both optimizations applied independently (+14.6%) is within
noise. Group-aware scheduling alone helps only at 32 GPUs (+4.6%, batches 0–3, 5, 6, the ones that
have finished). At 1 GPU placement is irrelevant, so only adaptive draft length is shown.
Footnote: joint runs for batches 0–3 used an acceptance estimate from an earlier S3R run of the same
answers (about 0.5 points favourable); batches 4–8 learn it in-run.

**Fig. 2 (fig2_placement).** Where a prompt's answers go, with speculation fixed at draft length 6.
verl's default keeps all of a prompt's answers on one GPU and is 6–12% slower than S3R's
dealing-in-turn at 4–16 GPUs; group-aware scheduling (balancing estimated work per GPU) is level with
S3R up to 16 GPUs and +4.6% at 32. Mean ± SE over batches.

**Fig. 3 (fig3_per_batch).** Left: per-batch speed-up at 16 and 32 GPUs (dots), mean ± SE (black).
Right: joint minus both independently within the same job (same S3R reference); 16 GPUs −0.2 ± 0.5,
32 GPUs +0.9 ± 0.6 points. The grey band (±3 points) is S3R's run-to-run variation, so the two are
tied. Batch 0 at 32 GPUs is left out of the right panel because the two ran in different jobs.

**Fig. 4 (fig4_s3r_vs_plain_verl).** Why speculate: S3R's speed-up over plain verl (no speculation,
verl split). Filled marker = measured on GPU (1 GPU, batches 0, 7, 8); hollow markers and dashed line
= simulated with a cost model fitted on separate timing runs (within ~2.5% of measured plain decoding
at 4 and 32 GPUs). Speculation's benefit fades as each GPU holds fewer answers.
