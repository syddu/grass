#!/usr/bin/env bash
#SBATCH -J grass-adaptive-test
#SBATCH -G l40s:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 02:00:00
# Quick GPU test of adaptive draft length with the fallback to direct decoding. Being written; the
# watcher (scripts/engaging/adaptive_watch.sh) submits it only when slurm/adaptive_request.env names it.
echo "== adaptive test job: not ready yet"; exit 3
