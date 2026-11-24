#!/usr/bin/env python
"""Task 6: how well the length predictors rank responses and predict cap hits, on profiling batches.

    python eval_predictors.py --lengths results/lengths --out results/predictor_eval.json

Protocol, chosen so that the numbers do not depend on any scheduling policy:

* **Snapshots at equal progress.** For a progress value ``g``, every response of a batch is taken to
  have generated ``min(length, g)`` tokens: the state of a batch in which all responses advance
  together. A response with ``length <= g`` is finished and visible to its siblings' predictions;
  the others are scored. This is the information a scheduler would have if nothing ever waited. A
  real schedule gives some responses a head start, so siblings finish earlier relative to the
  scored response and the group-aware predictor has more to work with than here.
* **Cross-validation over prompts.** The censored model is fitted on the prompts of the other folds
  (lengths as recorded, censored at the 16,384-token trace cap) and scored on the held-out prompts
  under the 8,192-token cap of the regime. All siblings of a prompt are in the same fold.
* **Scores** per progress value. The two rank scores, Spearman correlation between predicted and
  true length under the cap and area under the ROC curve of the predicted cap-hit probability, are
  computed inside each fold and averaged over folds. Pooling them over folds would be wrong: a
  fold whose held-out prompts are long has a training set that is short, so each fold's prior is
  anti-correlated with its own test lengths, and a predictor that knows nothing would score below
  chance. A fold in which all predictions are equal has no rank information: its Spearman value is
  left out of the average and its AUC is 0.5. The Brier score, the mean absolute error in tokens
  and the calibration table (mean predicted against observed cap-hit rate in fifths of the
  prediction) are pooled over folds.

Predictors: ``group_aware`` (arm A7), ``group_blind`` (A6: the same model without sibling
information) and ``seer_max`` (A5: the cap until a sibling finishes, then the longest finished
sibling). Seer's estimate is a length and a 0/1 cap flag, so its Brier score is that of a hard
classifier.

Only the profiling split is read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from grass.policies import SeerMax
from grass.predictors import CensoredPredictor, fit_length_model
from grass.sim.simulator import FINISHED, RUNNING, View

TRACE_CAP = 16384
PROGRESS = (0, 256, 512, 1024, 2048, 4096, 6144)


def load(lengths_dir: Path) -> pd.DataFrame:
    files = sorted(lengths_dir.glob("profiling-batch*.csv"))
    if not files:
        raise SystemExit(f"no profiling length tables in {lengths_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if set(df["split"]) != {"profiling"}:
        raise SystemExit("only profiling data may be used here")
    df["group"] = df["batch_id"] * 1000 + df["prompt_id"]
    return df.sort_values(["group", "sample_id"]).reset_index(drop=True)


def snapshot(group: np.ndarray, length_capped: np.ndarray, g: int, cap: int) -> View:
    n = len(group)
    gen = np.minimum(length_capped, g)
    status = np.where(length_capped <= g, FINISHED, RUNNING)
    z = np.zeros(n, dtype=np.int64)
    return View(iteration=0, time_s=0.0, slot_limit=n, kv_budget=0, kv_used=0, token_cap=cap, group=group,
                arrival=np.arange(n), status=status, prompt_tokens=z + 1, generated=gen, draft_len=z, cycles=z,
                drafted=z, accepted=z, last_restored=z - 1)


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve (ties get half credit); NaN when one class is missing."""
    pos, neg = int(label.sum()), int((~label).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def rank_scores(pred_len: np.ndarray, p_cap: np.ndarray, true_len: np.ndarray, cap: int) -> tuple[float, float]:
    """Spearman correlation and AUC inside one fold; NaN where they are not defined."""
    if len(true_len) < 3:
        return float("nan"), float("nan")
    constant = len(np.unique(pred_len)) < 2 or len(np.unique(true_len)) < 2
    rho = float("nan") if constant else float(spearmanr(pred_len, true_len).statistic)
    return rho, auc(p_cap, true_len >= cap)


def scores(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], cap: int) -> dict:
    """``parts`` holds (predicted length, predicted cap probability, true length) per fold."""
    pred_len, p_cap, true_len = (np.concatenate([p[i] for p in parts]) for i in range(3))
    hit = true_len >= cap
    per_fold = np.array([rank_scores(*p, cap) for p in parts if len(p[2])])
    with np.errstate(all="ignore"):
        rho, area = (float(np.nanmean(col)) if np.any(np.isfinite(col)) else float("nan") for col in per_fold.T)
    out = {"n": int(len(true_len)), "cap_hit_rate": float(hit.mean()), "spearman": rho, "auc": area,
           "folds_with_rank_information": int(np.isfinite(per_fold[:, 0]).sum()),
           "brier": float(np.mean((p_cap - hit) ** 2)),
           "mean_predicted_cap": float(p_cap.mean()), "mae_tokens": float(np.mean(np.abs(pred_len - true_len)))}
    order = np.argsort(p_cap, kind="stable")
    out["calibration_fifths"] = [
        {"predicted": float(p_cap[idx].mean()), "observed": float(hit[idx].mean()), "n": int(len(idx))}
        for idx in np.array_split(order, 5) if len(idx)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=Path, required=True, help="directory with profiling-batchNN.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=8192)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()

    df = load(args.lengths)
    groups = df["group"].unique()
    k = df.groupby("group").size()
    if k.nunique() != 1:
        raise SystemExit("groups of unequal size")
    fold_of = dict(zip(np.random.default_rng(args.seed).permutation(groups), np.arange(len(groups)) % args.folds))
    df["fold"] = df["group"].map(fold_of)

    names = ("group_aware", "group_blind", "seer_max")
    pooled = {name: {g: [] for g in PROGRESS} for name in names}
    models = []
    for f in range(args.folds):
        train, test = df[df["fold"] != f], df[df["fold"] == f]
        model = fit_length_model(train["length"].to_numpy().reshape(-1, int(k.iloc[0])), TRACE_CAP,
                                 source=f"fold {f}: {train['group'].nunique()} prompts")
        models.append({"fold": f, "mu": model.mu, "sigma_b": model.sigma_b, "sigma_w": model.sigma_w, "icc": model.icc})
        predictors = {"group_aware": CensoredPredictor(model, group_aware=True),
                      "group_blind": CensoredPredictor(model, group_aware=False), "seer_max": SeerMax()}
        gid = pd.factorize(test["group"])[0]
        true = np.minimum(test["length"].to_numpy(), args.cap)
        for g in PROGRESS:
            view = snapshot(gid, true, g, args.cap)
            open_ = view.status != FINISHED
            for name, pred in predictors.items():
                total, p_cap = pred.predict(view)
                pooled[name][g].append((np.asarray(total, float)[open_], np.asarray(p_cap, float)[open_], true[open_]))

    result = {"lengths": str(args.lengths), "batches": sorted(int(b) for b in df["batch_id"].unique()),
              "prompts": int(len(groups)), "cap": args.cap, "folds": args.folds, "models": models, "scores": {}}
    print(f"{len(groups)} prompts from batches {result['batches']}, cap {args.cap}, {args.folds} folds")
    print(f"{'progress':>8s} {'open':>5s} {'cap rate':>8s} | " + " | ".join(f"{n:^31s}" for n in names))
    print(f"{'':>8s} {'':>5s} {'':>8s} | " + " | ".join(f"{'rho':>6s} {'AUC':>6s} {'Brier':>6s} {'MAE':>8s}" for _ in names))
    for g in PROGRESS:
        row = {}
        for name in names:
            parts = pooled[name][g]
            row[name] = scores(parts, args.cap) if sum(len(p[2]) for p in parts) else {"n": 0}
        result["scores"][str(g)] = row
        first = row[names[0]]
        if first["n"]:
            print(f"{g:8d} {first['n']:5d} {first['cap_hit_rate']:8.3f} | " + " | ".join(
                f"{row[n]['spearman']:6.3f} {row[n]['auc']:6.3f} {row[n]['brier']:6.3f} {row[n]['mae_tokens']:8.0f}"
                for n in names))
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
