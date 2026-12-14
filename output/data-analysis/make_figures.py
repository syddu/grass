"""Paper figures and tables from the summary tables (results/poster/summary.csv, speedups.csv).

Runs on a laptop in seconds; needs only pandas and matplotlib. Called by reproduce.sh.

    python make_figures.py [--split evaluation|profiling|profiling+evaluation] [--out figures]

Writes, under --out (default output/data-analysis/figures):
  speedup_vs_gpus.pdf/.png     speed-up over S3R by GPU count for the four proposed methods (mean over
                               batches, error bars = standard error over batches)
  baselines_vs_gpus.pdf/.png   the same for the two verl baselines (no speculation; speculation with verl's
                               split), to show where S3R itself stands
  results_table.tex / .md      the numbers behind both figures

speed-up % = S3R rollout time / method rollout time - 1 (positive = faster than S3R), measured on
NVIDIA L40S GPUs, Qwen3-1.7B, 32 prompts x 8 answers per batch. "evaluation" is the test split
(10 batches, "batches 10-19" in the paper); "profiling" the validation split (batches 0-9) the methods
were tuned on.
"""
import argparse
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
METHODS = [  # (name in summary.csv, label in the paper)
    ("joint (GRASS)", "GRASS (joint)"),
    ("both independently", "Scheduling + adaptive (independent)"),
    ("adaptive draft length", "Adaptive draft length only"),
    ("group-aware", "Group-aware scheduling only"),
]
BASELINES = [
    ("verl split + speculation (draft 6)", "Speculation with verl's split"),
    ("plain verl (no speculation, verl split)", "Plain verl (no speculation)"),
]
COLORS = ["#1f4e9c", "#4f9bd9", "#e08a2c", "#7a7a7a"]


def plot(df, methods, path, title):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    gpus_all = sorted(df["gpus"].unique())
    for (name, label), color in zip(methods, COLORS):
        d = df[df["method"] == name].sort_values("gpus")
        if d.empty:
            continue
        ax.errorbar(d["gpus"], d["mean_speedup_pct"], yerr=d["se"], marker="o", ms=4, lw=1.6,
                    capsize=3, color=color, label=label)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(gpus_all)
    ax.set_xticklabels([str(g) for g in gpus_all])
    ax.set_xlabel("GPUs")
    ax.set_ylabel("Speed-up over S3R (%)")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix("." + ext), dpi=200)
    plt.close(fig)


def table(df, out):
    names = METHODS + BASELINES
    d = df[df["method"].isin([n for n, _ in names])].copy()
    d["cell"] = d.apply(lambda r: f"{r.mean_speedup_pct:+.1f} ± {r.se:.1f}", axis=1)
    t = d.pivot(index="method", columns="gpus", values="cell").reindex([n for n, _ in names])
    t.index = [lbl for _, lbl in names]
    t = t.fillna("–")
    t.columns = [f"{g} GPU" + ("s" if g > 1 else "") for g in t.columns]
    md = ["| Method | " + " | ".join(t.columns) + " |", "|---" * (len(t.columns) + 1) + "|"]
    md += ["| " + idx + " | " + " | ".join(row) + " |" for idx, row in t.iterrows()]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    cols = "l" + "r" * len(t.columns)
    lines = [r"\begin{tabular}{" + cols + "}", r"\toprule",
             "Method & " + " & ".join(t.columns) + r" \\", r"\midrule"]
    for i, (idx, row) in enumerate(t.iterrows()):
        if i == len(METHODS):
            lines.append(r"\midrule")
        lines.append(idx + " & " + " & ".join(v.replace("±", r"$\pm$") for v in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.with_suffix(".tex").write_text("\n".join(lines) + "\n")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="evaluation", choices=["evaluation", "profiling", "profiling+evaluation"])
    ap.add_argument("--summary", default=HERE / "results/poster/summary.csv", type=Path)
    ap.add_argument("--out", default=HERE / "figures", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.summary)
    df = df[(df["split"] == a.split) & (df["kind"] == "measured")]
    split_name = {"evaluation": "test batches", "profiling": "validation batches",
                  "profiling+evaluation": "all batches"}[a.split]
    plot(df, METHODS, a.out / "speedup_vs_gpus", f"Speed-up over S3R ({split_name}, L40S)")
    plot(df, BASELINES, a.out / "baselines_vs_gpus", f"verl baselines vs S3R ({split_name}, L40S)")
    t = table(df, a.out / "results_table")
    print(f"Speed-up over S3R in % (mean ± standard error over batches), {split_name}:\n")
    print(t.to_string())
    print(f"\nWrote figures and tables to {a.out}")


if __name__ == "__main__":
    main()
