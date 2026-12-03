"""Poster figures for GRASS, drawn from results/poster/{summary,speedups}.csv.

Run from output/data-analysis:  python poster_figures.py
Writes PDF (vector) + PNG (300 dpi) to results/poster/figures/.

Every number plotted comes from the poster results table (poster_table.py);
only rows with used == 1 enter. Speed-up = S3R time / method time - 1 (%).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as _t

t_ppf = _t.ppf

HERE = Path(__file__).resolve().parent
RES = HERE / "results" / "poster"
OUT = RES / "figures"
OUT.mkdir(parents=True, exist_ok=True)

summary = pd.read_csv(RES / "summary.csv")
runs = pd.read_csv(RES / "speedups.csv")
runs = runs[runs.used == 1].copy()

# ---- method names (proposal) and fixed entity colours (same in every figure) ----
GA, AD, BOTH, JOINT = "group-aware", "adaptive draft length", "both independently", "joint (GRASS)"
VERL_SPEC = "verl split + speculation (draft 6)"
PLAIN = "plain verl (no speculation, verl split)"
LABEL = {
    JOINT: "Joint (GRASS)",
    BOTH: "Both independently",
    GA: "Group-aware scheduling",
    AD: "Adaptive draft length",
    VERL_SPEC: "verl default: all of a prompt's answers on one GPU",
}
FIG1_LABEL = {
    JOINT: "GRASS (joint)",
    BOTH: "Scheduling + adaptive (independent)",
    GA: "Group-aware scheduling only",
    AD: "Adaptive draft length only",
}
# Categorical slots 1-5 of the dataviz reference palette, validated (adjacent CVD dE >= 11.8).
COLOR = {JOINT: "#257de0", BOTH: "#f47230", GA: "#00b894", AD: "#f2a600", VERL_SPEC: "#ee7fac"}
MARKER = {JOINT: "o", BOTH: "s", GA: "D", AD: "^", VERL_SPEC: "v"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
GPUS = [1, 2, 4, 8, 16, 32]

mpl.rcParams.update({
    "font.family": "Inter", "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 9.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "svg.fonttype": "none",
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})


def row(method, g):
    r = summary[(summary.method == method) & (summary.gpus == g)]
    return None if r.empty else r.iloc[0]


def style_axis(ax, xlabel=True):
    ax.set_xscale("log", base=2)
    ax.set_xticks(GPUS)
    ax.set_xticklabels([str(g) for g in GPUS])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel("GPUs the batch is split over")


def baseline(ax, text="S3R baseline", x=1.0, va="bottom"):
    ax.axhline(0, color=INK2, lw=1.2, zorder=1)
    ax.text(x, 0.35 if va == "bottom" else -0.35, text, color=INK2, fontsize=9, va=va, ha="left")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 1: speed-up vs S3R by GPU count, all four proposed methods.
# ---------------------------------------------------------------------------
def fig_speedup():
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    order = [AD, GA, BOTH, JOINT]           # joint drawn last, on top
    dodge = {AD: -0.09, GA: -0.03, BOTH: 0.03, JOINT: 0.09}  # in log2 units
    for m in order:
        xs, ys, es = [], [], []
        for g in GPUS:
            r = row(m, g)
            if r is None and g == 1:
                # At 1 GPU placement is irrelevant (README): both/joint run exactly adaptive draft length,
                # and group-aware scheduling (draft length 6) is S3R itself, i.e. 0 by definition.
                if m in (BOTH, JOINT):
                    r = row(AD, 1)
                elif m == GA:
                    xs.append(g * 2 ** dodge[m]); ys.append(0.0); es.append(0.0); continue
            if r is None:
                continue
            xs.append(g * 2 ** dodge[m]); ys.append(r.mean_speedup_pct)
            es.append(t_ppf(0.975, r.n_batches - 1) * r.se)  # 95% CI half-width (matches the results table)
        lw = 2.4 if m == JOINT else 1.8
        ax.errorbar(xs, ys, yerr=es, color=COLOR[m], marker=MARKER[m], ms=7 if m == JOINT else 6,
                    lw=lw, elinewidth=1.2, capsize=3, mec="white", mew=1.0, zorder=4 if m == JOINT else 3,
                    label=FIG1_LABEL[m])
    baseline(ax, text="S3R baseline (0%)", x=17.5, va="top")
    style_axis(ax, xlabel=False)
    ax.set_xlabel("Number of GPUs")
    ax.set_ylabel("Rollout speed-up over S3R (%)")
    ax.set_ylim(-6, 19.5)
    ax.set_xlim(0.8, 48)
    # direct labels at 32 GPUs (values from summary.csv)
    lab = {JOINT: 0.0, BOTH: -1.2, AD: -0.4, GA: 0.0}
    for m in [JOINT, BOTH, AD, GA]:
        r = row(m, 32)
        ax.text(32 * 2 ** 0.22, r.mean_speedup_pct + lab[m], f"{r.mean_speedup_pct:+.1f}%",
                color=INK, fontsize=9.5, va="center", fontweight="bold" if m == JOINT else "normal")
    h, l = ax.get_legend_handles_labels()
    idx = [l.index(FIG1_LABEL[m]) for m in [JOINT, BOTH, GA, AD]]
    ax.legend([h[i] for i in idx], [l[i] for i in idx], loc="upper left", frameon=False, handlelength=2.2)
    ax.set_title("Rollout speed-up over S3R vs. number of GPUs", loc="left", fontweight="bold")
    save(fig, "fig1_speedup_vs_gpus")


# ---------------------------------------------------------------------------
# Figure 2: where a prompt's answers go. verl split vs dealt-in-turn (S3R) vs group-aware.
# All with draft length 6 speculation, so only placement differs.
# ---------------------------------------------------------------------------
def fig_placement():
    gs = [2, 4, 8, 16, 32]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.arange(len(gs))
    w = 0.34
    for i, m in enumerate([VERL_SPEC, GA]):
        for j, g in enumerate(gs):
            r = row(m, g)
            xpos = x[j] + (i - 0.5) * w
            if r is None:
                ax.text(xpos, -0.5, "not\nrun", ha="center", va="top", fontsize=8.5, color=INK2)
                continue
            ax.bar(xpos, r.mean_speedup_pct, width=w - 0.04, color=COLOR[m], edgecolor="white", lw=0,
                   label=LABEL[m] if j == 0 else None, zorder=3)
            ax.errorbar(xpos, r.mean_speedup_pct, yerr=r.se, color=INK, lw=1.0, capsize=2.5, zorder=4)
            v = r.mean_speedup_pct
            off = (r.se + 0.5) * (1 if v >= 0 else -1)
            ax.text(xpos, v + off, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=9, color=INK)
    ax.axhline(0, color=INK2, lw=1.2, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in gs])
    ax.set_xlabel("GPUs the batch is split over")
    ax.set_ylabel("Rollout speed-up vs S3R (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(-16, 14)
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], color=INK2, lw=1.2)); l.append("S3R (answers dealt to GPUs in turn) = 0")
    ax.legend(h, l, loc="upper left", frameon=False)
    ax.set_title("Answer placement matters (draft length 6 throughout)", loc="left", fontweight="bold")
    save(fig, "fig2_placement")


# ---------------------------------------------------------------------------
# Figure 3: per-batch results at 16 and 32 GPUs, and joint minus both independently
# within the same job.
# ---------------------------------------------------------------------------
def fig_batches():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    methods = [GA, AD, BOTH, JOINT]
    rng = np.random.default_rng(0)  # fixed jitter, reproducible
    for k, g in enumerate([16, 32]):
        for i, m in enumerate(methods):
            xc = k * (len(methods) + 1) + i
            d = runs[(runs.method == m) & (runs.gpus == g)]
            jit = rng.uniform(-0.17, 0.17, len(d))
            ax.scatter(xc + jit, d.speedup_pct, s=22, color=COLOR[m], alpha=0.75, lw=0, zorder=3)
            r = row(m, g)
            ax.errorbar(xc, r.mean_speedup_pct, yerr=r.se, fmt="_", ms=18, mew=2.4, color=INK,
                        elinewidth=1.4, capsize=0, zorder=4)
        ax.text(k * (len(methods) + 1) + 1.5, 24.5, f"{g} GPUs", ha="center", fontsize=10.5,
                fontweight="bold")
    ax.axhline(0, color=INK2, lw=1.2, zorder=1)
    ax.set_xticks([k * 5 + i for k in range(2) for i in range(4)])
    ax.set_xticklabels(["Group-\naware", "Adaptive", "Both\nindep.", "Joint"] * 2, fontsize=8.5)
    ax.set_xlim(-0.7, 8.7)
    ax.set_ylim(-4.5, 26.5)
    ax.set_ylabel("Rollout speed-up vs S3R (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Each dot is one batch; bar = mean ± SE", loc="left", fontsize=10.5, color=INK2)
    # panel b: joint - both independently, paired within the same job
    ax = axes[1]
    j = runs[runs.method == JOINT].set_index(["batch", "gpus"])
    b = runs[runs.method == BOTH].set_index(["batch", "gpus"])
    common = j.index.intersection(b.index)
    pairs = pd.DataFrame({"diff": j.loc[common, "speedup_pct"] - b.loc[common, "speedup_pct"],
                          "same": j.loc[common, "source"] == b.loc[common, "source"]}).reset_index()
    pairs = pairs[pairs.gpus.isin([16, 32]) & pairs.same]
    for k, g in enumerate([16, 32]):
        d = pairs[pairs.gpus == g]["diff"]
        jit = rng.uniform(-0.15, 0.15, len(d))
        ax.scatter(k + jit, d, s=22, color=COLOR[JOINT], alpha=0.75, lw=0, zorder=3)
        se = d.std(ddof=1) / np.sqrt(len(d))
        ax.errorbar(k, d.mean(), yerr=se, fmt="_", ms=18, mew=2.4, color=INK, elinewidth=1.4, zorder=4)
        ax.text(k, 4.6, f"{d.mean():+.1f} ± {se:.1f}\n(n={len(d)})", ha="center", fontsize=9)
    ax.axhspan(-3, 3, color="#efefef", zorder=0)
    ax.text(1.45, -2.8, "±3 pt: run-to-run\nnoise of S3R", fontsize=8, color=INK2, ha="right", va="bottom")
    ax.axhline(0, color=INK2, lw=1.2, zorder=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["16 GPUs", "32 GPUs"])
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(-4.5, 6.5)
    ax.set_ylabel("Joint − both independently (pts)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_title("Same job, paired", loc="left", fontsize=10.5, color=INK2)
    fig.suptitle("Per-batch spread at 16 and 32 GPUs", x=0.02, ha="left", fontweight="bold", fontsize=12)
    fig.tight_layout()
    save(fig, "fig3_per_batch")
    return pairs


# ---------------------------------------------------------------------------
# Figure 4: why speculate at all. S3R speed-up over plain verl (no speculation).
# Measured at 1 GPU; simulated (cost model) at 2-32 GPUs -> hollow markers, dashed.
# ---------------------------------------------------------------------------
def fig_plain():
    d = runs[runs.method == PLAIN].copy()
    d["s3r_over_plain"] = (d.method_seconds / d.s3r_seconds - 1) * 100
    agg = d.groupby(["gpus", "kind"]).s3r_over_plain.agg(["mean", "std", "count"]).reset_index()
    agg["se"] = agg["std"] / np.sqrt(agg["count"])
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    c = "#257de0"
    sim = agg[agg.kind == "simulated"]; mea = agg[agg.kind == "measured"]
    ax.plot([mea.gpus.iloc[0]] + list(sim.gpus), [mea["mean"].iloc[0]] + list(sim["mean"]),
            color=c, lw=1.8, ls=(0, (4, 3)), zorder=2)
    ax.errorbar(sim.gpus, sim["mean"], yerr=sim.se, fmt="o", ms=7, mfc="white", mec=c, mew=1.8,
                color=c, capsize=3, zorder=3, label="Simulated (cost model)")
    ax.errorbar(mea.gpus, mea["mean"], yerr=mea.se, fmt="o", ms=7, color=c, mec="white", mew=1.0,
                capsize=3, zorder=3, label="Measured on GPU")
    for _, r in agg.iterrows():
        ax.text(r.gpus, r["mean"] + 6, f"{r['mean']:+.0f}%", ha="center", fontsize=9.5)
    ax.axhline(0, color=INK2, lw=1.2, zorder=1)
    ax.text(1.0, 2, "plain verl (no speculation)", color=INK2, fontsize=9, va="bottom")
    style_axis(ax)
    ax.set_xlim(0.8, 40)
    ax.set_ylim(-12, 112)
    ax.set_ylabel("S3R speed-up over plain verl (%)")
    ax.legend(loc="upper right", frameon=False)
    ax.set_title("Speculation pays most when GPUs hold many answers", loc="left", fontweight="bold")
    save(fig, "fig4_s3r_vs_plain_verl")
    return agg


if __name__ == "__main__":
    fig_speedup()
    fig_placement()
    pairs = fig_batches()
    agg = fig_plain()
    print(pairs.groupby("gpus")["diff"].describe())
    print(agg)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


# ---------------------------------------------------------------------------
# Figure 1 v2: Figure 1 plus the two other baselines as grey reference lines.
#   - SparseSpec with verl's default placement (draft 6, all of a prompt's answers on one GPU): measured 2-16 GPUs
#   - plain verl (no speculation, verl placement): measured at 1 GPU, simulated 2-32 GPUs (hollow)
# broken=True: lower panel carries plain verl's large negative values so the methods stay readable.
# ---------------------------------------------------------------------------
BASE_SS, BASE_PLAIN = "#4d4d4d", "#9a9a9a"


def _methods(ax, labels=True):
    dodge = {AD: -0.09, GA: -0.03, BOTH: 0.03, JOINT: 0.09}
    for m in [AD, GA, BOTH, JOINT]:
        xs, ys, es = [], [], []
        for g in GPUS:
            r = row(m, g)
            if r is None:
                continue
            xs.append(g * 2 ** dodge[m]); ys.append(r.mean_speedup_pct); es.append(r.se)
        ax.errorbar(xs, ys, yerr=es, color=COLOR[m], marker=MARKER[m], ms=7 if m == JOINT else 6,
                    lw=2.4 if m == JOINT else 1.8, elinewidth=1.2, capsize=3, mec="white", mew=1.0,
                    zorder=4 if m == JOINT else 3, label=LABEL[m] if labels else None)


def _baselines(ax, labels=True, plain=True):
    # SparseSpec, verl placement (measured)
    # At 1 GPU placement cannot matter, so SparseSpec with verl placement is S3R itself (0 by definition).
    gs = [1] + [g for g in GPUS if row(VERL_SPEC, g) is not None]
    ys = [0.0] + [row(VERL_SPEC, g).mean_speedup_pct for g in gs[1:]]
    es = [0.0] + [row(VERL_SPEC, g).se for g in gs[1:]]
    ax.errorbar(gs, ys, yerr=es, color=BASE_SS, ls=(0, (5, 2.5)), lw=1.5, marker="v", ms=6, mec="white",
                mew=0.8, elinewidth=1.0, capsize=2.5, zorder=2,
                label="SparseSpec, verl placement" if labels else None)
    # plain verl: filled where measured, hollow where simulated
    # plain verl: simulated points only (2-32 GPUs); the 1-GPU measured point is left off for clarity
    if not plain:
        return [], []
    # one line; the 1-GPU point is measured (filled), 2-32 simulated (hollow) -- said in the caption
    gs = [g for g in GPUS if row(PLAIN, g) is not None]
    ys = [row(PLAIN, g).mean_speedup_pct for g in gs]
    ax.plot(gs, ys, color=BASE_PLAIN, ls=(0, (1.5, 2)), lw=1.8, zorder=2)
    for g, y in zip(gs, ys):
        sim = row(PLAIN, g).kind == "simulated"
        ax.plot(g, y, marker="o", ms=6, color=BASE_PLAIN, mfc="white" if sim else BASE_PLAIN, mew=1.6, zorder=2)
    if labels:
        from matplotlib.lines import Line2D
        return [Line2D([], [], color=BASE_PLAIN, ls=(0, (1.5, 2)), lw=1.8, marker="o", mfc="white", mew=1.6,
                       ms=6)], ["plain verl, no speculation (simulated)"]


def fig_speedup_baselines(broken=True, plain=True):
    if broken:
        fig, (ax, axb) = plt.subplots(2, 1, figsize=(6.8, 5.6), sharex=True,
                                      gridspec_kw={"height_ratios": [3.2, 1], "hspace": 0.06})
        axes = [ax, axb]
    else:
        fig, ax = plt.subplots(figsize=(6.8, 5.6 if plain else 4.8)); axes = [ax]
    for i, a in enumerate(axes):
        _methods(a, labels=(i == 0))
        extra = _baselines(a, labels=(i == 0), plain=plain)
        if i == 0:
            hp, lp = extra
        a.axhline(0, color=INK2, lw=1.2, zorder=1)
        style_axis(a, xlabel=(a is axes[-1]))
        a.set_xlim(0.8, 70)
    if broken:
        ax.set_ylim(-14, 18.5); axb.set_ylim(-52, -18)
        ax.spines["bottom"].set_visible(False); ax.tick_params(bottom=False)
        d = 0.012  # diagonal break marks
        kw = dict(color=INK2, clip_on=False, lw=1)
        ax.plot((-d, d), (-d * 3, d * 3), transform=ax.transAxes, **kw)
        axb.plot((-d, d), (1 - d * 9, 1 + d * 9), transform=axb.transAxes, **kw)
        fig.supylabel("Rollout speed-up vs S3R (%)", x=0.035, fontsize=11)
    else:
        ax.set_ylabel("Rollout speed-up vs S3R (%)")
        if plain:
            ax.set_ylim(-50, 18.5); ax.set_yticks(range(-50, 20, 10))
        else:
            ax.set_ylim(-14, 18.5); ax.set_yticks(range(-10, 20, 5))
    ax.text(1.0, 0.5, "S3R baseline", color=INK2, fontsize=9, va="bottom")
    # direct labels at 32 GPUs, pushed apart so they never overlap (min gap 1.9 pts)
    ys, prev = {}, None
    for m in sorted([JOINT, BOTH, AD, GA], key=lambda m: -row(m, 32).mean_speedup_pct):
        y = row(m, 32).mean_speedup_pct
        ys[m] = y if prev is None else min(y, prev - (1.9 if (broken or not plain) else 2.8))
        prev = ys[m]
    for m in [JOINT, BOTH, AD, GA]:
        r = row(m, 32)
        ax.text(32 * 2 ** 0.22, ys[m], f"{r.mean_speedup_pct:+.1f}%",
                color=COLOR[m] if False else INK, fontsize=9.5, va="center",
                fontweight="bold" if m == JOINT else "normal")
    h, l = ax.get_legend_handles_labels()
    order = [LABEL[m] for m in [JOINT, BOTH, GA, AD]] + ["SparseSpec, verl placement"]
    hh = [h[l.index(x)] for x in order] + hp
    ll = order + lp
    if True:
        fig.legend(hh, ll, loc="upper left", bbox_to_anchor=(0.1, 0.035 if plain else -0.005), frameon=False,
                   handlelength=2.4, fontsize=9, ncol=2, columnspacing=1.5)
    else:
        ax.legend(hh, ll, loc="upper left", frameon=False, handlelength=2.4, fontsize=8.8)
    ax.set_title("Speed-up over S3R and other baselines by GPU count", loc="left", fontweight="bold")
    save(fig, "fig1_speedup_with_baselines" + ("_broken" if broken else "") + ("" if plain else "_no_plain_verl"))


# ---------------------------------------------------------------------------
# Figure 1 v3: SparseSpec with verl's placement as the 0 line.
# Per batch: speed-up vs SparseSpec = (1 + m) / (1 + v) - 1, where m is the method's speed-up vs S3R and
# v is SparseSpec-verl's speed-up vs S3R for the same batch and GPU count (both ratios to S3R, chained).
# S3R itself is 1 / (1 + v) - 1. At 1 GPU placement cannot matter, so v = 0 there.
# SparseSpec-verl was not run at 32 GPUs, so the figure stops at 16.
# ---------------------------------------------------------------------------
def fig_speedup_vs_sparsespec():
    v = runs[runs.method == VERL_SPEC].set_index(["batch", "gpus"]).speedup_pct
    gs = [1, 2, 4, 8, 16]

    def series(m):
        out = []
        for g in gs:
            if m == "S3R":
                d = v[v.index.get_level_values("gpus") == g]
                vals = (1 / (1 + d / 100) - 1) * 100 if g > 1 else pd.Series([0.0])
            else:
                d = runs[(runs.method == m) & (runs.gpus == g)].set_index(["batch", "gpus"]).speedup_pct
                if g > 1:
                    common = d.index.intersection(v.index)
                    vals = ((1 + d.loc[common] / 100) / (1 + v.loc[common] / 100) - 1) * 100
                else:
                    vals = d
            if len(vals) == 0:
                continue
            se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
            out.append((g, vals.mean(), se, len(vals)))
        return out

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    dodge = {AD: -0.09, GA: -0.03, BOTH: 0.03, JOINT: 0.09, "S3R": 0.0}
    res = {}
    s = series("S3R"); res["S3R"] = s
    ax.errorbar([x[0] for x in s], [x[1] for x in s], yerr=[x[2] for x in s], color="#666666",
                ls=(0, (5, 2.5)), lw=1.5, marker="s", ms=5, mec="white", mew=0.8, elinewidth=1.0, capsize=2.5,
                zorder=2, label="S3R baseline")
    for m in [AD, GA, BOTH, JOINT]:
        s = series(m); res[m] = s
        ax.errorbar([x[0] * 2 ** dodge[m] for x in s], [x[1] for x in s], yerr=[x[2] for x in s],
                    color=COLOR[m], marker=MARKER[m], ms=7 if m == JOINT else 6, lw=2.4 if m == JOINT else 1.8,
                    elinewidth=1.2, capsize=3, mec="white", mew=1.0, zorder=4 if m == JOINT else 3, label=LABEL[m])
    ax.axhline(0, color=BASE_SS, lw=1.2, zorder=1)
    ax.text(17, -0.4, "SparseSpec, verl placement = 0", color=BASE_SS, fontsize=9, va="top", ha="right")
    ax.set_xscale("log", base=2); ax.set_xticks(gs); ax.set_xticklabels([str(g) for g in gs]); ax.minorticks_off()
    ax.set_xlim(0.8, 26)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("GPUs the batch is split over")
    ax.set_ylabel("Rollout speed-up vs SparseSpec (%)")
    # direct labels at 16 GPUs, pushed apart
    ys, prev = {}, None
    for m in sorted([JOINT, GA, "S3R"], key=lambda m: -res[m][-1][1]):  # adaptive/both ~ joint at 16
        y = res[m][-1][1]; ys[m] = y if prev is None else min(y, prev - 1.6); prev = ys[m]
    for m in ys:
        ax.text(16 * 2 ** 0.2, ys[m], f"{res[m][-1][1]:+.1f}%", fontsize=9.5, va="center", color=INK,
                fontweight="bold" if m == JOINT else "normal")
    h, l = ax.get_legend_handles_labels()
    order = [LABEL[m] for m in [JOINT, BOTH, GA, AD]] + ["S3R baseline"]
    fig.legend([h[l.index(x)] for x in order], order, loc="upper left", bbox_to_anchor=(0.1, -0.005),
               frameon=False, handlelength=2.4, fontsize=9, ncol=2, columnspacing=1.5)
    ax.set_title("Speed-up over SparseSpec (verl placement) by GPU count", loc="left", fontweight="bold")
    save(fig, "fig1_speedup_vs_sparsespec")
    return res
