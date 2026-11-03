# C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/analysis/finetune_eval/f2_figures.py [--name _sub02-05]
"""
Figures for F2 (inputs: f2/f2_per_decision.csv, f2/f2_pooled.csv; outputs in f2/figures/):
  f2_timeline.png         per session and model: effect of a finetune at every block in session order, fired (filled) vs skipped (open)
  f2_fired_vs_skipped.png per model: per-decision effects and the pooled effect (95% CI) of fired and skipped blocks
  f2_gate_inputs.png      effect vs the gate's inputs (errors in the block, run accuracy) and the parent's accuracy on the previous 24 trials
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import f2_analyze as A
from wald_sprt_explainer import SURFACE, INK, INK2, MUTED, GRID, MODEL_COLOR, style, header

OUT = os.path.join(A.OUT, "figures")
FIRED_C, SKIP_C = "#1baf7a", "#6250d6"


def fig_timeline(df, out):
    panels = [(s, m) for s in df.session.unique() for m in "AB" if len(df[(df.session == s) & (df.model == m)])]
    widths = [max(3.5, 0.11 * len(df[(df.session == s) & (df.model == m)]) + 1) for s, m in panels]
    fig, axes = plt.subplots(1, len(panels), figsize=(sum(widths) + 1.2, 4.9), gridspec_kw={"width_ratios": widths}, squeeze=False, sharey=True)
    for ax, (s, m) in zip(axes[0], panels):
        g = df[(df.session == s) & (df.model == m)].sort_values("d")
        seeds = g[[f"all_effect_s{i}" for i in range(5)]].to_numpy()
        ax.axhline(0, color=INK, lw=0.8)
        ax.vlines(g.d, seeds.min(1), seeds.max(1), color=GRID, lw=1.4, zorder=1)
        f, k = g[g.fired == 1], g[g.fired == 0]
        ax.scatter(k.d, k.all_effect, s=26, facecolor=SURFACE, edgecolor=SKIP_C, lw=1.2, zorder=3, label="skipped by the gate")
        ax.scatter(f.d, f.all_effect, s=28, color=FIRED_C, zorder=4, label="fired by the gate")
        for r, h in g.groupby("run"):
            if r != g.run.min():
                ax.axvline(h.d.min() - 0.5, color=MUTED, lw=0.7, ls=":")
            ax.text(h.d.mean(), 0.33, f"run {r}", ha="center", fontsize=7.5, color=MUTED)
        ax.set_ylim(-0.35, 0.37)
        ax.set_title(f"{s} {m}: fired {len(f)}, skipped {len(k)}", fontsize=10)
        ax.set_xlabel("block (session order)")
    axes[0, 0].set_ylabel("child - parent accuracy (next 48 trials)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, fontsize=8.5, bbox_to_anchor=(0.99, 0.9))
    header(fig, "F2: what a finetune would have done at every block, fired or not",
           "Dot = 5-seed mean effect of a counterfactual V0 finetune (H4-correct trials) of the checkpoint the model had at that block; bar = seed range.\n"
           "Each dot is judged on the 48 trials after its block, so neighbouring dots share most trials. One dot has ~6 pp of test-trial noise.")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.78, bottom=0.12, wspace=0.06)
    fig.savefig(os.path.join(out, "f2_timeline.png"), dpi=140)
    plt.close(fig)


def fig_fired_vs_skipped(df, pool, out):
    groups = [("A", ("A",)), ("B", ("B",)), ("A+B", ("A", "B"))]
    fig, axes = plt.subplots(len(groups), 1, figsize=(9.5, 7.2), sharex=True)
    rng = np.random.default_rng(1)
    for ax, (g, models) in zip(axes, groups):
        d = df[df.model.isin(models)]
        p = pool[(pool.group == g) & (pool.scope == "all blocks") & (pool.subset == "all")]
        ax.axvline(0, color=INK, lw=0.8)
        for li, (fired, lab, col) in enumerate(((1, "fired", FIRED_C), (0, "skipped", SKIP_C))):
            h = d[d.fired == fired]
            ax.scatter(h.all_effect, li + rng.uniform(-0.22, 0.22, len(h)), s=14, color=col, alpha=0.45, lw=0)
            if len(p):
                r = p.iloc[0]
                e, lo, hi = (r.eff_fired, r.ci_fired_lo, r.ci_fired_hi) if fired else (r.eff_skipped, r.ci_skipped_lo, r.ci_skipped_hi)
                if not np.isnan(e):
                    ax.errorbar([e], [li], xerr=[[max(e - lo, 0) if not np.isnan(lo) else 0], [max(hi - e, 0) if not np.isnan(hi) else 0]], fmt="D", color=INK,
                                ms=6, lw=1.6, capsize=3, zorder=4)
                    ax.text(0.99, li, f"{lab}: n {len(h)}, {e:+.3f} [{lo:+.3f}, {hi:+.3f}]", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8)
        if len(p):
            r = p.iloc[0]
            ax.text(0.99, 1.62, f"fired - skipped {r['diff']:+.3f} [{r.ci_diff_lo:+.3f}, {r.ci_diff_hi:+.3f}]", transform=ax.get_yaxis_transform(), ha="right",
                    fontsize=8.5, color=INK, fontweight="semibold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["fired", "skipped"])
        ax.set_ylim(1.9, -0.6)
        ax.grid(axis="y", visible=False)
        ax.set_ylabel(g, rotation=0, labelpad=22, fontsize=11, va="center")
        ax.set_xlim(-0.3, 0.3)
    axes[-1].set_xlabel("child - parent accuracy on the next 48 trials")
    header(fig, "F2: does the gate fire where a finetune helps? Fired vs skipped blocks",
           "Dots = decisions (5-seed mean effect); diamond = pooled effect (trial-weighted) with a 95% CI over decisions. A good gate: fired > 0 and\n"
           "skipped <= 0. Windows of neighbouring blocks overlap, so the CIs are too narrow.")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.85, bottom=0.08, hspace=0.25)
    fig.savefig(os.path.join(out, "f2_fired_vs_skipped.png"), dpi=140)
    plt.close(fig)


def binned(x, y, n, bins):
    x = np.asarray(x, float)
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        i = np.flatnonzero((x >= lo) & (x < hi))
        if len(i):
            out.append((x[i].mean(), A.pooled(y[i], n[i]), len(i)))
    return out


def fig_gate_inputs(df, out):
    d = df[df.is_cal == 0]
    cols = [("errors", "errors in the block (of 4)", None), ("run_acc", "run accuracy at the decision", A.RUN_ACC_BINS),
            ("parent_prev_acc", "parent accuracy, previous 24 trials", A.PREV_BINS)]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)
    rng = np.random.default_rng(3)
    for ax, (col, lab, bins) in zip(axes, cols):
        ax.axhline(0, color=INK, lw=0.8)
        for m in "AB":
            g = d[d.model == m]
            x = g[col].to_numpy(float) + (rng.uniform(-0.12, 0.12, len(g)) if col == "errors" else 0)
            ax.scatter(x, g.all_effect, s=np.where(g.fired == 1, 26, 18), facecolor=np.where(g.fired == 1, MODEL_COLOR[m], SURFACE), edgecolor=MODEL_COLOR[m],
                       lw=1.0, alpha=0.7, label=f"{m} (filled = fired)")
        y, n = d.all_effect.to_numpy(), d.all_n.to_numpy()
        if col == "errors":
            pts = [(e, A.pooled(y[d.errors == e], n[d.errors == e]), int((d.errors == e).sum())) for e in range(5) if (d.errors == e).any()]
        else:
            pts = binned(d[col].to_numpy(), y, n, bins)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-D", color=INK, ms=5, lw=1.4, label="pooled mean (A+B)")
        for px, py, pn in pts:
            ax.text(px, 0.31, f"n={pn}", ha="center", fontsize=7, color=MUTED)
        if col == "run_acc":
            ax.axvline(A.CF.THRESHOLD, color=INK2, lw=1, ls="--")
            ax.text(A.CF.THRESHOLD - 0.01, -0.33, "gate fires left of 0.75\n(if the block has an error)", ha="right", fontsize=7.5, color=INK2)
        if col == "errors":
            ax.text(0.5, -0.33, "gate needs >= 1", ha="center", fontsize=7.5, color=INK2)
        ax.set_xlabel(lab)
        ax.set_ylim(-0.35, 0.35)
    axes[0].set_ylabel("child - parent accuracy (next 48 trials)")
    axes[0].legend(fontsize=8, loc="lower right")
    header(fig, "F2: do the gate's inputs predict whether a finetune helps? (4-trial blocks; the calibration block is left out)",
           "If the gate's logic holds, the black line should rise with errors and fall with accuracy. Points = decisions (5-seed mean effect), filled = the gate fired.")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.12, wspace=0.06)
    fig.savefig(os.path.join(out, "f2_gate_inputs.png"), dpi=140)
    plt.close(fig)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="", help="suffix of f2_analyze's outputs; figures go to figures<name>/")
    args = ap.parse_args(argv)
    out = OUT + args.name
    os.makedirs(out, exist_ok=True)
    style()
    df = pd.read_csv(os.path.join(A.OUT, f"f2_per_decision{args.name}.csv"))
    pool = pd.read_csv(os.path.join(A.OUT, f"f2_pooled{args.name}.csv"))
    fig_timeline(df, out)
    fig_fired_vs_skipped(df, pool, out)
    fig_gate_inputs(df, out)


if __name__ == "__main__":
    main()
