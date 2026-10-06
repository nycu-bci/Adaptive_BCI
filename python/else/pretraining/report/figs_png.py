"""Matplotlib versions of the report figures (white background PNGs for slides); used by build_report.py."""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

BLUE, ORANGE, AQUA, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#c98a00"
INK, INK2, GRID, BAND = "#11151a", "#47505c", "#e1e4e9", "#e6edf7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def procedure(dec, base_tag, out_dir):
    stages = [("stage1_baseline", "1 Baseline\nseeds", "seeds"), ("stage2_architecture", "2 Architecture", "all"),
              ("stage3_lr_batch", "3 lr × batch", "all"), ("stage4_regularization", "4 Regularization", "all"),
              ("stage5_stride", "5 Stride", "all")]
    base = dec["stage1_baseline"]["winner"]["val_mean"] * 100
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axhspan(base, base + 0.5, color=BAND, zorder=0)
    ax.axhline(base, color=BLUE, lw=1.4, zorder=1, label=f"Baseline {base:.2f}")
    ax.axhline(base + 0.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(4.45, base + 0.53, f"baseline + 0.5 = needed to win ({base + 0.5:.2f})", ha="right", va="bottom",
            fontsize=9, color=INK2)
    for i, (key, name, field) in enumerate(stages):
        items = sorted(dec[key][field], key=lambda x: x["val_mean"])
        n = len(items)
        for j, it in enumerate(items):
            off = (j - (n - 1) / 2) * min(0.055, 0.8 / max(n, 1))
            is_base = it["tag"] == base_tag or key == "stage1_baseline"
            ax.scatter(i + off, it["val_mean"] * 100, s=46, color=BLUE if is_base else ORANGE,
                       edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_xticks(range(len(stages)), [s[1] for s in stages])
    ax.set_xlim(-0.5, len(stages) - 0.5)
    ax.set_ylim(56, 59.5)
    ax.set_ylabel("Validation accuracy (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.scatter([], [], s=46, color=BLUE, label="Baseline recipe")
    ax.scatter([], [], s=46, color=ORANGE, label="Challenger")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title("Validation accuracy of every setting, by stage", loc="left", fontsize=12, color=INK, fontweight="bold")
    _save(fig, "fig1_procedure_stages.png", out_dir)


def grid(dec, base_tag, parse_tag, out_dir):
    d = dec["stage3_lr_batch"]["all"]
    lrs = ["3e-3", "1e-3", "3e-4", "1e-4", "3e-5"]
    bss = ["64", "128", "256"]
    cell = {(parse_tag(x["tag"])["lr"], parse_tag(x["tag"])["bs"]): x for x in d}
    M = np.array([[cell[(lr, b)]["val_mean"] * 100 for b in bss] for lr in lrs])
    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.imshow(M, cmap="Blues", vmin=M.min() - 0.3, vmax=M.max() + 0.1, aspect="auto")
    for i, lr in enumerate(lrs):
        for j, b in enumerate(bss):
            it = cell[(lr, b)]
            col = "white" if (M[i, j] - M.min()) / (M.max() - M.min()) > 0.6 else INK
            star = " ★" if it["tag"] == base_tag else ""
            ax.text(j, i - 0.12, f"{M[i, j]:.2f}{star}", ha="center", va="center", fontsize=11, fontweight="bold", color=col)
            ax.text(j, i + 0.22, f"test {it['test_mean'] * 100:.2f}", ha="center", va="center", fontsize=8.5, color=col)
    ax.set_xticks(range(3), [f"batch {b}" for b in bss])
    ax.set_yticks(range(5), [f"lr {lr}" for lr in lrs])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Stage 3: validation accuracy (%) by learning rate and batch", loc="left", fontsize=12,
                 color=INK, fontweight="bold")
    _save(fig, "fig2_lr_batch_grid.png", out_dir)


def subjects(rows, base_tag, out_dir):
    rs = {r["subject"]: r for r in rows if r["setting"] == base_tag and r["role"] == "test"}
    subs = sorted(rs, key=lambda s: -rs[s]["acc"])
    colors = {"HIGH": BLUE, "LOW": ORANGE, "LH": AQUA, "HL": GOLD}
    names = {"HIGH": "HIGH (both sessions above median)", "LOW": "LOW (both below)",
             "LH": "LH (low s1 → high s2)", "HL": "HL (high s1 → low s2)"}
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(subs))
    ax.bar(x, [rs[s]["acc"] * 100 - 40 for s in subs], bottom=40, width=0.72,
           color=[colors[rs[s]["group"]] for s in subs], zorder=2)
    ax.scatter(x, [rs[s]["trial_acc"] * 100 for s in subs], marker="_", s=180, color=INK, linewidths=2.2, zorder=3)
    ax.axhline(50, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(x, subs)
    ax.set_ylim(40, 90)
    ax.set_xlabel("Test subject (sorted by window accuracy)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles = [Patch(color=colors[g], label=names[g]) for g in ["HIGH", "LOW", "LH", "HL"]]
    handles += [Line2D([], [], color=INK, lw=0, marker="_", markersize=14, markeredgewidth=2.2, label="Trial accuracy"),
                Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)), label="Chance 50%")]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5, ncol=2)
    ax.set_title("Final recipe on each test subject (bars: window accuracy)", loc="left", fontsize=12,
                 color=INK, fontweight="bold")
    _save(fig, "fig3_test_subjects.png", out_dir)


def group_pool(means, out_dir):
    lrs = ["3e-3", "1e-3", "3e-4", "1e-4", "3e-5"]
    pools = [("ALL", BLUE, "o"), ("HIGH", ORANGE, "s"), ("RAND", GOLD, "D"), ("LOW", AQUA, "^")]
    label = {"RAND": "RANDOM (same size as HIGH)", "ALL": "ALL (19 training subjects)"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(lrs))
    for p, c, mk in pools:
        ax.plot(x, [means[(p, lr)] for lr in lrs], color=c, marker=mk, ms=7, lw=2, label=label.get(p, p),
                markeredgecolor="white")
    ax.set_xticks(x, lrs)
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Test subject accuracy (%)")
    ax.set_ylim(49.5, 58.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="lower right", ncol=2)
    ax.set_title("Accuracy on the unseen test subject, by training pool", loc="left", fontsize=12,
                 color=INK, fontweight="bold")
    _save(fig, "fig4_training_pool.png", out_dir)
