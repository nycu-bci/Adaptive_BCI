"""
從結果檔產生 Phase 1 報告 (HTML，互動式 SVG 圖) 並輸出 PNG 版本的圖到 procedure/figures/。

用法：python python/else/pretraining/report/build_report.py
輸出：python/else/pretraining/report/phase1_report.html
"""
import os
import sys
import csv
import glob
import json
import html

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
EXP = f"{PY}/Aden/pretrained_result/experiments"
PROC = f"{EXP}/procedure"
sys.path.insert(0, HERE)
import figs_png

dec = json.load(open(f"{PROC}/decisions.json"))
proto = json.load(open(f"{PROC}/protocol.json"))
groups = json.load(open(f"{EXP}/group_pool/groups.json"))
rows = list(csv.DictReader(open(f"{PROC}/results.csv")))
for r in rows:
    r["acc"] = float(r["acc"])
    r["trial_acc"] = float(r["trial_acc"]) if r["trial_acc"] else None
BASE = dec["stage1_baseline"]["winner"]["tag"]


def pct(x, d=2):
    return f"{x * 100:.{d}f}"


def esc(s):
    return html.escape(str(s))


def signed(x, d=2):
    return f"{x * 100:+.{d}f}".replace("-", "−")


def parse_tag(t):
    p = t.split("_")
    return dict(model=p[0], lr=p[1][2:], bs=p[2][2:], do=p[3][2:], wd=p[4][2:], st=p[5][2:], seed=p[6][1:])


def label(t, show_seed=False):
    s = parse_tag(t)
    bits = [s["model"], f"lr {s['lr']}", f"batch {s['bs']}"]
    if s["do"] != "def": bits.append(f"dropout {s['do']}")
    if s["wd"] != "0": bits.append(f"weight decay {s['wd']}")
    if s["st"] != "100": bits.append(f"stride {s['st']}")
    if show_seed: bits.append(f"seed {s['seed']}")
    return " · ".join(bits)


def test_by_group(t):
    rs = [r for r in rows if r["setting"] == t and r["role"] == "test"]
    return {g: float(np.mean([r["acc"] for r in rs if r["group"] == g])) for g in ["HIGH", "LOW", "LH", "HL"]}


def table(head, body, num=(), cls=""):
    th = "".join(f'<th class="n">{h}</th>' if i in num else f"<th>{h}</th>" for i, h in enumerate(head))
    trs = []
    for row in body:
        rc = ""
        if isinstance(row, tuple) and len(row) == 2 and isinstance(row[0], list) and isinstance(row[1], str):
            row, rc = row[0], row[1].removeprefix("cls:")
        tds = "".join(f'<td class="n">{c}</td>' if i in num else f"<td>{c}</td>" for i, c in enumerate(row))
        trs.append(f'<tr class="{rc}">{tds}</tr>')
    return f'<div class="tbl {cls}"><table><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


def pill(kind):
    names = {"main": "Main result", "support": "Supporting", "history": "History", "superseded": "Superseded",
             "paused": "Paused", "check": "Sanity check"}
    return f'<span class="pill {kind}">{names[kind]}</span>'


# ---------------------------------------------------------------- interactive SVG figures (theme tokens)
def fig_procedure():
    stages = [("stage1_baseline", "1 Baseline seeds", "seeds"), ("stage2_architecture", "2 Architecture", "all"),
              ("stage3_lr_batch", "3 lr × batch", "all"), ("stage4_regularization", "4 Regularization", "all"),
              ("stage5_stride", "5 Stride", "all")]
    W, H, L, R, T, B = 900, 380, 64, 24, 24, 56
    lo, hi = 56.0, 59.5
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    colw = (W - L - R) / len(stages)
    base = dec["stage1_baseline"]["winner"]["val_mean"] * 100
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="f1t"><title id="f1t">Validation accuracy of every setting, by stage</title>']
    for v in np.arange(56.0, 59.51, 0.5):
        out.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
                   f'<text class="tick" x="{L-8}" y="{y(v)+4:.1f}" text-anchor="end">{v:.1f}</text>')
    out.append(f'<rect class="band" x="{L}" y="{y(base+0.5):.1f}" width="{W-L-R}" height="{y(base)-y(base+0.5):.1f}"/>')
    out.append(f'<line class="refsolid" x1="{L}" x2="{W-R}" y1="{y(base):.1f}" y2="{y(base):.1f}"/>')
    out.append(f'<line class="ref" x1="{L}" x2="{W-R}" y1="{y(base+0.5):.1f}" y2="{y(base+0.5):.1f}"/>')
    out.append(f'<text class="reftxt" x="{W-R-4}" y="{y(base+0.5)-6:.1f}" text-anchor="end">baseline + 0.5 = needed to win ({base+0.5:.2f})</text>')
    out.append(f'<text class="reftxt" x="{L+6}" y="{y(base)+15:.1f}" text-anchor="start">baseline {base:.2f}</text>')
    for i, (key, name, field) in enumerate(stages):
        cx = L + colw * (i + 0.5)
        out.append(f'<text class="lab" x="{cx:.1f}" y="{H-B+22}" text-anchor="middle">{name}</text>')
        items = dec[key][field]
        n = len(items)
        for j, it in enumerate(sorted(items, key=lambda x: x["val_mean"])):
            off = (j - (n - 1) / 2) * min(9, (colw - 30) / max(n, 1))
            v = it["val_mean"] * 100
            c = "d1" if (it["tag"] == BASE or key == "stage1_baseline") else "d2"
            out.append(f'<circle class="{c}" cx="{cx+off:.1f}" cy="{y(v):.1f}" r="5.5"><title>{esc(label(it["tag"], key=="stage1_baseline"))}: validation {v:.2f}%, test {it["test_mean"]*100:.2f}%</title></circle>')
    out.append(f'<text class="tick" x="16" y="{T+(H-T-B)/2:.1f}" transform="rotate(-90 16 {T+(H-T-B)/2:.1f})" text-anchor="middle">Validation accuracy (%)</text>')
    out.append("</svg>")
    return "".join(out)


def fig_grid():
    d = dec["stage3_lr_batch"]["all"]
    lrs = ["3e-3", "1e-3", "3e-4", "1e-4", "3e-5"]; bss = ["64", "128", "256"]
    val = {(parse_tag(x["tag"])["lr"], parse_tag(x["tag"])["bs"]): x for x in d}
    vals = [x["val_mean"] * 100 for x in d]
    lo, hi = min(vals), max(vals)
    W, H, L, T, cw, ch = 560, 300, 90, 40, 140, 46
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="f2t"><title id="f2t">Stage 3 validation accuracy for each learning rate and batch size</title>']
    for j, b in enumerate(bss):
        out.append(f'<text class="lab b" x="{L + cw*j + cw/2}" y="{T-14}" text-anchor="middle">batch {b}</text>')
    for i, lr in enumerate(lrs):
        out.append(f'<text class="lab" x="{L-12}" y="{T + ch*i + ch/2 + 4}" text-anchor="end">lr {lr}</text>')
        for j, b in enumerate(bss):
            it = val[(lr, b)]
            v = it["val_mean"] * 100
            k = (v - lo) / (hi - lo) if hi > lo else 0
            step = min(4, int(k * 5))
            win = it["tag"] == BASE
            out.append(f'<rect class="heat h{step}" x="{L + cw*j + 2}" y="{T + ch*i + 2}" width="{cw-4}" height="{ch-4}" rx="3"><title>{esc(label(it["tag"]))}: validation {v:.2f}%, test {it["test_mean"]*100:.2f}%</title></rect>')
            out.append(f'<text class="cellv{" hi" if step >= 3 else ""}" x="{L + cw*j + cw/2}" y="{T + ch*i + ch/2 + 1}" text-anchor="middle">{v:.2f}{" ★" if win else ""}</text>'
                       f'<text class="cells{" hi" if step >= 3 else ""}" x="{L + cw*j + cw/2}" y="{T + ch*i + ch/2 + 15}" text-anchor="middle">test {it["test_mean"]*100:.2f}</text>')
    out.append("</svg>")
    return "".join(out)


def group_pool_means():
    data = {}
    for r in csv.DictReader(open(f"{EXP}/group_pool/results.csv")):
        fam = "RAND" if r["pool"].startswith("RAND") else r["pool"]
        data.setdefault((fam, r["lr"], r["test"]), []).append(float(r["test_acc"]))
    lrs = ["3e-3", "1e-3", "3e-4", "1e-4", "3e-5"]
    return {(p, lr): np.mean([np.mean(v) for (pp, l, t), v in data.items() if pp == p and l == lr]) * 100
            for p in ["ALL", "HIGH", "RAND", "LOW"] for lr in lrs}


def fig_group_pool(means):
    lrs = ["3e-3", "1e-3", "3e-4", "1e-4", "3e-5"]
    pools = [("ALL", "d1", "w1"), ("HIGH", "d2", "w2"), ("RAND", "d4", "w4"), ("LOW", "d3", "w3")]
    W, H, L, R, T, B = 640, 300, 56, 90, 20, 44
    lo, hi = 51, 58.5
    x = lambda i: L + i * (W - L - R) / (len(lrs) - 1)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="f3t"><title id="f3t">Mean accuracy on the unseen test subject, by training pool and learning rate</title>']
    for v in range(52, 59, 2):
        out.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L-8}" y="{y(v)+4:.1f}" text-anchor="end">{v}</text>')
    for i, lr in enumerate(lrs):
        out.append(f'<text class="tick" x="{x(i):.1f}" y="{H-B+20}" text-anchor="middle">{lr}</text>')
    out.append(f'<text class="lab" x="{(L+W-R)/2:.1f}" y="{H-6}" text-anchor="middle">Learning rate</text>')
    for p, dc, wc in pools:
        pts = " ".join(f"{x(i):.1f},{y(means[(p, lr)]):.1f}" for i, lr in enumerate(lrs))
        out.append(f'<polyline class="{wc}" fill="none" points="{pts}"/>')
        for i, lr in enumerate(lrs):
            out.append(f'<circle class="{dc}" cx="{x(i):.1f}" cy="{y(means[(p, lr)]):.1f}" r="5"><title>{p} pool, lr {lr}: {means[(p, lr)]:.2f}%</title></circle>')
        out.append(f'<text class="lab b" x="{x(len(lrs)-1)+12:.1f}" y="{y(means[(p, lrs[-1])])+4:.1f}">{p}</text>')
    out.append("</svg>")
    return "".join(out)


def fig_subjects():
    rs = {r["subject"]: r for r in rows if r["setting"] == BASE and r["role"] == "test"}
    subs = sorted(rs, key=lambda s: -rs[s]["acc"])
    W, H, L, R, T, B = 900, 300, 48, 16, 20, 52
    lo, hi = 40, 85
    bw = (W - L - R) / len(subs)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    gc = {"HIGH": "g1", "LOW": "g2", "LH": "g3", "HL": "g4"}
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="f4t"><title id="f4t">Accuracy of the final recipe on each of the 22 test subjects</title>']
    for v in range(40, 86, 10):
        out.append(f'<line class="grid" x1="{L}" x2="{W-R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text class="tick" x="{L-8}" y="{y(v)+4:.1f}" text-anchor="end">{v}</text>')
    for i, s in enumerate(subs):
        r = rs[s]; v = r["acc"] * 100; tv = r["trial_acc"] * 100
        x0 = L + i * bw + 3
        out.append(f'<path class="{gc[r["group"]]}" d="M{x0:.1f},{y(lo):.1f} V{y(v)+3:.1f} q0,-3 3,-3 h{bw-12:.1f} q3,0 3,3 V{y(lo):.1f} Z"><title>Subject {s} ({r["group"]}): window {v:.2f}%, trial {tv:.2f}%</title></path>')
        out.append(f'<rect class="tmark" x="{x0:.1f}" y="{y(tv)-1.2:.1f}" width="{bw-6:.1f}" height="2.4"/>')
        out.append(f'<text class="tick" x="{x0 + (bw-6)/2:.1f}" y="{H-B+16}" text-anchor="middle">{s}</text>')
    out.append(f'<line class="ref" x1="{L}" x2="{W-R}" y1="{y(50):.1f}" y2="{y(50):.1f}"/><text class="reftxt" x="{W-R-4}" y="{y(50)-6:.1f}" text-anchor="end">chance 50%</text>')
    out.append(f'<text class="lab" x="{(L+W-R)/2:.1f}" y="{H-8}" text-anchor="middle">Test subject (sorted by window accuracy)</text>')
    out.append("</svg>")
    return "".join(out)


GP = group_pool_means()
FIGDIR = f"{PROC}/figures"
figs_png.procedure(dec, BASE, FIGDIR)
figs_png.grid(dec, BASE, parse_tag, FIGDIR)
figs_png.group_pool(GP, FIGDIR)
figs_png.subjects(rows, BASE, FIGDIR)


# ---------------------------------------------------------------- tables
def stage_table(key, field="all", include_inc=True):
    d = dec[key]
    comp = {c["tag"]: c for c in d.get("comparisons", [])}
    items = list(d[field])
    if include_inc and "incumbent" in d and d["incumbent"]["tag"] not in [x["tag"] for x in items]:
        items.append(d["incumbent"])
    body = []
    for it in sorted(items, key=lambda x: -x["val_mean"]):
        c = comp.get(it["tag"])
        if it["tag"] == d["winner"]["tag"]:
            verdict = '<span class="good">kept (current best)</span>'
        elif key == "stage1_baseline":
            verdict = '<span class="muted">seed repeat (measures noise)</span>'
        elif c:
            verdict = f'{signed(c["diff"])} pts, {c["wins"]}/15 → {"<b>passes</b>" if c["passed"] else "does not pass"}'
        else:
            verdict = '<span class="muted">not a candidate (lost within its model)</span>'
        body.append(([label(it["tag"], key == "stage1_baseline"), pct(it["val_mean"]), pct(it["test_mean"]),
                      pct(it["test_trial_mean"]), ", ".join(map(str, it["epochs"])), verdict],
                     "cls:base" if it["tag"] == d["winner"]["tag"] else ""))
    return table(["Setting", "Validation", "Test (window)", "Test (trial)", "Chosen epochs", "Against current best"],
                 body, num=(1, 2, 3, 4))


app_body, seen = [], {}
for key in ["stage1_baseline", "stage2_architecture", "stage3_lr_batch", "stage4_regularization", "stage5_stride"]:
    d = dec[key]
    for it in d.get("seeds", []) + d.get("all", []):
        seen.setdefault(it["tag"], (key, it))
for t, (key, it) in sorted(seen.items(), key=lambda kv: -kv[1][1]["val_mean"]):
    g = test_by_group(t)
    app_body.append(([label(t, True), key.split("_")[0].replace("stage", "Stage "), pct(it["val_mean"]), pct(it["test_mean"]),
                      pct(it["test_trial_mean"]), pct(g["HIGH"]), pct(g["LOW"]), pct(g["LH"]), pct(g["HL"]),
                      ", ".join(map(str, it["epochs"]))], "cls:base" if t == BASE else ""))
APPENDIX = table(["Setting", "First run in", "Validation", "Test", "Trial", "HIGH", "LOW", "LH", "HL", "Chosen epochs"],
                 app_body, num=(2, 3, 4, 5, 6, 7, 8))


def load_redo():
    out = {}
    for d in sorted(glob.glob(f"{EXP}/phase1_redo/lr*")):
        ps, ep = {}, []
        for k in range(1, 6):
            m = torch.load(f"{d}/fold{k}.pth", map_location="cpu", weights_only=False)["pretrain_meta"]
            ps.update(m["by_val_loss"]["per_subject"]); ep.append(m["by_val_loss"]["epoch"] + 1)
        out[os.path.basename(d)] = dict(ps=ps, mean=float(np.mean(list(ps.values()))), epochs=ep)
    base = out["lr1e-3_bs256"]["ps"]
    for v in out.values():
        s = sorted(v["ps"], key=int)
        v["vs"] = float(np.mean([v["ps"][x] - base[x] for x in s])); v["wins"] = int(sum(v["ps"][x] > base[x] for x in s))
    return out


redo = load_redo()
order = ["lr1e-3_bs256", "lr1e-3_bs64", "lr3e-4_bs256", "lr3e-4_bs64", "lr1e-4_bs256", "lr1e-4_bs64", "lr3e-5_bs256",
         "lr3e-5_bs64", "lr1e-3_bs64_drop0.7", "lr1e-3_bs64_wd1e-3", "lr1e-3_bs64_wd1e-2", "lr1e-3_bs64_b0.9",
         "lr1e-3_bs64_str50", "lr1e-3_bs64_str250"]
names = {"drop0.7": "dropout 0.7", "wd1e-3": "weight decay 1e-3", "wd1e-2": "weight decay 1e-2", "b0.9": "β₁ 0.9",
         "str50": "stride 50", "str250": "stride 250"}
redo_body = []
for t in order:
    v, parts = redo[t], t.split("_")
    nm = f"lr {parts[0][2:]} · batch {parts[1][2:]}" + (f" · {names[parts[2]]}" if len(parts) > 2 else "")
    redo_body.append(([nm, pct(v["mean"]), signed(v["vs"]), f'{v["wins"]}/22', ", ".join(map(str, v["epochs"]))],
                      "cls:base" if t == "lr1e-3_bs256" else ""))
REDO = table(["Setting", "Validation subjects (= scored)", "vs lr 1e-3 · batch 256", "Subjects better", "Chosen epochs"],
             redo_body, num=(1, 2, 3))

GPT = table(["Training pool", "lr 3e-3", "1e-3", "3e-4", "1e-4", "3e-5"],
            [([{"RAND": "RANDOM (3 draws)"}.get(p, p)] + [f"{GP[(p, lr)]:.2f}" for lr in ["3e-3", "1e-3", "3e-4", "1e-4", "3e-5"]],
              "cls:base" if p == "ALL" else "") for p in ["ALL", "HIGH", "RAND", "LOW"]], num=(1, 2, 3, 4, 5))
FOLDS = table(["Fold", "Test subjects (scored once)", "Validation subjects (choose)", "Training subjects"],
              [[f"Fold {f['fold']}", ", ".join(f["test"]), ", ".join(f["val"]), str(len(f["train"]))] for f in proto["folds"]],
              num=(3,))
GROUPS = table(["Group", "Subjects", "n"],
               [[g, ", ".join(groups["groups"][g]), str(len(groups["groups"][g]))] for g in ["HIGH", "LOW", "LH", "HL"]],
               num=(2,))
ROLES = table(["Role", "Used for", "Reported?"], [
    ["Training subjects", "Learning the model weights", "No"],
    ["Validation subjects", "Choosing the epoch (early stopping) and, in the procedure, choosing between settings", "Only as a decision score"],
    ["Test subjects", "Nothing; scored once with the chosen model", "Yes: this is the new-user accuracy"],
])
S44 = table(["Run", "Training subjects", "Epoch chosen by", "Batch", "Subject 44"], [
    (["Early run (Section 8)", "50, 54, 58, 63, 69, 70", "44 itself", "256", "73.57"], "cls:"),
    (["Same, epoch chosen by others", "50, 54, 58, 63, 69, 70", "41, 43", "256", "73.57"], "cls:"),
    (["Same, batch 64", "50, 54, 58, 63, 69, 70", "41, 43 (or 44)", "64", "70.13"], "cls:"),
    (["Training-pool HIGH run", "41, 50, 64, 69", "43, 58 (or 44)", "64", "57.96"], "cls:base"),
    (["HIGH without 64", "41, 50, 69", "43, 58", "64", "57.78"], "cls:"),
    (["Four other good subjects", "50, 54, 69, 70", "43, 58", "64", "74.46"], "cls:"),
], num=(3, 4))


# ---------------------------------------------------------------- first-round history (numbers from the earlier report)
def exp(anchor, title, status, q, m, r, extra=""):
    return (f'<div class="exp" id="{anchor}"><div class="exp-head"><h3>{title}</h3>{status}</div>'
            f'<div class="qmr"><h4>Question</h4><div><p>{q}</p></div><h4>Method</h4><div><p>{m}</p></div>'
            f'<h4>Result</h4><div><p>{r}</p></div></div>{extra}</div>')


win = dec["stage1_baseline"]["winner"]
H = [
    exp("h1", "Pipeline check", pill("check"), "Can the pipeline learn one person at all?",
        "Train on one subject's session 1, test on their session 2 (patience 20).",
        "Yes. 44 reaches 87.5% and 69 reaches 86.9%. 35 stays at chance even alone, so no pooling will make 35 decodable.",
        table(["Subject", "Session 2 accuracy"], [[s, v] for s, v in [("44", "87.53"), ("69", "86.85"), ("58", "76.07"), ("54", "68.72"),
              ("50", "66.99"), ("70", "64.73"), ("64", "64.24"), ("63", "53.33"), ("35", "50.98")]], num=(1,))),
    exp("h2", "Pool-size ladder", pill("history"), "How does accuracy change as more subjects are pooled?",
        "Session split: train on session 1 of the top-N subjects (ranked by within-subject accuracy), test on their session 2. The test set grows with the pool.",
        "85.4% at 2 subjects, falling to 57.5% at 22. Removing subject 64 lifted 7 subjects to 71.2%. The fall mixes \"more training subjects\" with \"harder test subjects\" and does not describe new users.",
        table(["Subjects in pool", "1", "2", "4", "6", "8", "12", "16", "22"],
              [["Session 2 accuracy", "87.53", "85.38", "71.08", "67.52", "67.91", "62.26", "58.76", "57.47"]], num=(1, 2, 3, 4, 5, 6, 7, 8))),
    exp("h3", "8th subject and seeds", pill("history"), "Is one bad subject responsible for the drop from 7 to 8 subjects?",
        "Add 41, 43, 65 or 51 to the 7-subject pool; repeat 7, 8 and 9 subjects over 3 seeds (session split).",
        "No single subject: every 8th subject gives about 68% (67.69, 67.72, 67.99, 67.63). Over 3 seeds: 7 subjects 71.00 ± 0.58, 8 subjects 68.01 ± 1.11, 9 subjects 67.17 ± 1.52."),
    exp("h4", "Leave-one-out within the good pool", pill("history"), "How well is a stranger decoded, and does training on all others help?",
        "Each of 7 good subjects held out in turn and trained on the other 6; for 3 of them also on all 21 others. The held-out subject chose the epoch (a leak).",
        "64.57 ± 6.07% on the 7 good subjects, about 7 points below the session split. Training on all 21 others changed accuracy by +0.68 ± 2.41 (n = 3)."),
    exp("h5", "Stride and best epoch", pill("superseded"), "Is the best epoch landing at 1 or 2 a bug caused by overlapping windows?",
        "Stride 100, 250 and 500 in the session split and with subject 44 held out; count gradient steps to the best epoch.",
        "Not a bug: cross-subject training reaches its best validation loss after about 200–540 steps, which is inside the first epoch at stride 100. Stride 100 scored best (session 71.22 vs 69.62 and 68.26; held-out 44: 73.57 vs 71.70 and 72.40). Replaced by Stage 5 of the strict procedure."),
    exp("h6", "Optimizer and regularization knobs", pill("superseded"), "Do β₁ 0.9, weight decay or dropout 0.7 help?",
        "One change at a time against the same baseline, in the session split and with subject 44 held out; β₁ repeated over 3 seeds.",
        "Everything within noise: cross-subject changes stayed within ±0.6 points, and the largest session-split change (β₁ 0.9, −1.44) shrank to −0.69 ± 1.01 over 3 seeds. Replaced by Stages 3 and 4."),
    exp("h7", "Euclidean alignment", pill("history"), "Does whitening each subject's data by their own mean covariance make subjects more alike?",
        "Alignment after the common average reference, leave-one-out on the 7 good subjects.",
        "Worse for all 7 subjects: −2.35 ± 1.17 points (t = −5.3). Adaptation methods were left out of the strict procedure."),
    exp("h8", "AdaBN", pill("history"), "Does swapping in BatchNorm statistics from the new person's own data help?",
        "Per-batch statistics and whole-subject statistics, on the 7 leave-one-out models.",
        "Within noise: +0.69 ± 1.25 per-batch, −0.37 ± 1.41 whole-subject (n = 7)."),
    exp("h9", "Architectures on 3 subjects", pill("superseded"), "Is SCCNet the right model?",
        "EEGNetv4, ShallowFBCSPNet, ATCNet and EEGConformer against SCCNet, leave-one-out for subjects 44, 58 and 50, all at SCCNet's settings.",
        "SCCNet had the best mean (65.62%); the others were 1.3 to 4.8 points lower. Unfair to the others because they used SCCNet's learning rate; Stage 2 redid it with each model's own learning rate on 22 subjects.",
        table(["Model", "Mean of 44, 58, 50", "vs SCCNet"], [["SCCNet", "65.62", "—"], ["EEGNetv4", "63.93", "−1.69"], ["ATCNet", "64.29", "−1.33"],
              ["ShallowFBCSPNet", "62.95", "−2.68"], ["EEGConformer", "60.80", "−4.83"]], num=(1, 2))),
    exp("h10", "Full coverage, 5 folds", pill("superseded"), "What accuracy should a stranger expect, over all 22 subjects?",
        "The same 5 folds as later; each fold trained on 17–18 subjects, and the held-out fold both chose the epoch and was scored.",
        f"56.94 ± 6.48% (n = 22), only 4 of 22 at 60% or more; subjects 64 and 68 below chance. Replaced by the strict procedure's leak-free {pct(win['test_mean'])}%."),
    exp("h11", "Seen vs unseen", pill("history"), "Does a model that saw a person's session 1 decode their session 2 better?",
        "Compare, for the same subjects, the session-split result (session 1 seen) with the held-out result.",
        "In the 22-subject pool the gain is only +0.76 ± 3.38 points (n = 22). A large pool learns a generic decoder and does not specialize to individuals, even when their data is in training."),
]

tbg = test_by_group(BASE)
final = dec["stage6_final"]
ctx = dict(
    WIN_VAL=pct(win["val_mean"]), WIN_TEST=pct(win["test_mean"]), WIN_TRIAL=pct(win["test_trial_mean"]),
    SD_VAL=f"{dec['stage1_baseline']['seed_sd_val']*100:.2f}", SD_TEST=f"{dec['stage1_baseline']['seed_sd_test']*100:.2f}",
    N_SET=str(len({r["setting"] for r in rows})), N_RUNS=str(len({r["setting"] for r in rows}) * 5),
    T_HIGH=pct(tbg["HIGH"], 1), T_LOW=pct(tbg["LOW"], 1),
    FINAL_EP=str(final["epochs"]), FINAL_FILE=os.path.basename(final["model_file"]),
    WIN_EPOCHS=", ".join(map(str, win["epochs"])),
    F1=fig_procedure(), F2=fig_grid(), F3=fig_group_pool(GP), F4=fig_subjects(),
    S1=stage_table("stage1_baseline", "seeds", include_inc=False), S2=stage_table("stage2_architecture"),
    S3=stage_table("stage3_lr_batch"), S4=stage_table("stage4_regularization"), S5=stage_table("stage5_stride"),
    APPENDIX=APPENDIX, REDO=REDO, GPT=GPT, FOLDS=FOLDS, GROUPS=GROUPS, ROLES=ROLES, S44=S44, HISTORY="".join(H),
    INTER=", ".join(f"{label(k)} → {label(v)}" for k, v in dec["stage4_regularization"]["best_regularization_per_base"].items()),
    MED1=f"{groups['median_s1']:.3f}", MED2=f"{groups['median_s2']:.3f}",
)
for k in ["main", "support", "history", "superseded", "paused", "check"]:
    ctx[f"PILL_{k}"] = pill(k)

tpl = open(f"{HERE}/template.html").read()
for k, v in ctx.items():
    tpl = tpl.replace("{{" + k + "}}", v)
assert "{{" not in tpl, tpl[tpl.index("{{"):tpl.index("{{") + 40]
open(f"{HERE}/phase1_report.html", "w").write(tpl)
print("written", len(tpl) // 1024, "KB ->", f"{HERE}/phase1_report.html")
