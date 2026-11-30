# C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/analysis/online_performance.py --subject 06 --sessions 2,3
"""
Online performance of the A/B system per subject: compares the two models' finetune gates (one gate per model,
online_adaptation.finetune_gate = {"A": ..., "B": ...}) on the same trials, plus an ERD check of the EEG.

Per session sub{S}/ses{N} (runs without trials are skipped; runs without ab_blocks.csv, e.g. frozen Static tests,
give accuracy only):
  1. accuracy per run / session / model, and a paired exact McNemar test on the same trials
  2. firing times: each model's finetunes (ab_blocks.csv ft_A / ft_B), and where the other gate would have fired on the
     same trial sequence (block model: the SPRT replayed on its trials, also the online shadow SPRT, which resets at
     every real finetune and so undercounts; SPRT model: the block rule replayed)
  3. accuracy in the 8 trials before each finetune vs the 8 trials after its weights were loaded (same run only;
     biased upwards, a gate fires after a bad stretch and the next stretch tends to be better anyway)
  4. cost: finetunes, finetune seconds, stale trials (voted by the old weights while the new ones were loading)
  5. accuracy per run across the sessions
  6. ERD (mu 8-13 Hz, beta 13-30 Hz) per session and class: channel x time maps and topomaps (task 0.5-3.0 s after START
     vs baseline -1.5 to -0.5 s before START, common average reference, power from the Hilbert envelope)

Scoring per trial is the online rule: the live model by Unity's result (WRONG_CUT = wrong, else CUT = right), the
background model by its replayed vote in the END line (MODEL_PREDICTION A= / B= vs LABEL). Label 1 = left hand, 0 = right.
Outputs in --out (default python/analysis/results/online_performance/sub{S}_ses{N-M}/): summary.txt, trials.csv,
fires.csv, figures p1-p3 and erd_*.png.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wald_sprt_explainer import SURFACE, INK, INK2, MUTED, GRID, MODEL_COLOR, style, header, PY_DIR

DATA = os.path.join(PY_DIR, "main", "real_time_data")
MODELS = ("A", "B")
BLOCK = 4
ROLL = 8
WIN = 8
FS = 500
BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
CLASSES = {1: "left", 0: "right"}
EPOCH = (-2.0, 5.0)
BASE_WIN = (-1.5, -0.5)
TASK_WIN = (0.5, 3.0)
SMOOTH_S = 0.2
BAD_RATIO = 4.0  # a channel whose median baseline band power is > this x the median channel is flagged
LINE_RE = re.compile(r"Trial\s+(\d+)\s+(START|CUT|WRONG_CUT|END):\s*([\d.]+)(.*)")
END_RE = re.compile(r"MODEL_PREDICTION: A=(\w+) B=(\w+) LIVE=(\w)(?: AT: ([\d.]+))?")
LABEL_RE = re.compile(r"LABEL:\s*(\d+)")
MODE_RE = re.compile(r"MODE:\s*(\w+)")


# ---------------- loading ----------------
def run_number(path):
    return int(re.sub(r"\D", "", os.path.basename(path)) or 0)


def parse_log(path):
    """-> trials in log order: {trial, start, end, label, mode, cut, wrong_cut, A, B, live, vote}. A new trial opens at each START."""
    out, cur = [], None
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = LINE_RE.match(line.strip())
            if not m:
                continue
            idx, typ, ts, rest = int(m.group(1)), m.group(2), float(m.group(3)), m.group(4)
            if typ == "START":
                cur = {"trial": idx, "start": ts, "cut": 0, "wrong_cut": False, "A": None, "B": None, "live": None, "vote": None}
                lab, mode = LABEL_RE.search(rest), MODE_RE.search(rest)
                cur["label"] = int(lab.group(1)) if lab else None
                cur["mode"] = mode.group(1) if mode else ""
                out.append(cur)
            elif cur is None or idx != cur["trial"]:
                continue
            elif typ == "CUT":
                cur["cut"] += 1
            elif typ == "WRONG_CUT":
                cur["wrong_cut"] = True
            elif typ == "END":
                cur["end"] = ts
                e = END_RE.search(rest)
                if e:
                    cur["A"], cur["B"], cur["live"] = e.group(1), e.group(2), e.group(3)
                    cur["vote"] = float(e.group(4)) if e.group(4) else None
    return [t for t in out if "end" in t]


def score(trial, model):
    """Online rule: the live model by Unity's CUT / WRONG_CUT, the other by its replayed vote. None = not scorable."""
    if trial["label"] is None:
        return None
    if trial["live"] == model:
        if trial["wrong_cut"]:
            return False
        return True if trial["cut"] else None
    pred = trial[model]
    return (int(pred) == trial["label"]) if pred is not None and pred.isdigit() else None


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_session(subject, session):
    """-> dict(name, dir, config, gates, runs=[{name, trials, blocks, sprt}]) or raises FileNotFoundError."""
    d = os.path.join(DATA, f"sub{subject}", f"ses{session}")
    if not os.path.isdir(d):
        raise FileNotFoundError(d)
    cfg = {}
    if os.path.exists(os.path.join(d, "run_config.json")):
        with open(os.path.join(d, "run_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    runs, skipped = [], []
    for rd in sorted(glob.glob(os.path.join(d, "run*")), key=run_number):
        if not os.path.isdir(rd):
            continue
        logs = sorted(glob.glob(os.path.join(rd, "log*.txt")))
        trials = [t for lg in logs for t in parse_log(lg)]
        if not trials:
            skipped.append(os.path.basename(rd))
            continue
        for t in trials:
            for m in MODELS:
                t[f"ok_{m}"] = score(t, m)
        runs.append({"name": os.path.basename(rd), "dir": rd, "trials": trials,
                     "blocks": read_csv(os.path.join(rd, "ab_blocks.csv")),
                     "sprt": read_csv(os.path.join(rd, "sprt_trials.csv"))})
    return {"name": f"ses{session}", "dir": d, "config": cfg, "gates": session_gates(cfg, runs), "runs": runs, "skipped": skipped}


def session_gates(cfg, runs):
    """Each model's gate: from ab_blocks gate_A / gate_B, else run_config.json, else 'none' (no finetuning logged)."""
    for r in runs:
        if r["blocks"] and "gate_A" in r["blocks"][0]:
            return {m: r["blocks"][0][f"gate_{m}"] for m in MODELS}
    g = cfg.get("config", {}).get("online_adaptation", {}).get("finetune_gate")
    if isinstance(g, dict):
        g = {k.upper(): v for k, v in g.items()}
        return {m: g.get(m, "?") for m in MODELS}
    if any(r["blocks"] for r in runs):
        return {m: g or "?" for m in MODELS}
    return {m: "none" for m in MODELS}


# ---------------- 1. accuracy ----------------
def accuracy(trials, model):
    s = [t[f"ok_{model}"] for t in trials if t[f"ok_{model}"] is not None]
    return (sum(s) / len(s) if s else float("nan")), len(s)


def mcnemar(trials):
    """Exact McNemar on trials scored for both models -> (only_A, only_B, both, neither, p two-sided)."""
    from scipy.stats import binomtest
    pairs = [(t["ok_A"], t["ok_B"]) for t in trials if t["ok_A"] is not None and t["ok_B"] is not None]
    a = sum(1 for x, y in pairs if x and not y)
    b = sum(1 for x, y in pairs if y and not x)
    both = sum(1 for x, y in pairs if x and y)
    neither = len(pairs) - a - b - both
    p = binomtest(a, a + b, 0.5).pvalue if a + b else 1.0
    return a, b, both, neither, p


# ---------------- 2. firing times ----------------
def fires(run, model):
    """Actual finetunes of `model`: [{after (0-based trial index in the run, last trial before the save), swap, trigger, seconds}]."""
    out, n = [], 0
    for r in run["blocks"]:
        n += int(r["n_trials"])
        if r.get(f"ft_{model}") == "1":
            swap = float(r["swap_time"]) if r.get("swap_time") else None
            out.append({"after": n - 1, "swap": swap, "trigger": r.get("trigger", "block"),
                        "seconds": float(r["ft_seconds"]) if r.get("ft_seconds") else 0.0})
    return out


def first_trial_after(trials, ts):
    """Index of the first trial whose vote (or START when no vote time) is after ts; None if none."""
    for i, t in enumerate(trials):
        if (t["vote"] or t["start"]) > ts:
            return i
    return None


def shadow_fires(run, model):
    """Trial indices where the model's SPRT reached the finetune line without acting (block model, shadow_finetune)."""
    pos = {t["trial"]: i for i, t in enumerate(run["trials"])}
    return [pos[int(r["trial"])] for r in run["sprt"] if r["model"] == model and r["decision"] == "shadow_finetune"
            and int(r["trial"]) in pos]


def replay_block_rule(oks, threshold=0.75, block=BLOCK):
    """Old block rule on one run's sequence: fires after a 4-trial block with >= 1 wrong while run accuracy (block
    included) < threshold. -> 0-based trial indices of the blocks' last trials. Unscored trials (None) are skipped."""
    out, rc, rs = [], 0, 0
    for end in range(block, len(oks) + 1, block):
        s = [o for o in oks[end - block:end] if o is not None]
        rc, rs = rc + sum(s), rs + len(s)
        if len(s) - sum(s) >= 1 and rs and rc / rs < threshold:
            out.append(end - 1)
    return out


def replay_sprt(oks, p0, p1, alpha, beta):
    """SPRT on one run's sequence, reset only by its own decisions (not by the finetunes that really happened).
    -> 0-based trial indices where it reaches the finetune line."""
    sys.path.insert(0, PY_DIR)
    from main.Utils.sprt_gate import SprtGate
    g, out = SprtGate(p0, p1, alpha, beta), []
    for i, o in enumerate(oks):
        if g.update(o) == "finetune":
            out.append(i)
    return out


# ---------------- 3. before / after ----------------
def before_after(run, model, win=WIN):
    """For each finetune: accuracy of the `win` trials up to the save vs the first `win` trials on the new weights (same run)."""
    oks = [t[f"ok_{model}"] for t in run["trials"]]
    out = []
    for f in fires(run, model):
        start = first_trial_after(run["trials"], f["swap"]) if f["swap"] else f["after"] + 1
        pre = [o for o in oks[max(0, f["after"] - win + 1):f["after"] + 1] if o is not None]
        post = [o for o in oks[start:start + win] if o is not None] if start is not None else []
        out.append({"after": f["after"], "first_new": start, "pre": (sum(pre) / len(pre)) if pre else float("nan"),
                    "post": (sum(post) / len(post)) if post else float("nan"), "n_pre": len(pre), "n_post": len(post)})
    return out


# ---------------- 4. cost ----------------
def stale_count(run, model):
    return sum(1 for r in run["sprt"] if r["model"] == model and r["decision"] == "stale")


# ---------------- 6. ERD ----------------
def erd_from_power(power, times, labels, base=BASE_WIN):
    """power (n_trials, n_ch, n_t) band power epochs -> {label: ERD % (n_ch, n_t)}, ratio of trial means vs the
    baseline mean. Negative = desynchronisation (power drop)."""
    bm = (times >= base[0]) & (times <= base[1])
    out = {}
    for lab in sorted(set(labels)):
        p = power[np.asarray(labels) == lab].mean(axis=0)
        b = p[:, bm].mean(axis=1, keepdims=True)
        out[lab] = (p - b) / b * 100.0
    return out


def band_power_epochs(x, ts, starts, band, fs=FS, epoch=EPOCH):
    """x (n, ch) raw uV, ts (n,) s since record start, starts: START times on the same clock.
    Band-pass (zero-phase FIR), common average reference, squared Hilbert envelope, epochs around START.
    -> (power (n_ok, ch, n_t), times, kept indices)."""
    import mne
    from scipy.signal import hilbert, detrend
    y = detrend(x, axis=0, type="linear").T
    y = mne.filter.filter_data(y, fs, band[0], band[1], method="fir", phase="zero", fir_design="firwin", verbose=False)
    y = y - y.mean(axis=0, keepdims=True)
    pw = np.abs(hilbert(y, axis=1)) ** 2
    k0, k1 = int(round(epoch[0] * fs)), int(round(epoch[1] * fs))
    times = np.arange(k0, k1 + 1) / fs
    idx = np.searchsorted(ts, np.asarray(starts))
    ok = [j for j, i in enumerate(idx) if i + k0 >= 0 and i + k1 < pw.shape[1]]
    return np.stack([pw[:, idx[j] + k0:idx[j] + k1 + 1] for j in ok]) if ok else np.empty((0, y.shape[0], len(times))), times, ok


def broadband_reject(x, ts, starts, limit_uv, fs=FS, epoch=EPOCH):
    """Trials whose 1-40 Hz CAR epoch has a peak-to-peak > limit_uv on more than a quarter of the channels."""
    import mne
    from scipy.signal import detrend
    if not limit_uv:
        return set()
    y = mne.filter.filter_data(detrend(x, axis=0, type="linear").T, fs, 1.0, 40.0, verbose=False)
    y = y - y.mean(axis=0, keepdims=True)
    k0, k1 = int(round(epoch[0] * fs)), int(round(epoch[1] * fs))
    bad = set()
    for j, i in enumerate(np.searchsorted(ts, np.asarray(starts))):
        if i + k0 < 0 or i + k1 >= y.shape[1]:
            continue
        seg = y[:, i + k0:i + k1 + 1]
        if np.mean(np.ptp(seg, axis=1) > limit_uv) > 0.25:
            bad.add(j)
    return bad


def session_erd(sess, cache_dir, reject_uv):
    """-> (erd {band: {label: (ch, t)}}, times, ch_names, n per label, n rejected) pooled over the session's runs."""
    from errp_analysis import load_run, CH
    pw = {b: [] for b in BANDS}
    labels, n_rej, times = [], 0, None
    for run in sess["runs"]:
        r = load_run(run["dir"], cache_dir)
        if r is None:
            continue
        trials = [t for t in run["trials"] if t["label"] in CLASSES]
        starts = np.array([t["start"] for t in trials]) - r["rec_epoch"]
        bad = broadband_reject(r["data"], r["ts"], starts, reject_uv)
        n_rej += len(bad)
        kept_sets = []
        for b, band in BANDS.items():
            p, times, ok = band_power_epochs(r["data"], r["ts"], starts, band)
            keep = [k for k, j in enumerate(ok) if j not in bad]
            pw[b].append(p[keep])
            kept_sets.append([ok[k] for k in keep])
        labels += [trials[j]["label"] for j in kept_sets[0]]
    if not labels:
        return None
    erd = {b: erd_from_power(np.concatenate(pw[b]), times, labels) for b in BANDS}
    counts = {lab: labels.count(lab) for lab in CLASSES}
    bm = (times >= BASE_WIN[0]) & (times <= BASE_WIN[1])
    flagged = {b: flag_channels(np.concatenate(pw[b])[:, :, bm].mean(axis=(0, 2)), CH) for b in BANDS}
    return erd, times, CH, counts, n_rej, flagged


def flag_channels(base_power, ch, ratio=BAD_RATIO):
    """Channels whose baseline band power is > ratio x (or < 1/ratio x) the median channel: likely bad contact."""
    med = np.median(base_power)
    return [(ch[i], base_power[i] / med) for i in np.argsort(-base_power) if base_power[i] > ratio * med or base_power[i] < med / ratio]


# ---------------- figures ----------------
def rolling(oks, k=ROLL):
    out = []
    for i in range(len(oks)):
        s = [o for o in oks[max(0, i - k + 1):i + 1] if o is not None]
        out.append(sum(s) / len(s) if len(s) >= k // 2 else np.nan)
    return np.array(out)


def fig_runs(sessions, path, subject):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    labels, x = [], 0
    for sess in sessions:
        for run in sess["runs"]:
            for m in MODELS:
                acc, n = accuracy(run["trials"], m)
                live = sum(t["live"] == m for t in run["trials"]) > len(run["trials"]) / 2
                ax.plot(x, acc * 100, "o", ms=9, color=MODEL_COLOR[m], mfc=MODEL_COLOR[m] if live else SURFACE, mew=2,
                        label=f"{m} ({sess['gates'][m]})" if x == 0 else None)
            labels.append(f"{sess['name']}\n{run['name']}")
            x += 1
        ax.axvline(x - 0.5, color=GRID, lw=1)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 100)
    ax.set_ylabel("trial accuracy (%)")
    ax.axhline(50, color=MUTED, lw=0.8, ls=":")
    ax.legend(frameon=False, loc="lower right", title="model (gate)")
    header(fig, f"sub{subject}: accuracy per run", "filled = live model (scored by Unity's cut), hollow = background (replayed vote); dotted = chance")
    fig.subplots_adjust(top=0.8, bottom=0.18)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_timeline(sessions, cf, path, subject):
    rows = [(s, r) for s in sessions for r in s["runs"]]
    fig, axes = plt.subplots(len(rows), 1, figsize=(10, 1.9 * len(rows) + 2.0), squeeze=False, sharex=True)
    for ax, (sess, run) in zip(axes[:, 0], rows):
        n = len(run["trials"])
        for k, m in enumerate(MODELS):
            oks = [t[f"ok_{m}"] for t in run["trials"]]
            ax.plot(np.arange(n), rolling(oks) * 100, color=MODEL_COLOR[m], lw=2, label=f"{m} ({sess['gates'][m]})")
            y = 104 + 7 * k
            for f in fires(run, m):
                ax.plot(f["after"], y, "v", color=MODEL_COLOR[m], ms=8)
            for i in cf.get((sess["name"], run["name"], m), []):
                ax.plot(i, y, "v", color=MODEL_COLOR[m], ms=8, mfc=SURFACE, mew=1.5)
        ax.set_ylim(0, 116)
        ax.set_yticks([0, 50, 100])
        ax.text(1.005, 0.5, f"{sess['name']} {run['name']}", transform=ax.transAxes, fontsize=9, color=INK2, va="center")
        ax.axhline(50, color=MUTED, lw=0.8, ls=":")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=MODEL_COLOR[m], lw=2, label=f"{m} ({sessions[0]['gates'][m]}) rolling accuracy") for m in MODELS]
    handles += [Line2D([], [], ls="", marker="v", color=INK2, ms=8, label="finetune"),
                Line2D([], [], ls="", marker="v", color=INK2, mfc=SURFACE, mew=1.5, ms=8, label="other gate would fire")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1 - 1.45 / (1.9 * len(rows) + 2.0)), ncol=4, frameon=False, fontsize=8.5)
    axes[-1, 0].set_xlabel("trial in run")
    fig.text(0.01, 0.45, f"rolling accuracy, {ROLL} trials (%)", rotation=90, color=INK2, fontsize=9.5)
    header(fig, f"sub{subject}: finetune firing times",
           "filled triangle = finetune that happened; hollow = where the other gate would have fired on the same trials\n"
           "(block model: SPRT replayed on its trials; SPRT model: the block rule replayed)")
    fig.subplots_adjust(top=1 - 1.95 / (1.9 * len(rows) + 2.0), left=0.07, right=0.9, hspace=0.3)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_erd(erd, times, ch, counts, title, path_ct, path_topo, vmax=60.0):
    import mne
    from matplotlib.colors import TwoSlopeNorm
    from scipy.ndimage import uniform_filter1d
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    step = max(1, FS // 50)
    smooth = int(SMOOTH_S * FS)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True)
    for i, b in enumerate(BANDS):
        for j, lab in enumerate(CLASSES):
            ax = axes[i, j]
            im = ax.imshow(uniform_filter1d(erd[b][lab], smooth, axis=1)[:, ::step], aspect="auto", cmap="RdBu_r", norm=norm, interpolation="nearest",
                           extent=[times[0], times[-1], len(ch) - 0.5, -0.5])
            ax.set_title(f"{b} {BANDS[b][0]:g}-{BANDS[b][1]:g} Hz, {CLASSES[lab]} hand (n={counts[lab]})", fontsize=10)
            for t0 in (0.0, TASK_WIN[0], TASK_WIN[1]):
                ax.axvline(t0, color=INK, lw=0.8, ls="-" if t0 == 0 else "--")
            ax.set_yticks(range(len(ch)), ch, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time from START (s)")
    header(fig, f"{title}: ERD, channel x time",
           f"band power vs baseline {BASE_WIN[0]:g} to {BASE_WIN[1]:g} s before START, {SMOOTH_S * 1000:g} ms moving average; "
           "blue = power drop (ERD); dashed = task window used for topomaps")
    fig.subplots_adjust(top=0.88, right=0.86)
    fig.colorbar(im, cax=fig.add_axes([0.89, 0.3, 0.015, 0.4]), label="ERD / ERS (%)")
    fig.savefig(path_ct, dpi=150)
    plt.close(fig)

    info = mne.create_info(ch, FS, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
    tm = (times >= TASK_WIN[0]) & (times <= TASK_WIN[1])
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for i, b in enumerate(BANDS):
        vals = {lab: erd[b][lab][:, tm].mean(axis=1) for lab in CLASSES}
        panels = [(vals[1], "left hand"), (vals[0], "right hand"), (vals[1] - vals[0], "left - right")]
        for j, (v, name) in enumerate(panels):
            im, _ = mne.viz.plot_topomap(v, info, axes=axes[i, j], show=False, cmap="RdBu_r", vlim=(-vmax, vmax), contours=0)
            axes[i, j].set_title(f"{b}: {name}", fontsize=10)
    header(fig, f"{title}: ERD topomaps", f"mean over {TASK_WIN[0]:g}-{TASK_WIN[1]:g} s after START; left - right: "
                                         "right-hand MI should give blue over C3 (left), left-hand MI over C4 (right)")
    fig.subplots_adjust(top=0.85, right=0.86)
    fig.colorbar(im, cax=fig.add_axes([0.89, 0.3, 0.015, 0.4]), label="ERD / ERS (%)")
    fig.savefig(path_topo, dpi=150)
    plt.close(fig)


# ---------------- main ----------------
def pct(x):
    return "  n/a" if x != x else f"{x * 100:5.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True, help="e.g. 06")
    ap.add_argument("--sessions", required=True, help="comma list, e.g. 2,3")
    ap.add_argument("--out", default="")
    ap.add_argument("--no_erd", action="store_true")
    ap.add_argument("--reject_uv", type=float, default=200.0, help="ERD: drop trials whose 1-40 Hz peak-to-peak exceeds this on > 1/4 of channels; 0 = keep all")
    ap.add_argument("--threshold", type=float, default=0.75, help="block rule run-accuracy threshold for the replay")
    args = ap.parse_args()
    subject = args.subject.zfill(2)
    ses_ids = [s.strip() for s in args.sessions.split(",") if s.strip()]
    out = args.out or os.path.join(PY_DIR, "analysis", "results", "online_performance", f"sub{subject}_ses{'-'.join(ses_ids)}")
    os.makedirs(out, exist_ok=True)
    style()

    sessions = [load_session(subject, s) for s in ses_ids]
    L = [f"Online performance, sub{subject}, sessions {', '.join(ses_ids)}", ""]
    L.append("Scoring: live model = Unity's CUT / WRONG_CUT; background model = its replayed vote (END line). Label 1 = left, 0 = right.")
    L.append("One subject: these are descriptions of this subject's sessions, not a test of which gate is better in general.")
    L.append("")
    trial_rows, fire_rows, cf = [], [], {}
    for sess in sessions:
        c = sess["config"]
        args_ = c.get("args", {})
        ad = c.get("config", {}).get("online_adaptation", {})
        sp = [float(ad.get(k, d)) for k, d in (("sprt_p0", 0.65), ("sprt_p1", 0.85), ("sprt_alpha", 0.05), ("sprt_beta", 0.2))]
        L.append(f"== {sess['name']}: gates A={sess['gates']['A']} B={sess['gates']['B']}; --live_model {args_.get('live_model', '?')}, "
                 f"--start_from {args_.get('start_from', '?')}; start {', '.join(f'{k}={os.path.basename(v)}' for k, v in c.get('checkpoints', {}).items())}; "
                 f"git {str(c.get('git', {}).get('commit'))[:7]} dirty={c.get('git', {}).get('dirty')}")
        if sess["skipped"]:
            L.append(f"   skipped (no trials): {', '.join(sess['skipped'])}")
        L.append("   1) accuracy (%), n scored | paired: only A right / only B right / both / neither, exact McNemar p")
        all_trials = []
        for run in sess["runs"]:
            t = run["trials"]
            all_trials += t
            live = {m: sum(x["live"] == m for x in t) for m in MODELS}
            mode = sorted({x["mode"] for x in t})
            a, b, both, nei, p = mcnemar(t)
            (aa, na), (ab, nb) = accuracy(t, "A"), accuracy(t, "B")
            L.append(f"   {run['name']:5s} {'/'.join(mode):9s} live A {live['A']:2d} B {live['B']:2d} | A {pct(aa)} (n={na}) "
                     f"B {pct(ab)} (n={nb}) A-B {(aa - ab) * 100:+5.1f} | {a:2d} / {b:2d} / {both:2d} / {nei:2d}  p={p:.3f}")
            for i, x in enumerate(t):
                for m in MODELS:
                    trial_rows.append([sess["name"], run["name"], i, x["trial"], x["label"], x["mode"], m, sess["gates"][m],
                                       int(x["live"] == m), "" if x[f"ok_{m}"] is None else int(x[f"ok_{m}"])])
        a, b, both, nei, p = mcnemar(all_trials)
        (aa, na), (ab, nb) = accuracy(all_trials, "A"), accuracy(all_trials, "B")
        L.append(f"   {'all':5s} {'':9s} {'':16s}| A {pct(aa)} (n={na}) B {pct(ab)} (n={nb}) A-B {(aa - ab) * 100:+5.1f} | "
                 f"{a:2d} / {b:2d} / {both:2d} / {nei:2d}  p={p:.3f}")

        L.append("   2) firing times (trial index in run, 0-based; the last trial before the save)")
        for run in sess["runs"]:
            if not run["blocks"]:
                L.append(f"   {run['name']:5s} no ab_blocks.csv: no finetuning in this run")
                continue
            for m in MODELS:
                oks = [x[f"ok_{m}"] for x in run["trials"]]
                fs_ = fires(run, m)
                gate = sess["gates"][m]
                if gate == "block":
                    other, other_name = replay_sprt(oks, *sp), "SPRT replayed"
                    sh = shadow_fires(run, m)
                else:
                    other, other_name = replay_block_rule(oks, args.threshold), "block rule replayed"
                cf[(sess["name"], run["name"], m)] = other
                at = [f["after"] for f in fs_]
                gap = f"; mean gap {np.mean(np.diff(at)):.1f} trials" if len(at) > 1 else ""
                L.append(f"   {run['name']:5s} {m} ({gate:5s}) fired {len(at):2d} at {at}; first {at[0] if at else '-'}{gap}")
                L.append(f"   {'':5s}   {other_name}: {len(other):2d} at {other}")
                if gate == "block":
                    L.append(f"   {'':5s}   online shadow SPRT (reset at every real finetune, so it undercounts): {len(sh)} at {sh}")
                for f in fs_:
                    new = first_trial_after(run["trials"], f["swap"]) if f["swap"] else None
                    fire_rows.append([sess["name"], run["name"], m, gate, f["after"], f["trigger"], f"{f['seconds']:.2f}",
                                      "" if new is None else new, "actual"])
                for i in other:
                    fire_rows.append([sess["name"], run["name"], m, gate, i, other_name, "", "", "counterfactual"])

        L.append(f"   3) before / after each finetune: accuracy in the {WIN} trials up to the save vs the first {WIN} on the new weights (same run)")
        for m in MODELS:
            ba = [x for run in sess["runs"] for x in before_after(run, m)]
            ok = [x for x in ba if x["n_pre"] and x["n_post"]]
            if ok:
                pre, post = np.mean([x["pre"] for x in ok]), np.mean([x["post"] for x in ok])
                L.append(f"   {m} ({sess['gates'][m]}): {len(ok)} finetunes with both windows: before {pre * 100:.1f}%, after {post * 100:.1f}%, "
                         f"change {(post - pre) * 100:+.1f} pp ({len(ba) - len(ok)} without a full window)")
            else:
                L.append(f"   {m} ({sess['gates'][m]}): no finetune with both windows")

        L.append("   4) cost")
        for m in MODELS:
            fs_ = [f for run in sess["runs"] for f in fires(run, m)]
            L.append(f"   {m} ({sess['gates'][m]}): {len(fs_)} finetunes, {sum(f['seconds'] for f in fs_):.1f} s of finetune rows "
                     f"(A and B train in parallel, a row's time is shared when both fired), "
                     f"{sum(stale_count(r, m) for r in sess['runs'])} stale trials")
        L.append("")

    L.append("5) accuracy per run across sessions (%): A / B")
    for sess in sessions:
        L.append(f"   {sess['name']} (A={sess['gates']['A']}, B={sess['gates']['B']}): " +
                 "  ".join(f"{r['name']} {pct(accuracy(r['trials'], 'A')[0]).strip()} / {pct(accuracy(r['trials'], 'B')[0]).strip()}"
                           for r in sess["runs"]))
    L.append("")

    with open(os.path.join(out, "trials.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "run", "index", "trial", "label", "mode", "model", "gate", "live", "correct"])
        w.writerows(trial_rows)
    with open(os.path.join(out, "fires.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["session", "run", "model", "gate", "after_trial", "trigger_or_source", "ft_seconds", "first_trial_new_weights", "kind"])
        w.writerows(fire_rows)
    fig_runs(sessions, os.path.join(out, "p1_accuracy_per_run.png"), subject)
    fig_timeline(sessions, cf, os.path.join(out, "p2_firing_timeline.png"), subject)

    if not args.no_erd:
        L.append(f"6) ERD (task {TASK_WIN[0]:g}-{TASK_WIN[1]:g} s vs baseline {BASE_WIN[0]:g} to {BASE_WIN[1]:g} s before START, CAR; "
                 f"rejection: 1-40 Hz peak-to-peak > {args.reject_uv:g} uV on > 1/4 of channels)")
        cache = os.path.join(out, "_eeg_cache")
        for sess in sessions:
            res = session_erd(sess, cache, args.reject_uv)
            if res is None:
                L.append(f"   {sess['name']}: no EEG")
                continue
            erd, times, ch, counts, n_rej, flagged = res
            tm = (times >= TASK_WIN[0]) & (times <= TASK_WIN[1])
            L.append(f"   {sess['name']}: trials left {counts[1]}, right {counts[0]}, rejected {n_rej}")
            for b in BANDS:
                if flagged[b]:
                    L.append(f"     {b:4s} baseline power far from the median channel (parietal / occipital alpha is naturally high; "
                             "elsewhere it suggests poor contact): "
                             + ", ".join(f"{c} {r:.1f}x" for c, r in flagged[b]))
            for b in BANDS:
                v = {lab: erd[b][lab][:, tm].mean(axis=1) for lab in CLASSES}
                c3, c4 = ch.index("C3"), ch.index("C4")
                ext = sorted(((v[lab][i], ch[i], CLASSES[lab]) for lab in CLASSES for i in range(len(ch))), key=lambda e: -abs(e[0]))[:3]
                L.append(f"     {b:4s} most extreme channels: " + ", ".join(f"{c} ({h}) {x:+.0f}%" for x, c, h in ext))
                L.append(f"     {b:4s} ERD %  left hand: C3 {v[1][c3]:+6.1f} C4 {v[1][c4]:+6.1f} | right hand: C3 {v[0][c3]:+6.1f} "
                         f"C4 {v[0][c4]:+6.1f}  (expected: right hand -> C3 more negative, left hand -> C4 more negative)")
            fig_erd(erd, times, ch, counts, f"sub{subject} {sess['name']}",
                    os.path.join(out, f"erd_chan_time_{sess['name']}.png"), os.path.join(out, f"erd_topomap_{sess['name']}.png"))

    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\noutputs in {out}")


if __name__ == "__main__":
    main()
