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
  7. saliency (SmoothGrad, true class) of the starting checkpoint and each model's last checkpoint of the session, on the
     same 1 s windows (every 100 ms from START + 1 s to the vote, preprocessed as online): topomaps (all / left / right,
     change vs start), saliency spectrum, region and band shares, top channels, offline window accuracy

Scoring per trial is the online rule: the live model by Unity's result (WRONG_CUT = wrong, else CUT = right), the
background model by its replayed vote in the END line (MODEL_PREDICTION A= / B= vs LABEL). Label 1 = left hand, 0 = right.
Outputs in --out (default python/analysis/results/online_performance/sub{S}_ses{N-M}/): summary.txt, trials.csv,
fires.csv, figures p1, p2, p3_sprt_accuracy_ses{N} (one per session: run accuracy of both models with their finetunes and
the SPRT score per run) and erd_*.png.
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
from wald_sprt_explainer import SURFACE, INK, INK2, MUTED, GRID, MODEL_COLOR, NEUTRAL_DARK, style, header, PY_DIR

DATA = os.path.join(PY_DIR, "main", "real_time_data")
MODELS = ("A", "B")
BLOCK = 4
WIN = 8
FS = 500
BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
CLASSES = {1: "left", 0: "right"}
EPOCH = (-2.0, 5.0)
BASE_WIN = (-1.5, -0.5)
TASK_WIN = (0.5, 3.0)
# median: the method of else/neuro_analysis/erd_topomap_analysis.py. Per run and channel, baseline = median over the run's
# trials of the band power over the whole trial (0-4 s after START, task included); ERD per trial vs that, then averaged.
MEDIAN_TRIAL_WIN = (0.0, 4.0)
MEDIAN_TASK_WIN = (1.0, 3.5)
ERD_METHODS = {
    "median": {"task": MEDIAN_TASK_WIN, "desc": f"baseline = per run and channel, median over trials of the band power over the "
                                                f"whole trial ({MEDIAN_TRIAL_WIN[0]:g}-{MEDIAN_TRIAL_WIN[1]:g} s after START, task included)"},
    "prestart": {"task": TASK_WIN, "desc": f"baseline = {BASE_WIN[0]:g} to {BASE_WIN[1]:g} s before START, ratio of the trial means"},
}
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


def erd_median_run(power, times, trial_win=MEDIAN_TRIAL_WIN):
    """power (n_trials, ch, t) of one run -> (per-trial ERD % (n_trials, ch, t), baseline (ch,)).
    Baseline per channel = median over the run's trials of each trial's mean power in trial_win (task included)."""
    tw = (times >= trial_win[0]) & (times <= trial_win[1])
    base = np.median(power[:, :, tw].mean(axis=2), axis=0)
    return (power - base[None, :, None]) / base[None, :, None] * 100.0, base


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


def session_erd(sess, cache_dir, reject_uv, method="median"):
    """-> (erd {band: {label: (ch, t)}}, times, ch_names, n per label, n rejected, flagged channels) for the session's runs.
    method "median": per-run median baseline (erd_median_run), per-trial ERD averaged per class;
    method "prestart": pre-START baseline on the pooled trials (erd_from_power)."""
    from errp_analysis import load_run, CH
    pw = {b: [] for b in BANDS}
    sums = {b: {} for b in BANDS}
    bases = {b: [] for b in BANDS}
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
            p = p[keep]
            kept_sets.append([ok[k] for k in keep])
            run_labels = np.array([trials[ok[k]]["label"] for k in keep])
            if method == "median":
                if not len(p):
                    continue
                e, base = erd_median_run(p, times)
                bases[b].append(base)
                for lab in CLASSES:
                    m = run_labels == lab
                    if m.any():
                        sums[b][lab] = sums[b].get(lab, 0) + e[m].sum(axis=0)
            else:
                pw[b].append(p)
                bm = (times >= BASE_WIN[0]) & (times <= BASE_WIN[1])
                if len(p):
                    bases[b].append(p[:, :, bm].mean(axis=(0, 2)))
        labels += [trials[j]["label"] for j in kept_sets[0]]
    if not labels:
        return None
    counts = {lab: labels.count(lab) for lab in CLASSES}
    if method == "median":
        erd = {b: {lab: sums[b][lab] / counts[lab] for lab in CLASSES if counts[lab]} for b in BANDS}
    else:
        erd = {b: erd_from_power(np.concatenate(pw[b]), times, labels) for b in BANDS}
    flagged = {b: flag_channels(np.mean(bases[b], axis=0), CH) for b in BANDS}
    return erd, times, CH, counts, n_rej, flagged


def flag_channels(base_power, ch, ratio=BAD_RATIO):
    """Channels whose baseline band power is > ratio x (or < 1/ratio x) the median channel: likely bad contact."""
    med = np.median(base_power)
    return [(ch[i], base_power[i] / med) for i in np.argsort(-base_power) if base_power[i] > ratio * med or base_power[i] < med / ratio]


# ---------------- 7. saliency ----------------
SAL_FIRST_S = 1.0       # first window ends 1 s after START (a full 1 s window inside the trial)
SAL_STEP_S = 0.1        # one window per 100 ms, the LSL chunk the live buffer advances by
SAL_NT_SAMPLES = 5
SAL_NOISE = 0.15        # SmoothGrad noise sd, as a fraction of the batch's input sd
SAL_FREQ = (0.5, 45.0)  # spectrum range used for the band shares (input is band-passed 1-40 Hz)
SAL_CMAP = "Reds"
SAL_BANDS = {"<4 Hz": (0.5, 4.0), "4-8 Hz": (4.0, 8.0), "mu 8-13": (8.0, 13.0), "beta 13-30": (13.0, 30.0), ">30 Hz": (30.0, 45.0)}
REGIONS = {"motor": ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"],
           "frontal": ["Fp1", "Fp2", "AF3", "AF4", "F3", "Fz", "F4"],
           "parieto-occipital": ["P3", "Pz", "P4", "O1", "Oz", "O2"]}


def window_ends(trial, first=SAL_FIRST_S, step=SAL_STEP_S):
    """Absolute end times of the 1 s windows the online model scores before the vote: START + first ... vote."""
    stop = trial["vote"] or (trial["start"] + 3.0)
    n = int(np.floor((stop - trial["start"] - first) / step + 1e-9)) + 1
    return [trial["start"] + first + k * step for k in range(max(n, 0))]


def session_windows(sess, cache_dir, length=FS):
    """-> (windows (N, 32, length) raw uV float32, labels (N,), trial keys) for every labelled trial of the session."""
    from errp_analysis import load_run
    xs, ys, keys = [], [], []
    for run in sess["runs"]:
        r = load_run(run["dir"], cache_dir)
        if r is None:
            continue
        for k, t in enumerate(run["trials"]):
            if t["label"] not in CLASSES:
                continue
            for end in window_ends(t):
                i = int(np.searchsorted(r["ts"], end - r["rec_epoch"]))
                if i - length < 0 or i > len(r["ts"]):
                    continue
                xs.append(r["data"][i - length:i].T.astype(np.float32))
                ys.append(t["label"])
                keys.append((run["name"], k))
    if not xs:
        return None
    return np.stack(xs), np.array(ys), keys


def compute_saliency(model, x, labels, fs=FS, batch=256, nt_samples=SAL_NT_SAMPLES, noise=SAL_NOISE, device=None):
    """SmoothGrad of the true class's output w.r.t. the preprocessed input x (N, ch, S).
    -> {spatial: {label: (ch,)} mean |saliency| per channel, normalised to sum 1; psd: (F,) Welch PSD of the signed
    saliency summed over channels, freqs: (F,), acc: window accuracy}."""
    import torch
    from captum.attr import NoiseTunnel, Saliency
    from scipy.signal import welch
    device = device or next(model.parameters()).device
    nt = NoiseTunnel(Saliency(model))
    sp = {lab: np.zeros(x.shape[1]) for lab in CLASSES}
    cnt = {lab: 0 for lab in CLASSES}
    psd, freqs, correct = None, None, 0
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(np.ascontiguousarray(x[s:s + batch])).float().to(device)
        yb = torch.from_numpy(np.asarray(labels[s:s + batch])).long().to(device)
        with torch.no_grad():
            correct += int((model(xb).argmax(dim=1) == yb).sum())
        g = nt.attribute(xb, target=yb, nt_type="smoothgrad", nt_samples=nt_samples,
                         stdevs=float(xb.std()) * noise, abs=False).detach().cpu().numpy()
        for lab in CLASSES:
            m = np.asarray(labels[s:s + batch]) == lab
            sp[lab] += np.abs(g[m]).mean(axis=2).sum(axis=0)
            cnt[lab] += int(m.sum())
        f, p = welch(g, fs=fs, nperseg=min(250, g.shape[-1]), axis=-1)
        p = p.sum(axis=(0, 1))
        psd, freqs = (p if psd is None else psd + p), f
    spatial = {}
    for lab in CLASSES:
        v = sp[lab] / max(cnt[lab], 1)
        spatial[lab] = v / v.sum() if v.sum() else v
    both = sp[0] + sp[1]
    spatial["all"] = both / both.sum() if both.sum() else both
    return {"spatial": spatial, "psd": psd / len(x), "freqs": freqs, "acc": correct / len(x), "n": len(x)}


def band_shares(freqs, psd, bands=SAL_BANDS, rng=SAL_FREQ):
    m = (freqs >= rng[0]) & (freqs <= rng[1])
    tot = psd[m].sum()
    return {b: psd[(freqs >= lo) & (freqs < hi)].sum() / tot for b, (lo, hi) in bands.items()}


def region_shares(spatial, ch):
    return {r: float(sum(spatial[ch.index(c)] for c in cs if c in ch)) for r, cs in REGIONS.items()}


def session_checkpoints(sess):
    """{label: path}: the starting checkpoint (run_config.json) and each model's last checkpoint in the session folder."""
    out = {}
    start = sess["config"].get("checkpoints", {})
    if start.get("A"):
        out["start"] = start["A"]
    ck = os.path.join(sess["dir"], "checkpoints")
    for m in MODELS:
        files = sorted(glob.glob(os.path.join(ck, f"c{m}_*.pth")), key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))
        if files:
            out[f"final {m}"] = files[-1]
    return out


def session_saliency(sess, cache_dir):
    """-> (results {label: dict}, ch names, checkpoint paths) or None. Same windows for every model."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cut_compare"))
    from common import load_model, preprocess_windows
    from errp_analysis import CH
    w = session_windows(sess, cache_dir)
    if w is None:
        return None
    windows, labels, _ = w
    ckpts = session_checkpoints(sess)
    res, ch = {}, None
    for name, path in ckpts.items():
        if not os.path.exists(path):
            continue
        model, pos = load_model(path)
        x = preprocess_windows(windows.astype(np.float64), pos)
        res[name] = compute_saliency(model, x, labels)
        ch = [CH[i] for i in pos]
    return res, ch, ckpts


def fig_saliency(res, ch, ckpts, title, path_topo, path_spec):
    import mne
    info = mne.create_info(ch, FS, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
    names = [n for n in ("start", "final A", "final B") if n in res]
    vmax = max(res[n]["spatial"][k].max() for n in names for k in ("all", 0, 1)) * 100
    ncol = len(names)
    fig, axes = plt.subplots(3, ncol, figsize=(2.9 * ncol + 1.4, 8.4), squeeze=False)
    for j, n in enumerate(names):
        for i, (k, lab) in enumerate((("all", "both hands"), (1, "left hand"), (0, "right hand"))):
            im, _ = mne.viz.plot_topomap(res[n]["spatial"][k] * 100, info, axes=axes[i, j], show=False, cmap=SAL_CMAP,
                                         vlim=(0, vmax), contours=0)
            axes[i, j].set_title(f"{n} ({os.path.basename(ckpts[n])})\n{lab}, acc {res[n]['acc'] * 100:.0f}%" if i == 0
                                 else lab, fontsize=9)
    header(fig, f"{title}: saliency (SmoothGrad, true class)",
           "each channel's share of the model's total |gradient| (mean over windows and samples, divided by the sum over "
           "channels; each map sums to 100%)\n"
           "acc = offline accuracy on the same 1 s windows (in-sample for the final models, they were trained on these trials)")
    fig.subplots_adjust(top=0.84, right=0.86, hspace=0.35)
    fig.colorbar(im, cax=fig.add_axes([0.89, 0.3, 0.015, 0.4]), label="share of |saliency| (%)")
    fig.savefig(path_topo, dpi=150)
    plt.close(fig)

    colors = {"start": MUTED, "final A": MODEL_COLOR["A"], "final B": MODEL_COLOR["B"]}
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for n in names:
        f, p = res[n]["freqs"], res[n]["psd"]
        m = (f >= SAL_FREQ[0]) & (f <= SAL_FREQ[1])
        ax.plot(f[m], p[m] / p[m].sum() * 100, color=colors[n], lw=2, label=f"{n} ({os.path.basename(ckpts[n])})")
    for b, (lo, hi) in (("mu", BANDS["mu"]), ("beta", BANDS["beta"])):
        ax.axvspan(lo, hi, color=GRID, alpha=0.5, lw=0)
        ax.text((lo + hi) / 2, 1.0, b, transform=ax.get_xaxis_transform(), ha="center", va="top", color=INK2, fontsize=9)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("share of saliency power (%)")
    ax.legend(frameon=False)
    header(fig, f"{title}: saliency spectrum", "Welch spectrum of the signed saliency, summed over channels and windows; "
                                              "where in frequency each model is sensitive")
    fig.subplots_adjust(top=0.8)
    fig.savefig(path_spec, dpi=150)
    plt.close(fig)


# ---------------- figures ----------------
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
    """Per run: each model's online result per trial (filled = right, grey = wrong, as scored online) and its finetunes
    (triangle above the row). Where the other gate would have fired is in summary.txt / fires.csv, not drawn."""
    from matplotlib.lines import Line2D
    rows = [(s, r) for s in sessions for r in s["runs"]]
    h = 1.3 * len(rows) + 2.0
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, h), squeeze=False, sharex=True)
    ypos = {"A": 1.0, "B": 0.0}
    for ax, (sess, run) in zip(axes[:, 0], rows):
        n = len(run["trials"])
        for b in range(BLOCK, n, BLOCK):
            ax.axvline(b - 0.5, color=GRID, lw=0.8, zorder=0)
        for m in MODELS:
            y = ypos[m]
            oks = [t[f"ok_{m}"] for t in run["trials"]]
            right = [i for i, o in enumerate(oks) if o]
            wrong = [i for i, o in enumerate(oks) if o is False]
            ax.scatter(right, [y] * len(right), marker="s", s=34, color=MODEL_COLOR[m], lw=0, zorder=2)
            ax.scatter(wrong, [y] * len(wrong), marker="s", s=34, color=NEUTRAL_DARK, lw=0, zorder=2)
            for f in fires(run, m):
                ax.plot(f["after"] + 0.5, y + 0.42, "v", color=MODEL_COLOR[m], ms=7, zorder=3)
        live = max(MODELS, key=lambda m: sum(t["live"] == m for t in run["trials"]))
        acc = {m: accuracy(run["trials"], m)[0] for m in MODELS}
        ax.text(1.008, 0.5, f"{sess['name']} {run['name']}\nA {acc['A'] * 100:.0f}%  B {acc['B'] * 100:.0f}%\nlive {live}",
                transform=ax.transAxes, fontsize=8.5, color=INK2, va="center")
        ax.set_ylim(-0.4, 1.65)
        ax.set_yticks([ypos[m] for m in MODELS], [f"{m} ({sess['gates'][m]})" for m in MODELS], fontsize=8.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(False)
        for sp in ("left", "right", "top"):
            ax.spines[sp].set_visible(False)
    axes[-1, 0].set_xlabel("trial in run (grid lines = 4-trial blocks)")
    axes[-1, 0].set_xlim(-1, max(len(r["trials"]) for _, r in rows))
    handles = [Line2D([], [], ls="", marker="s", ms=7, color=MODEL_COLOR["A"], label="A right"),
               Line2D([], [], ls="", marker="s", ms=7, color=MODEL_COLOR["B"], label="B right"),
               Line2D([], [], ls="", marker="s", ms=7, color=NEUTRAL_DARK, label="wrong"),
               Line2D([], [], ls="", marker="v", ms=7, color=INK2, label="finetune (after this trial)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1 - 1.45 / h), ncol=4, frameon=False, fontsize=8.5)
    header(fig, f"sub{subject}: online trial results and finetune firing times",
           "each square = one trial as scored online (live model: Unity's cut; background model: its replayed vote)")
    fig.subplots_adjust(top=1 - 1.9 / h, left=0.09, right=0.9, hspace=0.35)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sprt_steps(run, model, gate, sp):
    """-> [(trial index in run, correct True/False/None, SPRT decision)] for one run.
    SPRT-gated model: the online walk from sprt_trials.csv (stale trials, voted by the old weights, are not counted).
    Other models: the SPRT replayed on the logged trial results, reset only by its own decisions (never acted on)."""
    if gate == "sprt" and run["sprt"]:
        pos = {t["trial"]: i for i, t in enumerate(run["trials"])}
        return [(pos[int(r["trial"])], None if r["decision"] == "stale" or r["correct"] == "" else r["correct"] == "1",
                 r["decision"]) for r in run["sprt"] if r["model"] == model and int(r["trial"]) in pos]
    sys.path.insert(0, PY_DIR)
    from main.Utils.sprt_gate import SprtGate
    g = SprtGate(*sp)
    return [(i, t[f"ok_{model}"], g.update(t[f"ok_{model}"]) or "") for i, t in enumerate(run["trials"])]


def sprt_stretches(steps):
    """Split a run's SPRT steps at each reset -> [{idx, n, acc, end}]: per counted trial its run index, the number of
    counted trials since the reset and the accuracy over them; end = 'finetune' / 'good' / 'open' (run ended first)."""
    out, cur, c, k = [], None, 0, 0
    for i, ok, dec in steps:
        if cur is None:
            cur, c, k = {"idx": [], "n": [], "acc": [], "end": "open"}, 0, 0
        if ok is not None:
            k, c = k + 1, c + int(ok)
            cur["idx"].append(i)
            cur["n"].append(k)
            cur["acc"].append(c / k)
        if dec in ("finetune", "good", "shadow_finetune", "shadow_good"):
            cur["end"] = dec.replace("shadow_", "")
            out.append(cur)
            cur = None
    if cur is not None and cur["n"]:
        out.append(cur)
    return out


def fire_points(run, model, gate, stretches):
    """Real finetunes of `model` placed at their decisions -> ([(trial index in run, n, acc)], n not placed); n / acc are
    None when `stretches` has no point there. A save can include trials that ended after the decision, so: SPRT model,
    the latest unused finetune end at or before the save; block model, the 4-trial block end at or before the save."""
    pts, unplaced, used = [], 0, set()
    for f in fires(run, model):
        if gate == "sprt":
            cand = [k for k, s in enumerate(stretches) if s["end"] == "finetune" and s["idx"] and s["idx"][-1] <= f["after"]
                    and k not in used]
            if cand:
                used.add(cand[-1])
                s = stretches[cand[-1]]
                pts.append((s["idx"][-1], s["n"][-1], s["acc"][-1]))
                continue
        else:
            ends = [i for i, t in enumerate(run["trials"][:f["after"] + 1]) if (t["trial"] + 1) % BLOCK == 0]
            if ends:
                before = [(i, n, a) for s in stretches for i, n, a in zip(s["idx"], s["n"], s["acc"]) if i <= ends[-1]]
                p = max(before) if before else (None, None, None)
                pts.append((ends[-1], p[1], p[2]))
                continue
        unplaced += 1
    return pts, unplaced


def run_accuracy(trials, model):
    """-> [(trial index in run, accuracy of the model's scored trials from the run start up to this one)], the accuracy the
    block rule compares with its threshold. Unscored trials get no point."""
    out, c, k = [], 0, 0
    for i, t in enumerate(trials):
        o = t[f"ok_{model}"]
        if o is None:
            continue
        k, c = k + 1, c + int(o)
        out.append((i, c / k))
    return out


def sprt_bounds(n, p0, p1, alpha, beta):
    """Accuracy over n counted trials at which the SPRT score (from 0) reaches its lines -> (finetune line, good line,
    break-even accuracy). Finetune when accuracy <= the first, good when >= the second; both tend to the break-even."""
    import math
    w, l = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    up, lo = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
    n = np.asarray(n, dtype=float)
    return (lo / n - l) / (w - l), (up / n - l) / (w - l), -l / (w - l)


def sprt_scores(run, model, gate, sp):
    """-> [(trial index, score after the trial, counted, decision, correct)] for every trial of one run.
    SPRT model: the online rows of sprt_trials.csv, read rather than recomputed (online the score also goes back to 0
    when a finetune is applied, which can be a trial or two after the decision). Stale trials (voted by the old weights
    while the new ones loaded) and unscored trials are logged with step 0 and the current score; counted = False.
    Other models: the replay of sprt_steps (back to 0 at each decision; the row shows the value that crossed)."""
    import math
    if gate == "sprt" and run["sprt"]:
        pos = {t["trial"]: i for i, t in enumerate(run["trials"])}
        return [(pos[int(r["trial"])], float(r["score"]), r["decision"] != "stale" and r["correct"] != "", r["decision"],
                 None if r["correct"] == "" else r["correct"] == "1")
                for r in run["sprt"] if r["model"] == model and int(r["trial"]) in pos]
    w, l = math.log(sp[1] / sp[0]), math.log((1 - sp[1]) / (1 - sp[0]))
    out, s = [], 0.0
    for i, ok, dec in sprt_steps(run, model, gate, sp):
        if ok is not None:
            s += w if ok else l
        dec = dec.replace("shadow_", "")
        out.append((i, s, ok is not None, dec, ok))
        if dec in ("finetune", "good"):
            s = 0.0
    return out


def score_segments(scores, p0, p1, tol=0.002):
    """Counted rows [(idx, score, counted, decision, correct)] -> segments [[(x, score)], ...], split wherever the score
    restarted from 0 (score == that trial's step); each segment starts at (first idx - 0.5, 0) so the walk is drawn
    from 0, and the stale trials before it are left as a gap."""
    import math
    w, l = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    segs, ends = [], []
    for i, v, _, dec, ok in scores:
        step = w if ok else l
        if not segs or abs(v - step) < tol:
            segs.append([(i - 0.5, 0.0)])
            ends.append("")
        segs[-1].append((i, v))
        ends[-1] = dec
    # a segment that ends without a decision but is followed by another was thrown away by a second reset: trials scored
    # in the same batch right after a finetune decision, reset again when the new weights loaded -> drawn as stale (gap)
    return [s for k, s in enumerate(segs) if k == len(segs) - 1 or ends[k] in ("finetune", "good")]


def end_label_y(values, min_gap=7.0):
    """Final values of the lines in one panel -> label heights, pushed apart (keeping their order) when closer than
    min_gap so the labels don't overlap."""
    order = sorted(range(len(values)), key=lambda k: values[k])
    ys = [float(v) for v in values]
    for a, b in zip(order, order[1:]):
        if ys[b] - ys[a] < min_gap:
            mid = (ys[a] + ys[b]) / 2
            ys[a], ys[b] = mid - min_gap / 2, mid + min_gap / 2
    return ys


def fig_sprt_accuracy(sessions, path, subject):
    """Per run with finetuning: top, both models' run accuracy (all scored trials from the run start; solid = live,
    dashed = background) with the fixed block-rule area below finetune_acc_threshold and the SPRT model's finetunes (x)
    and good decisions (o) on its line; bottom strip, the SPRT model's score with its fixed finetune / good regions."""
    import math
    from matplotlib.lines import Line2D
    rows = [(s, r) for s in sessions for r in s["runs"] if r["blocks"]]
    h = 3.7 * len(rows) + 2.2
    fig = plt.figure(figsize=(12, h))
    outer = fig.add_gridspec(len(rows), 1, hspace=0.32)
    p0, p1, a_, b_ = sessions[0]["sprt_params"]
    lower, upper = math.log(b_ / (1 - a_)), math.log((1 - b_) / a_)
    xmax = max(len(r["trials"]) for _, r in rows)
    axes = []
    for k, (sess, run) in enumerate(rows):
        inner = outer[k].subgridspec(2, 1, height_ratios=[3, 1.25], hspace=0.08)
        ax = fig.add_subplot(inner[0])
        axs = fig.add_subplot(inner[1], sharex=ax)
        axes.append((ax, axs))
        sp, gates = sess["sprt_params"], sess["gates"]
        thr = float(sess["config"].get("config", {}).get("online_adaptation", {}).get("finetune_acc_threshold", 0.75))
        main = [m for m in MODELS if gates[m] == "sprt"]
        live = max(MODELS, key=lambda m: sum(t["live"] == m for t in run["trials"]))
        n_tr = len(run["trials"])
        for a in (ax, axs):
            a.grid(axis="x", visible=False)  # only the block lines, not a second line at every x tick
            for b in range(BLOCK, n_tr, BLOCK):
                a.axvline(b - 0.5, color=GRID, lw=0.6, zorder=0)
        ax.axhspan(-3, thr * 100, color=INK2, alpha=0.09, lw=0, zorder=0)
        ax.axhline(thr * 100, color=INK2, lw=0.9, ls="-.", zorder=1)
        ends = []
        for m in MODELS:
            col = MODEL_COLOR[m]
            ra = run_accuracy(run["trials"], m)
            acc_at = {i: a * 100 for i, a in ra}
            xs, ys = [i for i, _ in ra], [a * 100 for _, a in ra]
            ax.plot(xs, ys, "-" if m == live else "--", color=col, lw=1.7, zorder=4)
            if xs:
                ends.append((m, xs[-1], ys[-1]))
            if m in main:
                st = sprt_stretches(sprt_steps(run, m, gates[m], sp))
                fp, unplaced = fire_points(run, m, gates[m], st)
                for i, _, _ in fp:
                    ax.plot(i, acc_at.get(i, np.nan), "x", color=INK, ms=9, mew=2.2, zorder=7)
                for s in st:
                    if s["end"] == "good":
                        ax.plot(s["idx"][-1], acc_at.get(s["idx"][-1], np.nan), "o", color=col, ms=8, mec=INK, mew=1.2, zorder=6)
                sc = [x for x in sprt_scores(run, m, gates[m], sp) if x[2]]  # counted trials only (no stale / unscored)
                for seg in score_segments(sc, sp[0], sp[1]):
                    axs.plot([p[0] for p in seg], [p[1] for p in seg], "-", color=col, lw=1.3, zorder=4)
                    axs.plot([p[0] for p in seg[1:]], [p[1] for p in seg[1:]], "o", color=col, ms=2.8, zorder=4)
                for i, v, _, dec, _ in sc:
                    if dec == "finetune":
                        axs.plot(i, v, "x", color=INK, ms=8, mew=2, zorder=6)
                    elif dec == "good":
                        axs.plot(i, v, "o", color=col, ms=7, mec=INK, mew=1.2, zorder=6)
            else:
                fp, unplaced = fire_points(run, m, gates[m], [])
                acc_le = lambda i: acc_at[max(k for k in acc_at if k <= i)] if any(k <= i for k in acc_at) else np.nan
                ax.plot([p[0] for p in fp], [acc_le(p[0]) for p in fp], "s", color=col, ms=6, mec=INK, mew=0.8, zorder=6)
        for (m, x, y), ly in zip(ends, end_label_y([e[2] for e in ends])):
            ax.plot(x, y, "o", color=MODEL_COLOR[m], ms=5, zorder=6)
            ax.text(x + 0.8, ly, f"{m} {y:.0f}%", fontsize=9, color=INK, va="center", ha="left", fontweight="semibold")
        axs.axhspan(-3.5, lower, color=INK2, alpha=0.12, lw=0, zorder=0)
        axs.axhspan(upper, 3.5, color=MODEL_COLOR[main[0]] if main else INK2, alpha=0.10, lw=0, zorder=0)
        axs.axhline(0, color=MUTED, lw=0.7, zorder=1)
        axs.set_ylim(-2.8, 3.3)
        axs.set_yticks([lower, 0, upper], [f"{lower:.2f}", "0", f"+{upper:.2f}"], fontsize=8)
        axs.set_ylabel("SPRT\nscore", fontsize=8.5)
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("run accuracy (%)")
        ax.tick_params(labelbottom=False)
        axs.set_xlim(-1, xmax + 4)  # room for the final-accuracy labels
        if k < len(rows) - 1:
            axs.tick_params(labelbottom=False)
    axes[-1][1].set_xlabel("trial in run (grid lines = 4-trial blocks)")
    main_all = [m for m in MODELS if any(s["gates"][m] == "sprt" for s in sessions)] or ["A"]
    other = [m for m in MODELS if m not in main_all]
    handles = [Line2D([], [], color=MODEL_COLOR[m], lw=1.7, label=f"{m}: run accuracy ({'SPRT' if m in main_all else 'block'} gate)")
               for m in MODELS]
    handles += [Line2D([], [], ls="", marker="s", ms=6, color=MODEL_COLOR[m], mec=INK, mew=0.8, label=f"{m} finetune (block rule)")
                for m in other]
    handles += [Line2D([], [], ls="", marker="x", ms=8, mew=2.2, color=INK, label=f"{main_all[0]} finetune (SPRT)"),
                Line2D([], [], ls="", marker="o", ms=7, color=MODEL_COLOR[main_all[0]], mec=INK, label="SPRT good"),
                Line2D([], [], color=INK2, lw=0.9, ls="-.", label="block-rule threshold"),
                Line2D([], [], color=INK2, lw=1.7, label="solid = live model"),
                Line2D([], [], color=INK2, lw=1.7, ls="--", label="dashed = background model")]
    names = ", ".join(s["name"] for s in sessions)
    fig.text(0.02, 1 - 0.3 / h, f"sub{subject} {names}: finetune gates per run", fontsize=12.5, fontweight="semibold", va="top")
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1 - 0.75 / h), ncol=5, frameon=False, fontsize=8.5)
    fig.subplots_adjust(top=1 - 1.6 / h, bottom=0.7 / h, left=0.08, right=0.97)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_erd(erd, times, ch, counts, title, path_ct, path_topo, vmax=60.0, method="median"):
    task_win = ERD_METHODS[method]["task"]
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
            for t0 in (0.0, task_win[0], task_win[1]):
                ax.axvline(t0, color=INK, lw=0.8, ls="-" if t0 == 0 else "--")
            ax.set_yticks(range(len(ch)), ch, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("time from START (s)")
    header(fig, f"{title}: ERD, channel x time ({method} baseline)", "")
    fig.subplots_adjust(top=0.88, right=0.86)
    fig.colorbar(im, cax=fig.add_axes([0.89, 0.3, 0.015, 0.4]), label="ERD / ERS (%)")
    fig.savefig(path_ct, dpi=150)
    plt.close(fig)

    info = mne.create_info(ch, FS, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"), on_missing="ignore")
    tm = (times >= task_win[0]) & (times <= task_win[1])
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for i, b in enumerate(BANDS):
        vals = {lab: erd[b][lab][:, tm].mean(axis=1) for lab in CLASSES}
        panels = [(vals[1], "left hand"), (vals[0], "right hand"), (vals[1] - vals[0], "left - right")]
        for j, (v, name) in enumerate(panels):
            im, _ = mne.viz.plot_topomap(v, info, axes=axes[i, j], show=False, cmap="RdBu_r", vlim=(-vmax, vmax), contours=0)
            axes[i, j].set_title(f"{b}: {name}", fontsize=10)
    header(fig, f"{title}: ERD topomaps ({method} baseline)", f"mean over {task_win[0]:g}-{task_win[1]:g} s after START; "
           "left - right: right-hand MI should give blue over C3 (left), left-hand MI over C4 (right)")
    fig.subplots_adjust(top=0.85, right=0.86)
    fig.colorbar(im, cax=fig.add_axes([0.89, 0.3, 0.015, 0.4]), label="ERD / ERS (%)")
    fig.savefig(path_topo, dpi=150)
    plt.close(fig)


# ---------------- 6b. time-frequency (Welch PSD, no baseline) ----------------
TFR_CH = ["C3", "Cz", "C4"]
TFR_FMAX = 40.0
TFR_WIN_S = 1.0        # sliding window for each time point
TFR_STEP_S = 0.1
TFR_NPERSEG = 250      # Welch segment inside the window: 0.5 s, 50 % overlap -> 2 Hz resolution


def welch_tf_epochs(x, ts, starts, ch_idx, fs=FS, epoch=EPOCH, win=TFR_WIN_S, step=TFR_STEP_S, nperseg=TFR_NPERSEG):
    """x (n, 32) raw uV -> (psd (n_ok, len(ch_idx), F, T) in uV^2/Hz, freqs, window centres, kept indices).
    1-45 Hz FIR, CAR over all channels; for each centre t in `epoch` (step `step`), Welch PSD of [t - win/2, t + win/2)."""
    import mne
    from scipy.signal import detrend, welch
    y = mne.filter.filter_data(detrend(x, axis=0, type="linear").T, fs, 1.0, 45.0, verbose=False)
    y = (y - y.mean(axis=0, keepdims=True))[ch_idx]
    half = int(round(win * fs / 2))
    centres = np.arange(epoch[0], epoch[1] + 1e-9, step)
    offs = np.round(centres * fs).astype(int)
    idx = np.searchsorted(ts, np.asarray(starts))
    ok = [j for j, i in enumerate(idx) if i + offs[0] - half >= 0 and i + offs[-1] + half <= y.shape[1]]
    if not ok:
        return None, None, None, []
    segs = np.stack([np.stack([y[:, idx[j] + o - half:idx[j] + o + half] for o in offs], axis=-2) for j in ok])
    freqs, psd = welch(segs, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)  # (n, ch, T, F)
    keep = freqs <= TFR_FMAX
    return np.moveaxis(psd[..., keep], -1, -2), freqs[keep], centres, ok


def session_tfr(sess, cache_dir, reject_uv):
    """-> ({label: mean PSD (ch, F, T) uV^2/Hz}, freqs, window centres, n per label) at TFR_CH; trials averaged, no baseline."""
    from errp_analysis import load_run, CH
    ch_idx = [CH.index(c) for c in TFR_CH]
    sums, counts, freqs, centres = {}, {lab: 0 for lab in CLASSES}, None, None
    for run in sess["runs"]:
        r = load_run(run["dir"], cache_dir)
        if r is None:
            continue
        trials = [t for t in run["trials"] if t["label"] in CLASSES]
        starts = np.array([t["start"] for t in trials]) - r["rec_epoch"]
        bad = broadband_reject(r["data"], r["ts"], starts, reject_uv)
        p, freqs, centres, ok = welch_tf_epochs(r["data"], r["ts"], starts, ch_idx)
        if p is None:
            continue
        for k, j in enumerate(ok):
            if j in bad:
                continue
            lab = trials[j]["label"]
            sums[lab] = sums.get(lab, 0) + p[k]
            counts[lab] += 1
    if not any(counts.values()):
        return None
    return {lab: sums[lab] / counts[lab] for lab in CLASSES if counts[lab]}, freqs, centres, counts


def fig_tfr(psd, freqs, centres, counts, title, path):
    """Rows: left hand, right hand (10 log10 PSD, dB) and left - right (dB difference); columns: TFR_CH."""
    db = {lab: 10 * np.log10(psd[lab]) for lab in psd}
    lo, hi = np.percentile(np.concatenate([db[1].ravel(), db[0].ravel()]), [2, 98])
    diff = db[1] - db[0]
    dmax = max(np.percentile(np.abs(diff), 98), 1e-6)
    ext = [centres[0], centres[-1], freqs[0], freqs[-1]]
    fig, axes = plt.subplots(3, len(TFR_CH), figsize=(12, 9.5), sharex=True, sharey=True)
    for j, c in enumerate(TFR_CH):
        for i, (lab, name) in enumerate(((1, f"left hand (n={counts[1]})"), (0, f"right hand (n={counts[0]})"))):
            im = axes[i, j].imshow(db[lab][j], aspect="auto", origin="lower", cmap="viridis", vmin=lo, vmax=hi, extent=ext,
                                   interpolation="bilinear")
            axes[i, j].set_title(f"{c}: {name}", fontsize=10)
        imd = axes[2, j].imshow(diff[j], aspect="auto", origin="lower", cmap="viridis", vmin=-dmax, vmax=dmax, extent=ext,
                                interpolation="bilinear")
        axes[2, j].set_title(f"{c}: left - right", fontsize=10)
        for i in range(3):
            ax = axes[i, j]
            ax.axvline(0.0, color="white", lw=0.8)
            for f0 in (BANDS["mu"][0], BANDS["mu"][1], BANDS["beta"][1]):
                ax.axhline(f0, color="white", lw=0.6, ls=":")
            ax.grid(False)
    for ax in axes[-1]:
        ax.set_xlabel("time from START (s), window centre")
    for ax in axes[:, 0]:
        ax.set_ylabel("frequency (Hz)")
    header(fig, f"{title}: time-frequency PSD (Welch)",
           f"{TFR_WIN_S:g} s windows every {TFR_STEP_S * 1000:g} ms, Welch {TFR_NPERSEG / FS:g} s segments, CAR; trial average, "
           "no baseline; mean over all of the session's trials of each hand; dotted = 8 / 13 / 30 Hz\n"
           "left - right (dB): expected low (dark) at C4, less power for left-hand MI, and high (bright) at C3")
    fig.subplots_adjust(top=0.87, right=0.87, hspace=0.3)
    fig.colorbar(im, cax=fig.add_axes([0.89, 0.42, 0.013, 0.4]), label="PSD (dB, uV^2/Hz)")
    fig.colorbar(imd, cax=fig.add_axes([0.89, 0.1, 0.013, 0.22]), label="left - right (dB)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------- 6c. whole-session spectrogram (Welch PSD, continuous) ----------------
SPEC_WIN_S = 2.0       # Welch window per time column
SPEC_STEP_S = 1.0
SPEC_NPERSEG = 500     # 1 s segments, 50 % overlap -> 1 Hz resolution


def continuous_welch(y, fs=FS, win=SPEC_WIN_S, step=SPEC_STEP_S, nperseg=SPEC_NPERSEG, fmax=TFR_FMAX):
    """y (ch, n) -> (psd (ch, F, T) uV^2/Hz, freqs, window centres in s from the first sample)."""
    from numpy.lib.stride_tricks import sliding_window_view
    from scipy.signal import welch
    w, st = int(round(win * fs)), int(round(step * fs))
    if y.shape[1] < w:
        return None, None, None
    segs = sliding_window_view(y, w, axis=1)[:, ::st]                       # (ch, T, w)
    freqs, psd = welch(segs, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    keep = freqs <= fmax
    centres = (np.arange(segs.shape[1]) * st + w / 2) / fs
    return np.moveaxis(psd[..., keep], -1, -2), freqs[keep], centres


def session_spectrogram(sess, cache_dir):
    """-> list of runs {name, t (minutes of trial time), freqs, psd (len(TFR_CH), F, T), span (start, end) minutes}.
    Each run is cropped to its first START .. last END (lobby / setup removed) and placed after the previous run."""
    import mne
    from scipy.signal import detrend
    from errp_analysis import load_run, CH
    ch_idx = [CH.index(c) for c in TFR_CH]
    out, t0 = [], None
    for run in sess["runs"]:
        r = load_run(run["dir"], cache_dir)
        if r is None:
            continue
        y = mne.filter.filter_data(detrend(r["data"], axis=0, type="linear").T, FS, 1.0, 45.0, verbose=False)
        y = (y - y.mean(axis=0, keepdims=True))[ch_idx]
        psd, freqs, centres = continuous_welch(y)
        if psd is None:
            continue
        abs_c = r["rec_epoch"] + r["ts"][0] + centres                       # absolute window centres
        first, last = run["trials"][0]["start"], run["trials"][-1]["end"]
        keep = (abs_c >= first) & (abs_c <= last)                              # trials only: lobby / setup cut out
        if not keep.any():
            continue
        t0 = 0.0 if t0 is None else t0
        t = (abs_c[keep] - first) / 60.0 + t0
        out.append({"name": run["name"], "t": t, "freqs": freqs, "psd": psd[..., keep], "span": (t0, t0 + (last - first) / 60.0)})
        t0 = out[-1]["span"][1]
    return out


def fig_session_spectrogram(runs, title, path):
    db = [10 * np.log10(r["psd"]) for r in runs]
    lo, hi = np.percentile(np.concatenate([d.ravel() for d in db]), [2, 98])
    fig, axes = plt.subplots(len(TFR_CH), 1, figsize=(13, 2.6 * len(TFR_CH) + 1.6), sharex=True, squeeze=False)
    for i, c in enumerate(TFR_CH):
        ax = axes[i, 0]
        for r, d in zip(runs, db):
            im = ax.pcolormesh(r["t"], r["freqs"], d[i], cmap="viridis", vmin=lo, vmax=hi, shading="nearest", rasterized=True)
            s, e = r["span"]
            if s > 0:
                ax.axvline(s, color="white", lw=1.5)
            if i == 0:
                ax.text((s + e) / 2, 1.02, r["name"], transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                        fontsize=9, color=INK2)
        for f0 in (BANDS["mu"][0], BANDS["mu"][1], BANDS["beta"][1]):
            ax.axhline(f0, color="white", lw=0.6, ls=":")
        ax.set_ylim(runs[0]["freqs"][0], runs[0]["freqs"][-1])
        ax.set_ylabel(f"{c}\nfrequency (Hz)")
        ax.grid(False)
    axes[-1, 0].set_xlabel("trial time (min): each run from its first START to its last END, runs placed side by side")
    header(fig, f"{title}: spectrogram of the whole session",
           f"Welch PSD, {SPEC_WIN_S:g} s windows every {SPEC_STEP_S:g} s ({SPEC_NPERSEG / FS:g} s segments), CAR; "
           "lobby / setup time removed; white lines = run boundaries; dotted = 8 / 13 / 30 Hz")
    fig.subplots_adjust(top=1 - 1.5 / (2.6 * len(TFR_CH) + 1.6), right=0.88, hspace=0.25)
    fig.colorbar(im, cax=fig.add_axes([0.9, 0.25, 0.012, 0.5]), label="PSD (dB, uV^2/Hz)")
    fig.savefig(path, dpi=150)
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
    ap.add_argument("--no_saliency", action="store_true")
    ap.add_argument("--erd_baseline", choices=list(ERD_METHODS), default="median",
                    help="median = erd_topomap_analysis.py method (per-run median whole-trial power, task included); prestart = -1.5 to -0.5 s before START")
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
        sess["sprt_params"] = sp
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
    for sess in sessions:
        if any(r["blocks"] for r in sess["runs"]):
            fig_sprt_accuracy([sess], os.path.join(out, f"p3_sprt_accuracy_{sess['name']}.png"), subject)

    if not args.no_erd:
        task_win = ERD_METHODS[args.erd_baseline]["task"]
        L.append(f"6) ERD, {args.erd_baseline} baseline: task {task_win[0]:g}-{task_win[1]:g} s after START; {ERD_METHODS[args.erd_baseline]['desc']}")
        if args.erd_baseline == "median":
            L.append("   note: the baseline contains the task window, so ERD is compressed towards 0, and dividing by a median biases "
                     "values upwards (power is right-skewed); left - right differences are the most reliable part")
        L.append(f"   (CAR; "
                 f"rejection: 1-40 Hz peak-to-peak > {args.reject_uv:g} uV on > 1/4 of channels)")
        cache = os.path.join(out, "_eeg_cache")
        for sess in sessions:
            res = session_erd(sess, cache, args.reject_uv, args.erd_baseline)
            if res is None:
                L.append(f"   {sess['name']}: no EEG")
                continue
            erd, times, ch, counts, n_rej, flagged = res
            tm = (times >= task_win[0]) & (times <= task_win[1])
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
                    os.path.join(out, f"erd_chan_time_{sess['name']}.png"), os.path.join(out, f"erd_topomap_{sess['name']}.png"),
                    method=args.erd_baseline)
            tf = session_tfr(sess, cache, args.reject_uv)
            if tf is not None:
                fig_tfr(*tf, f"sub{subject} {sess['name']}", os.path.join(out, f"tfr_{sess['name']}.png"))
                L.append(f"     time-frequency figure (Welch PSD, no baseline): tfr_{sess['name']}.png ({', '.join(TFR_CH)}, "
                         f"up to {TFR_FMAX:g} Hz)")
            spec = session_spectrogram(sess, cache)
            if spec:
                fig_session_spectrogram(spec, f"sub{subject} {sess['name']}", os.path.join(out, f"spectrogram_{sess['name']}.png"))
                L.append(f"     whole-session spectrogram: spectrogram_{sess['name']}.png ({', '.join(TFR_CH)}, "
                         f"{SPEC_WIN_S:g} s Welch windows every {SPEC_STEP_S:g} s)")

    if not args.no_saliency:
        L.append("")
        L.append(f"7) saliency (SmoothGrad, {SAL_NT_SAMPLES} samples, noise sd {SAL_NOISE:g} x input sd, true class): 1 s windows every "
                 f"{SAL_STEP_S * 1000:g} ms from START + {SAL_FIRST_S:g} s to the vote, preprocessed as online; same windows for every model")
        for sess in sessions:
            r = session_saliency(sess, os.path.join(out, "_eeg_cache"))
            if r is None:
                L.append(f"   {sess['name']}: no EEG")
                continue
            res, ch, ckpts = r
            for n, s in res.items():
                reg = region_shares(s["spatial"]["all"], ch)
                bs = band_shares(s["freqs"], s["psd"])
                top = sorted(zip(s["spatial"]["all"], ch), reverse=True)[:5]
                L.append(f"   {sess['name']} {n:7s} {os.path.basename(ckpts[n]):10s} acc {s['acc'] * 100:5.1f}% (n={s['n']} windows) | "
                         + " ".join(f"{k} {v * 100:.0f}%" for k, v in reg.items()) + " | "
                         + " ".join(f"{k} {v * 100:.0f}%" for k, v in bs.items()))
                L.append(f"   {'':12s} top channels: " + ", ".join(f"{c} {v * 100:.1f}%" for v, c in top))
            fig_saliency(res, ch, ckpts, f"sub{subject} {sess['name']}", os.path.join(out, f"saliency_topomap_{sess['name']}.png"),
                         os.path.join(out, f"saliency_spectrum_{sess['name']}.png"))
        L.append("   acc = window accuracy on this session's trials. The final checkpoints were finetuned on these same trials, so their "
                 "acc is in-sample and overstated; only the starting model's acc is a fair test.")
        L.append(f"   regions: " + "; ".join(f"{r} = {', '.join(c)}" for r, c in REGIONS.items()) +
                 f" (shares of 22 channels; uniform would be {9 / 22 * 100:.0f}% / {7 / 22 * 100:.0f}% / {6 / 22 * 100:.0f}%)")

    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\noutputs in {out}")


if __name__ == "__main__":
    main()
