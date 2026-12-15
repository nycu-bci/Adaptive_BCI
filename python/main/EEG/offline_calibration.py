"""
Offline training of M0 / M1 for the biased-feedback experiment.

Runs automatically at the end of a phase, or by hand.

  M0 : from checkpoint_main/cA_000.pth, on the assisted-calibration runs.
       The first `m0_skip_trials` trials of the first assisted run are
       left out (the participant is still getting used to the task).
  M1 : from M0, on the standard-calibration runs (default).
       include_assisted=True adds the assisted runs too (pilot comparison).

Data: the run{N}/data_*.pt files written online (trial x channel x sample,
START .. START + 4 s). Windows, preprocessing and channel subset are the
online ones (prepare_calibration_dataset: 1 s windows every 0.1 s, CAR
across the model's channels, 1-40 Hz band-pass). Trials (not windows) are
split 80 / 20 per class with a fixed seed; the epoch with the lowest
validation loss is kept (early stopping). Plain cross-entropy, no failure
weighting.

Output: sub{S}/ses{N}/models/m0.pth (or m1.pth) plus m0.json with the
validation accuracy per hand, the data used and the training time.

Manual use (e.g. pilot comparison of M1 with / without assisted data):
  python -m main.EEG.offline_calibration --subject 01 --session 1 \\
      --model m1 --include_assisted --out m1_with_assisted
"""

import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_python_dir = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if _python_dir not in sys.path:
    sys.path.insert(0, _python_dir)

import main.Utils.config as config  # noqa: E402
from main.EEG.EEG_Train import prepare_calibration_dataset  # noqa: E402
from main.Utils import session_plan  # noqa: E402

MODELS_DIRNAME = "models"


def models_dir(session_dir):
    d = os.path.join(session_dir, MODELS_DIRNAME)
    os.makedirs(d, exist_ok=True)
    return d


def model_path(session_dir, name):
    return os.path.join(session_dir, MODELS_DIRNAME, f"{name}.pth")


def load_run_trials(run_dir):
    """Load every data_*.pt of a run, in file-name (= time) order.

    Returns (x (T, C, S), y (T,), trial_ids (T,)), or None without data.
    """
    xs, ys, ids = [], [], []
    for path in sorted(glob.glob(os.path.join(run_dir, "data_*.pt"))):
        d = torch.load(path, map_location="cpu", weights_only=False)
        x = np.asarray(d["x_data"])
        if x.ndim != 3 or len(x) == 0:
            continue
        xs.append(x)
        ys.append(np.asarray(d["y_data"]).astype(int))
        tid = d.get("trial_ids")
        ids.append(
            np.asarray(tid).astype(int)
            if tid is not None
            else np.full(len(x), -1)
        )
    if not xs:
        return None
    n = min(
        x.shape[2] for x in xs
    )  # same length for every trial (online segments are capped at 4 s)
    return (
        np.concatenate([x[:, :, :n] for x in xs]),
        np.concatenate(ys),
        np.concatenate(ids),
    )


def gather(session_dir, phases, skip_first=None):
    """Collect the trials of the counted runs of `phases`.

    skip_first=(phase, n) drops trial ids < n of that phase's first run.
    Returns (x, y, used); used lists {run, phase, n_trials, skipped}.
    """
    xs, ys, used = [], [], []
    for phase in phases:
        runs = session_plan.runs_of_phase(session_dir, phase)
        for k, (n, d, _) in enumerate(runs):
            data = load_run_trials(d)
            if data is None:
                used.append(
                    {"run": n, "phase": phase, "n_trials": 0, "skipped": 0}
                )
                continue
            x, y, ids = data
            keep = np.ones(len(x), dtype=bool)
            if skip_first and skip_first[0] == phase and k == 0:
                keep = ids >= int(skip_first[1])
            xs.append(x[keep])
            ys.append(y[keep])
            used.append(
                {
                    "run": n,
                    "phase": phase,
                    "n_trials": int(keep.sum()),
                    "skipped": int((~keep).sum()),
                }
            )
    if not xs:
        return None, None, used
    n = min(x.shape[2] for x in xs)
    return np.concatenate([x[:, :, :n] for x in xs]), np.concatenate(ys), used


def split_trials(y, val_fraction, seed):
    """Stratified trial split -> (train idx, val idx)."""
    rng = np.random.RandomState(seed)
    train, val = [], []
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        val.extend(idx[:n_val].tolist())
        train.extend(idx[n_val:].tolist())
    return np.array(sorted(train), dtype=int), np.array(sorted(val), dtype=int)


def _windows(x, y):
    ds = prepare_calibration_dataset([x], [y], [np.zeros(len(y), dtype=bool)])
    if ds is None:
        return None
    X, Y, _ = ds.tensors
    return X, Y.argmax(dim=1)


def _evaluate(model, X, Y, device, batch=256):
    model.eval()
    losses, preds = [], []
    crit = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(X), batch):
            stop = i + batch
            xb, yb = X[i:stop].to(device), Y[i:stop].to(device)
            out = model(xb.squeeze(1))
            losses.append(crit(out, yb).item())
            preds.append(out.argmax(dim=1).cpu())
    pred = torch.cat(preds)
    acc = {}
    for label, name in ((1, "left"), (0, "right")):
        m = Y == label
        acc[name] = (
            float((pred[m] == label).float().mean()) if m.any() else None
        )
    return sum(losses) / len(X), float((pred == Y).float().mean()), acc


def train_offline(
    start_ckpt, x, y, out_path, settings=None, device=None, log=print
):
    """Fine-tune start_ckpt on trials x (T, C_active, S) and labels y.

    Keeps the epoch with the best validation loss and saves it to
    out_path. Returns the metrics dict (also written next to out_path as
    .json).
    """
    s = dict(config.EXPERIMENT_OFFLINE)
    s.update(settings or {})
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    seed = int(s["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    ckpt = torch.load(start_ckpt, map_location="cpu", weights_only=False)
    n_chans = int(ckpt.get("n_chans", config.N_CHANNELS))
    positions = config.channel_positions(n_chans)
    x = np.asarray(x)[:, positions, :]
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        raise ValueError("training data must contain both hands")

    tr, va = split_trials(y, float(s["val_fraction"]), seed)
    train_w, val_w = _windows(x[tr], y[tr]), (
        _windows(x[va], y[va]) if len(va) else None
    )
    if train_w is None:
        raise ValueError("no training windows (trials shorter than 1 s?)")
    Xtr, Ytr = train_w

    model = config.USE_MODEL(
        **dict(config.LOAD_MODEL_PARAM, channels=n_chans)
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    opt = torch.optim.Adam(model.parameters(), lr=float(s["lr"]))
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        torch.utils.data.TensorDataset(Xtr, Ytr),
        batch_size=int(s["batch_size"]),
        shuffle=True,
        generator=gen,
    )

    t0 = time.perf_counter()
    start_eval = _evaluate(model, *val_w, device) if val_w else None
    best = (
        start_eval[0] if start_eval else float("inf"),
        -1,
        {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    )
    history, bad = [], 0
    for epoch in range(int(s["max_epochs"])):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb.squeeze(1)), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        train_loss = total / len(Xtr)
        if val_w:
            val_loss, val_acc, _ = _evaluate(model, *val_w, device)
        else:
            val_loss, val_acc = train_loss, None
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": None if val_acc is None else round(val_acc, 4),
            }
        )
        if val_loss < best[0]:
            best = (
                val_loss,
                epoch,
                {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                },
            )
            bad = 0
        else:
            bad += 1
            if bad >= int(s["patience"]):
                break
    seconds = time.perf_counter() - t0

    model.load_state_dict(best[2])
    final = _evaluate(model, *val_w, device) if val_w else None
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save({"model_state_dict": best[2], "n_chans": n_chans}, out_path)
    metrics = {
        "start_checkpoint": start_ckpt,
        "out": out_path,
        "n_chans": n_chans,
        "n_trials": int(len(y)),
        "n_trials_left": int((y == 1).sum()),
        "n_trials_right": int((y == 0).sum()),
        "n_train_trials": int(len(tr)),
        "n_val_trials": int(len(va)),
        "n_train_windows": int(len(Xtr)),
        "best_epoch": best[1],
        "seconds": round(seconds, 2),
        "device": str(device),
        "settings": s,
        "val_before": (
            None
            if start_eval is None
            else {
                "loss": round(start_eval[0], 4),
                "acc": round(start_eval[1], 4),
                "acc_left": start_eval[2]["left"],
                "acc_right": start_eval[2]["right"],
            }
        ),
        "val_after": (
            None
            if final is None
            else {
                "loss": round(final[0], 4),
                "acc": round(final[1], 4),
                "acc_left": final[2]["left"],
                "acc_right": final[2]["right"],
                "left_minus_right": (
                    None
                    if None in final[2].values()
                    else round(final[2]["left"] - final[2]["right"], 4)
                ),
            }
        ),
        "history": history,
    }
    with open(
        os.path.splitext(out_path)[0] + ".json", "w", encoding="utf-8"
    ) as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    va_txt = ""
    if final is not None:
        va_txt = f"val acc {final[1]:.3f}"
        if None not in final[2].values():
            va_txt += (
                f" (左 {final[2]['left']:.3f}"
                f" / 右 {final[2]['right']:.3f})"
            )
    log(
        f"{config.TAGS.INFO.value} 離線訓練完成 "
        f"{os.path.basename(out_path)}: best epoch {best[1]}, {va_txt}, "
        f"{seconds:.1f}s"
    )
    return metrics


def train_phase_model(
    session_dir, name, include_assisted=None, out_name=None, log=print
):
    """Train M0 or M1 (name "m0" / "m1") and return its metrics.

    Raises when the data or the start model is missing.
    """
    exp = config.EXPERIMENT
    assisted_skip = ("assisted", int(exp["m0_skip_trials"]))
    if name == "m0":
        start = os.path.join(
            config.EEG_CHECKPOINT_MAIN_BASE_FILE, "cA_000.pth"
        )
        phases, skip = ["assisted"], assisted_skip
    elif name == "m1":
        start = model_path(session_dir, "m0")
        include = include_assisted
        if include is None:
            include = exp["m1_include_assisted"]
        if include:
            phases, skip = ["assisted", "standard"], assisted_skip
        else:
            phases, skip = ["standard"], None
    else:
        raise ValueError("name must be m0 or m1")
    if not os.path.exists(start):
        raise FileNotFoundError(f"start model not found: {start}")
    x, y, used = gather(session_dir, phases, skip)
    if x is None:
        raise ValueError(f"no data for {name} in {phases}: {used}")
    runs_txt = ", ".join(
        f"run{u['run']}({u['phase']}, {u['n_trials']} trials"
        + (f", 略過 {u['skipped']}" if u["skipped"] else "")
        + ")"
        for u in used
    )
    log(
        f"{config.TAGS.INFO.value} 開始訓練 {name.upper()}："
        f"起點 {os.path.basename(start)}，資料 {runs_txt}"
    )
    out = model_path(session_dir, out_name or name)
    models_dir(session_dir)
    metrics = train_offline(start, x, y, out, log=log)
    metrics["data_runs"] = used
    with open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def main():
    import main.Utils.global_value as global_value

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--subject", required=True)
    p.add_argument("--session", required=True)
    p.add_argument("--model", choices=["m0", "m1"], required=True)
    p.add_argument(
        "--include_assisted",
        action="store_true",
        help="M1 only: add the assisted-calibration runs",
    )
    p.add_argument(
        "--out",
        default=None,
        help="output name inside models/ (default m0 / m1; use another "
        "name to avoid replacing the model the experiment uses)",

    )
    a = p.parse_args()
    global_value.subject, global_value.session = a.subject, a.session
    train_phase_model(
        config.getSessionDir(),
        a.model,
        include_assisted=a.include_assisted or None,
        out_name=a.out,
    )


if __name__ == "__main__":
    main()
