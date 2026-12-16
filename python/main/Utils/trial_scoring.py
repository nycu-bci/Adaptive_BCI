"""
Per-trial scoring of the A/B predictors from Unity's real result.
  - unity_vote:  replica of Unity's AutoSaber vote (last 100 predictions, weights 1 -> 5, oldest -> newest)
  - score_block: vote time = CUT / WRONG_CUT timestamp (fallback END - PREDICTION_LOG_OFFSET_S).
                 The broadcasting model is scored by Unity's result (CUT correct, WRONG_CUT / no CUT wrong),
                 the other model by unity_vote_at() at that same timestamp.
  - vote flag:   "Unity is about to vote" window, used to delay swapping in new weights
  - dump_predictions: all predictions of the current run -> run{N}/predictions.csv
"""
import csv
import os
import time

import numpy as np
import main.Utils.config as config
import main.Utils.global_value as global_value

HISTORY_LENGTH = 100  # Unity Config.PredictionHistoryLength
VOTE_WAIT_TIMEOUT_S = 3.0  # wait_vote_flag_off 最久等多久


def snapshot_logs():
    with global_value.prediction_log_lock:
        return {name: list(log) for name, log in global_value.prediction_logs.items()}


def unity_vote(preds):
    """Unity's weighted vote on 0/1 predictions (oldest first).

    Returns 0/1, or None if fewer than 2 predictions. Same arithmetic as
    Unity (BrainVote.cs / AutoSaber): float32 weights
    Mathf.Lerp(1, 5, i / (n - 1)), float32 running total, RoundToInt
    (half to even) of each left-hand weight, left if count1 >= total / 2.
    """
    preds = preds[-HISTORY_LENGTH:]
    n = len(preds)
    if n < 2:
        return None
    f32 = np.float32
    total, count1 = f32(0.0), 0
    denom = f32(n - 1)
    for i, p in enumerate(preds):
        tt = min(max(f32(i) / denom, f32(0.0)), f32(1.0))
        weight = f32(1.0) + f32(4.0) * tt
        total = f32(total + weight)
        if p == 1:
            # C# Mathf.RoundToInt also rounds half to even
            count1 += int(round(float(weight)))
    return 1 if f32(count1) >= total / f32(2.0) else 0


def window_vote(entries):
    """entries: [(t, pred, prob1)]. Majority vote; tie -> class with higher mean probability. None if empty.
    Not used online any more (whole-trial vote); kept for recomputing from predictions.csv."""
    if not entries:
        return None
    n1 = sum(1 for e in entries if e[1] == 1)
    n0 = len(entries) - n1
    if n1 != n0:
        return 1 if n1 > n0 else 0
    mean1 = sum(e[2] for e in entries) / len(entries)
    return 1 if mean1 > 0.5 else 0


def unity_vote_at(log, t):
    """Unity-style vote from the model's raw predictions made up to time t."""
    return unity_vote([e[1] for e in log if e[0] <= t])


def sent_values_up_to(log, t):
    """Return the 0/1 the model actually sent to Unity up to time t.

    Entries without a sent value are skipped.
    """
    return [e[3] for e in log
            if e[0] <= t and len(e) > 3 and e[3] is not None]


def sent_vote_at(log, t):
    """Unity-style vote from what was sent (after label flip / sham).

    Should equal Unity's own result.
    """
    return unity_vote(sent_values_up_to(log, t))


def changed_in_vote_window(log, t):
    """Count the changed (flip / sham) values among the last sent ones.

    Looks at the last HISTORY_LENGTH sent values up to time t.
    """
    entries = [e for e in log
               if e[0] <= t and len(e) > 4 and e[3] is not None]
    return sum(1 for e in entries[-HISTORY_LENGTH:] if e[4])


def vote_info(t):
    """trial dict from the log -> (vote_ts, unity_correct). vote_ts falls back to END - offset; None if no END either.
    unity_correct: True with a CUT, False with a WRONG_CUT or no CUT (the broadcasting model's exact result)."""
    if t.get('cut'):
        return t['cut'][-1], True
    if 'wrong_cut' in t:
        return t['wrong_cut'], False
    if 'end' in t:
        return t['end'] - config.PREDICTION_LOG_OFFSET_S, False
    return None, False


def model_prediction_suffix(end_ts, logs=None, vote_ts=None, live=None):
    """Text appended to a trial's END log line. AT = the trial's vote time when known, else END - offset."""
    logs = logs if logs is not None else snapshot_logs()
    at = vote_ts if vote_ts is not None else end_ts - config.PREDICTION_LOG_OFFSET_S
    live = live or global_value.broadcast_model or global_value.live_model
    vals = {}
    for name in ("A", "B"):
        v = unity_vote_at(logs[name], at)
        vals[name] = "NA" if v is None else v
    return (f"MODEL_PREDICTION: A={vals['A']} B={vals['B']} "
            f"LIVE={live} AT: {at:.3f}")


def score_block(trials, logs=None, trial_live=None, raw_for_live=None):
    """
    trials: {idx: {'end','label','cut'?,'wrong_cut'?}} from the log; trial_live: {idx: broadcasting model at the vote}.
    raw_for_live: score the broadcasting model from its own raw
    predictions too (biased-feedback experiment, where Unity's result
    comes from flipped / sham values). Default: True when an experiment
    is running.
    Returns (scores, per_trial): scores = {name: (n_correct, n_scored)};
    per_trial = {idx: {'vote_ts', 'live', 'unity', 'A': bool|None,
    'B': bool|None}} (None = could not be scored).
    """
    if raw_for_live is None:
        raw_for_live = global_value.experiment is not None
    logs = logs if logs is not None else snapshot_logs()
    trial_live = trial_live if trial_live is not None else global_value.trial_live
    default_live = global_value.broadcast_model or global_value.live_model
    per_trial = {}
    for idx in sorted(trials):
        t = trials[idx]
        if 'end' not in t or 'label' not in t:
            continue
        vote_ts, unity_correct = vote_info(t)
        live = trial_live.get(idx, default_live)
        res = {'vote_ts': vote_ts, 'live': live, 'unity': unity_correct}
        for name in ("A", "B"):
            if name == live and not raw_for_live:
                res[name] = unity_correct
            else:
                v = unity_vote_at(logs[name], vote_ts)
                res[name] = None if v is None else (v == t['label'])
        per_trial[idx] = res
    scores = {}
    for name in ("A", "B"):
        results = [r[name] for r in per_trial.values() if r[name] is not None]
        scores[name] = (sum(results), len(results))
    return scores, per_trial


# ---- vote flag：Unity 快要投票的時間窗，這段時間不載入新權重 ----
def current_vote_offset():
    m = global_value.measured_vote_offset
    return m if m is not None else config.VOTE_OFFSET_S


def on_trial_start(idx, ts):
    global_value.trial_start_ts[idx] = ts
    global_value.vote_on_at = ts + current_vote_offset() - config.SWAP_GUARD_S


def on_trial_vote(idx, ts):
    """CUT / WRONG_CUT 到達：旗標關閉，並用 START -> 投票的實測秒數更新 vote offset"""
    start = global_value.trial_start_ts.get(idx)
    if start is not None and ts > start:
        global_value.measured_vote_offset = ts - start
    global_value.vote_on_at = None
    global_value.trial_live[idx] = global_value.broadcast_model or global_value.live_model


def on_trial_end(idx):
    global_value.vote_on_at = None  # 保險：沒有投票行 (舊版 Unity) 時也要關
    global_value.trial_live.setdefault(idx, global_value.broadcast_model or global_value.live_model)


def vote_flag_on(now=None):
    on_at = global_value.vote_on_at
    return on_at is not None and (time.time() if now is None else now) >= on_at


def wait_vote_flag_off(timeout=VOTE_WAIT_TIMEOUT_S, poll=0.02):
    """等到 vote flag 關閉才回傳 True；逾時回傳 False (呼叫端仍會繼續換模型)"""
    deadline = time.time() + timeout
    while vote_flag_on():
        if time.time() >= deadline:
            return False
        time.sleep(poll)
    return True


def dump_predictions(path=None, since=None):
    """把本 run 的所有預測 (A、B) 寫成 run{N}/predictions.csv

    欄位：model, time, pred (原始判決), prob1, sent (送給 Unity 的 0/1，
    只有 live 模型有), changed (sent 被改 label / 假回饋改過 = 1)
    """
    path = path or os.path.join(config.getRunDataDir(), "predictions.csv")
    since = global_value.run_start_time if since is None else since
    logs = snapshot_logs()
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "time", "pred", "prob1", "sent", "changed"])
        for name in ("A", "B"):
            for e in logs[name]:
                if e[0] >= since:
                    sent, changed = "", ""
                    if len(e) > 3 and e[3] is not None:
                        sent = e[3]
                        changed = int(bool(e[4])) if len(e) > 4 else ""
                    w.writerow([name, f"{e[0]:.3f}", e[1], f"{e[2]:.4f}",
                                sent, changed])

    return path
