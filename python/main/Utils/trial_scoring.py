"""
Per-trial scoring of the live predictions logged by the A/B predictors.
  - unity_vote:  replica of Unity's AutoSaber vote (last 100 predictions, weights 1 -> 5, oldest -> newest)
  - window_vote: majority vote of the predictions inside a trial (tie -> higher mean class-1 probability)
"""
import main.Utils.config as config
import main.Utils.global_value as global_value

HISTORY_LENGTH = 100  # Unity Config.PredictionHistoryLength


def snapshot_logs():
    with global_value.prediction_log_lock:
        return {name: list(log) for name, log in global_value.prediction_logs.items()}


def unity_vote(preds):
    """preds: 0/1 predictions, oldest first. Returns 0/1, or None if fewer than 2 predictions."""
    preds = preds[-HISTORY_LENGTH:]
    n = len(preds)
    if n < 2:
        return None
    total, count1 = 0.0, 0
    for i, p in enumerate(preds):
        weight = 1.0 + 4.0 * i / (n - 1)
        total += weight
        if p == 1:
            count1 += round(weight)  # C# Mathf.RoundToInt also rounds half to even
    return 1 if count1 >= total / 2.0 else 0


def window_vote(entries):
    """entries: [(t, pred, prob1)]. Majority vote; tie -> class with higher mean probability. None if empty."""
    if not entries:
        return None
    n1 = sum(1 for _, p, _ in entries if p == 1)
    n0 = len(entries) - n1
    if n1 != n0:
        return 1 if n1 > n0 else 0
    mean1 = sum(q for _, _, q in entries) / len(entries)
    return 1 if mean1 > 0.5 else 0


def unity_vote_at(log, t):
    """Unity-style vote from the model's predictions made up to time t."""
    return unity_vote([p for ts, p, _ in log if ts <= t])


def model_prediction_suffix(end_ts, logs=None):
    """Text appended to a trial's END log line."""
    logs = logs if logs is not None else snapshot_logs()
    at = end_ts - config.PREDICTION_LOG_OFFSET_S
    vals = {}
    for name in ("A", "B"):
        v = unity_vote_at(logs[name], at)
        vals[name] = "NA" if v is None else v
    return (f"MODEL_PREDICTION: A={vals['A']} B={vals['B']} "
            f"LIVE={global_value.live_model} AT: {at:.3f}")


def score_block(trials, logs=None):
    """trials: {idx: {'start','end','label',...}}. Returns {name: (n_correct, n_scored)} using window_vote per trial."""
    logs = logs if logs is not None else snapshot_logs()
    out = {}
    for name in ("A", "B"):
        correct = scored = 0
        for t in trials.values():
            if 'start' not in t or 'end' not in t or 'label' not in t:
                continue
            vote = window_vote([e for e in logs[name] if t['start'] <= e[0] <= t['end']])
            if vote is None:
                continue
            scored += 1
            correct += int(vote == t['label'])
        out[name] = (correct, scored)
    return out
