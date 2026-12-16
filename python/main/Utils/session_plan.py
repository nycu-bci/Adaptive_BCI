"""
Daily schedule of the biased-feedback experiment and progress bookkeeping.

No torch / EEG / Unity needed.

A day (= one --session) runs four phases in order:
    assisted (BeatSaber scene, sham feedback)
    -> standard (task scene, M0)
    -> bias (task scene, label flip)
    -> washout (task scene, frozen M1)
Run counts per phase come from config.json "experiment.runs".

Progress = the completed runs of this session, read from
run{N}/run_info.json. A run counts when status == "completed" (it
returned to the lobby), valid is true (right scene for its phase) and
redo is not set. A run that never returned to the lobby (Python crashed
or was closed) stays "started" and does not count, so the same phase is
repeated. --redo_last marks the last counted run redo=true.

Models follow the counted runs: M0 / M1 are retrained when the runs they
were trained on are no longer the counted ones, and a bias run starts
from the end checkpoint of the last counted bias run, so a redone or
crashed run leaves no trace in the models.
"""

import json
import os
import re

PHASES = ("assisted", "standard", "bias", "washout")
PHASE_NAMES_ZH = {
    "assisted": "輔助校正",
    "standard": "標準校正",
    "bias": "偏誤",
    "washout": "洗除",
    "extra": "額外",
}
SCENE_OF = {
    "assisted": "beatsaber",
    "standard": "task",
    "bias": "task",
    "washout": "task",
    "extra": "task",
}
SCENE_NAMES_ZH = {
    "beatsaber": "BeatSaber 歌曲（MI 模式，有光劍）",
    "task": "MI 任務",
}
GROUPS = ("adaptive", "static")
BIASES = ("left", "right")
RUN_INFO = "run_info.json"
DEFAULT_RUNS = {"assisted": 2, "standard": 2, "bias": 4, "washout": 2}


class SessionPlan:
    def __init__(self, runs=None):
        runs = dict(DEFAULT_RUNS if runs is None else runs)
        missing = [p for p in PHASES if p not in runs]
        if missing:
            raise ValueError(f"experiment.runs is missing {missing}")
        self.runs = {p: int(runs[p]) for p in PHASES}
        if self.runs["assisted"] < 1 or self.runs["standard"] < 1:
            raise ValueError(
                "assisted and standard need at least 1 run each "
                "(M0 / M1 are trained at their end)"
            )

    @property
    def total(self):
        return sum(self.runs.values())

    def phase_at(self, n_completed):
        """Return the run that follows n_completed completed runs.

        Returns (phase, index in phase from 1, runs in phase); past the end
        of the day ("extra", n_completed - total + 1, 0).
        """
        k = int(n_completed)
        for phase in PHASES:
            if k < self.runs[phase]:
                return phase, k + 1, self.runs[phase]
            k -= self.runs[phase]
        return "extra", k + 1, 0

    def training_due(self, n_completed):
        """Return the model to train once n_completed runs are done.

        "m0" right after the last assisted run, "m1" right after the last
        standard run, else None.
        """
        if n_completed == self.runs["assisted"]:
            return "m0"
        if n_completed == self.runs["assisted"] + self.runs["standard"]:
            return "m1"
        return None

    def models_needed(self, n_completed):
        """Offline models that must exist before the next run can start."""
        need = []
        if n_completed >= self.runs["assisted"]:
            need.append("m0")
        if n_completed >= self.runs["assisted"] + self.runs["standard"]:
            need.append("m1")
        return need


def model_assignment(
    phase, group, base, m0, m1, adaptive_chain=None, static_chain=None
):
    """Decide which checkpoints A and B load for a run.

    Also returns which one is updated and what feedback Unity gets. A is
    always the live model (its predictions reach Unity); B is only
    recorded and scored.
      assisted : A = B = base (cA_000), sham feedback, no update
      standard : A = B = M0, real feedback, no update
      bias     : adaptive -> A = latest of A's chain (starts at M1),
                             updated; B = M1 frozen
                 static   -> A = M1 frozen; B = latest of B's chain
                             (starts at M1), updated, never shown
                 both     -> label flip on what A sends
      washout / extra : A = B = M1 frozen, real feedback
    """
    if group not in GROUPS:
        raise ValueError(f"group must be one of {GROUPS}")
    if phase == "assisted":
        return {"A": base, "B": base, "update": None, "feedback": "sham"}
    if phase == "standard":
        return {"A": m0, "B": m0, "update": None, "feedback": "real"}
    if phase == "bias":
        if group == "adaptive":
            return {
                "A": adaptive_chain or m1,
                "B": m1,
                "update": "A",
                "feedback": "flip",
            }
        return {
            "A": m1,
            "B": static_chain or m1,
            "update": "B",
            "feedback": "flip",
        }
    if phase in ("washout", "extra"):
        return {"A": m1, "B": m1, "update": None, "feedback": "real"}
    raise ValueError(f"unknown phase {phase!r}")


def should_update(phase, valid, update_model, trial_idx, interval):
    """Return True when the fixed schedule asks for an update now.

    Only in a valid bias run, after every `interval`-th trial (trial idx
    from 0). No accuracy gate.
    """
    return (
        phase == "bias"
        and bool(valid)
        and update_model is not None
        and (int(trial_idx) + 1) % int(interval) == 0
    )


# ---- run_info.json ----
def run_number(name):
    m = re.fullmatch(r"run(\d+)", name)
    return int(m.group(1)) if m else None


def read_run_info(run_dir):
    path = os.path.join(run_dir, RUN_INFO)
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_run_info(run_dir, info):
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, RUN_INFO)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return path


def update_run_info(run_dir, **changes):
    info = read_run_info(run_dir) or {}
    info.update(changes)
    write_run_info(run_dir, info)
    return info


def counts(info):
    return (
        bool(info)
        and info.get("status") == "completed"
        and bool(info.get("valid"))
        and not info.get("redo")
    )


def list_runs(session_dir):
    """[(run number, run dir, info or None)] sorted by run number."""
    if not os.path.isdir(session_dir):
        return []
    out = []
    for name in os.listdir(session_dir):
        n = run_number(name)
        d = os.path.join(session_dir, name)
        if n is not None and os.path.isdir(d):
            out.append((n, d, read_run_info(d)))
    return sorted(out)


def completed_runs(session_dir):
    """Counted runs in order: [(run number, run dir, info)]."""
    return [(n, d, i) for n, d, i in list_runs(session_dir) if counts(i)]


def runs_of_phase(session_dir, phase):
    return [
        (n, d, i)
        for n, d, i in completed_runs(session_dir)
        if i.get("phase") == phase
    ]


def model_phases(name, include_assisted=False):
    """Phases whose counted runs train M0 / M1."""
    if name == "m0":
        return ["assisted"]
    if name == "m1":
        return ["assisted", "standard"] if include_assisted else ["standard"]
    raise ValueError("name must be m0 or m1")


def model_runs(session_dir, name, include_assisted=False):
    """Run numbers M0 / M1 would be trained on now, in training order."""
    return [
        n
        for phase in model_phases(name, include_assisted)
        for n, _, _ in runs_of_phase(session_dir, phase)
    ]


def mark_redo_last(session_dir):
    """Make the last counted run no longer count (--redo_last).

    Returns its run number, or None if there is none.
    """
    done = completed_runs(session_dir)
    if not done:
        return None
    n, d, _ = done[-1]
    update_run_info(d, redo=True)
    return n


def check_other_sessions(subject_dir, session, group, bias):
    """Compare this session with the subject's other sessions.

    Returns warnings when another session used a different group or the
    same bias direction. Reads the run_config.json args written by
    main_start.
    """

    warnings = []
    if not os.path.isdir(subject_dir):
        return warnings
    for name in sorted(os.listdir(subject_dir)):
        m = re.fullmatch(r"ses(\d+)", name)
        if (
            not m
            or m.group(1) == str(session).lstrip("0")
            or name == f"ses{session}"
        ):
            continue
        try:
            with open(
                os.path.join(subject_dir, name, "run_config.json"),
                encoding="utf-8",
            ) as f:
                args = json.load(f).get("args", {})
        except (OSError, ValueError):
            continue
        if not args.get("group"):
            continue
        if args.get("group") != group:
            warnings.append(
                f"{name} 的組別是 {args.get('group')}，這次是 {group}（同一位受試者組別應相同）"
            )
        if args.get("bias") == bias:
            warnings.append(f"{name} 的偏誤方向也是 {bias}（兩天應該相反）")
    return warnings
