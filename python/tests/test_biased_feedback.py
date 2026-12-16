"""
Tests for the biased-feedback experiment.

No Unity / EEG device needed; uses temp folders. Covers the label flip
counter, sham feedback, raw-vote failures, daily schedule / progress /
--redo_last (M0 / M1 retrained, bias updates rolled back), wrong scene,
fixed update schedule, model assignment, CUE / RESULT markers,
trials.csv / run_info.json and offline M0 / M1 training.

用法（或 pytest 這個檔案）：
  C:\\Users\\aiden\\anaconda3\\envs\\VRBCIenv\\python.exe \\
      python/tests/test_biased_feedback.py
"""

import csv
import json
import os
import random
import shutil
import sys
import tempfile
import time
import types

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import main.Utils.config as config  # noqa: E402
import main.Utils.global_value as gv  # noqa: E402
import main.Utils.trial_scoring as ts  # noqa: E402
from main.Utils import session_plan as sp  # noqa: E402
from main.Utils.feedback_policy import (  # noqa: E402
    FeedbackController,
    FixedRatio,
    FlipCounter,
    ShamSchedule,
    sham_seed,
    suppressed_hand,
    LEFT,
    RIGHT,
)


# ---------------- helpers ----------------
class TempSession:
    """Redirect session / run / checkpoint folders to a temp dir.

    Also resets the global experiment state.
    """

    def __init__(self):
        self.dir = tempfile.mkdtemp()
        self.saved_cfg = (
            config.getSessionDir,
            config.getRunDataDir,
            config.getSessionCheckpointDir,
            config.EEG_CHECKPOINT_MAIN_BASE_FILE,
            config.EEG_CHECKPOINT_TMP_BASE_FILE,
        )
        self.saved_gv = {
            k: getattr(gv, k)
            for k in (
                "runCount",
                "experiment",
                "A_CHECKPOINT",
                "B_CHECKPOINT",
                "NOW_TRAINED_CHECKPOINT",
                "LIVE_MODE",
                "live_model",
                "subject",
                "session",
                "task_requested",
                "run_start_time",
                "broadcast_model",
                "trial_live",
                "trial_start_ts",
            )
        }
        self.session_dir = os.path.join(self.dir, "sub99", "ses1")
        os.makedirs(self.session_dir)
        self.main_dir = os.path.join(self.dir, "checkpoint_main") + os.sep
        os.makedirs(self.main_dir)
        config.EEG_CHECKPOINT_MAIN_BASE_FILE = self.main_dir
        config.EEG_CHECKPOINT_TMP_BASE_FILE = (
            os.path.join(self.dir, "tmp") + os.sep
        )
        os.makedirs(config.EEG_CHECKPOINT_TMP_BASE_FILE)
        config.getSessionDir = lambda: self.session_dir
        config.getRunDataDir = self.run_dir
        config.getSessionCheckpointDir = self.ckpt_dir
        gv.subject, gv.session, gv.runCount, gv.experiment = "99", "1", 1, None
        gv.feedback.set_real()
        for log in gv.prediction_logs.values():
            log.clear()

    def run_dir(self):
        d = os.path.join(self.session_dir, f"run{gv.runCount}")
        os.makedirs(d, exist_ok=True)
        return d

    def ckpt_dir(self):
        d = os.path.join(self.session_dir, "checkpoints")
        os.makedirs(d, exist_ok=True)
        return d

    def close(self):
        (
            config.getSessionDir,
            config.getRunDataDir,
            config.getSessionCheckpointDir,
            config.EEG_CHECKPOINT_MAIN_BASE_FILE,
            config.EEG_CHECKPOINT_TMP_BASE_FILE,
        ) = self.saved_cfg
        for k, v in self.saved_gv.items():
            setattr(gv, k, v)
        gv.feedback.set_real()
        for log in gv.prediction_logs.values():
            log.clear()
        shutil.rmtree(self.dir, ignore_errors=True)


def write_run(session_dir, n, **info):
    d = os.path.join(session_dir, f"run{n}")
    os.makedirs(d, exist_ok=True)
    if info:
        sp.write_run_info(d, info)
    return d


def make_ckpt(path, n_chans=22, seed=0):
    torch.manual_seed(seed)
    model = config.USE_MODEL(**dict(config.LOAD_MODEL_PARAM, channels=n_chans))
    torch.save(
        {"model_state_dict": model.state_dict(), "n_chans": n_chans}, path
    )


def silent(*_a, **_k):
    pass


# ---------------- label flip ----------------
def test_fixed_ratio_is_exact_with_integers():
    r = FixedRatio(3, 10)
    hits = [i + 1 for i in range(30) if r.next()]
    assert hits == [
        4,
        7,
        10,
        14,
        17,
        20,
        24,
        27,
        30,
    ]  # 3 of every 10, at 4, 7, 10 (a float 0.3 drifts to 11)
    r = FixedRatio(8, 10)
    assert sum(r.next() for _ in range(1000)) == 800


def test_flip_counter_flips_three_of_ten_suppressed_and_never_favoured():
    fc = FlipCounter(suppressed=RIGHT)
    rng = random.Random(1)
    preds = [rng.randint(0, 1) for _ in range(997)]
    out = [fc.transform(p) for p in preds]
    for p, (sent, flipped) in zip(preds, out):
        if p == LEFT:
            assert sent == LEFT and not flipped  # favoured hand never touched
        else:
            assert sent == (LEFT if flipped else RIGHT)
    n_sup = preds.count(RIGHT)
    assert fc.n_suppressed == n_sup and fc.n_flipped == (3 * n_sup) // 10
    # the k-th flip happens exactly at the suppressed predictions 4, 7, 10, 14,
    # ...
    sup_flips = [i + 1 for i, ((s, f), p) in enumerate(zip(out, preds)) if f]
    order = [
        k + 1
        for k, i in enumerate([i for i, p in enumerate(preds) if p == RIGHT])
        if out[i][1]
    ]
    assert (
        order[:6] == [4, 7, 10, 14, 17, 20] and len(sup_flips) == fc.n_flipped
    )
    fc.reset()
    assert fc.flip_counter == 0 and fc.n_suppressed == 0 and fc.ratio is None


def test_suppressed_hand_from_bias():
    assert (
        suppressed_hand("left") == RIGHT and suppressed_hand("right") == LEFT
    )


def test_controller_modes_and_run_reset():
    c = FeedbackController()
    assert (
        c.transform(0) == (0, False) and c.flip_summary() is None
    )  # real: unchanged
    c.set_flip(RIGHT)
    for _ in range(10):
        c.transform(RIGHT)
    assert c.flip_summary()["n_flipped"] == 3
    c.set_flip(RIGHT)  # a new bias run starts from zero
    assert c.flip_summary() == {
        "suppressed": RIGHT,
        "n_suppressed": 0,
        "n_flipped": 0,
        "ratio": None,
    }
    c.set_real()
    assert c.transform(RIGHT) == (RIGHT, False)


# ---------------- sham feedback ----------------
def test_sham_schedule_18_of_24_per_hand_and_reproducible():
    a, b = ShamSchedule(sham_seed("05", "1", 3)), ShamSchedule(
        sham_seed("05", "1", 3)
    )
    other = ShamSchedule(sham_seed("05", "1", 4))
    assert a.plan == b.plan and a.plan != other.plan
    for hand in (LEFT, RIGHT):
        assert len(a.plan[hand]) == 24 and sum(a.plan[hand]) == 18
    got = {h: [a.next_outcome(h) for _ in range(24)] for h in (LEFT, RIGHT)}
    assert got == a.plan and a.next_outcome(LEFT) is True  # past 24 -> success


def test_sham_vote_always_gives_the_planned_outcome():
    c = FeedbackController()
    sched = ShamSchedule(7)
    c.set_sham(sched)
    rng = random.Random(3)
    n_ok = {LEFT: 0, RIGHT: 0}
    for idx in range(48):
        label = LEFT if idx % 2 else RIGHT
        pre = [
            c.transform(rng.randint(0, 1))[0] for _ in range(30)
        ]  # between trials: raw passes through
        c.on_trial_start(idx, label)
        n_in = rng.randint(
            100, 190
        )  # 2.5 - 4.75 s of predictions before the vote
        sent = [c.transform(rng.randint(0, 1))[0] for _ in range(n_in)]
        _, success, target = c.sham_targets[idx]
        assert (
            ts.unity_vote(pre + sent) == target
        )  # Unity's weighted vote = planned outcome
        share = sum(1 for s in sent if s == target) / len(sent)
        assert 0.79 <= share <= 0.81  # 8 of every 10 to the planned hand
        n_ok[label] += success
        c.on_trial_end(idx)
        assert c.transform(1) == (1, False)
    assert n_ok == {LEFT: 18, RIGHT: 18}


# ---------------- Unity vote replica ----------------
def test_python_vote_matches_unity_brainvote_float32():
    """Python's vote must agree with Unity's BrainVote.cs on every case.

    tests/data/unity_vote_cases.txt holds 1,500 random histories of 2..100
    predictions voted by BrainVote.IsLeft compiled with mono (float32
    arithmetic, like Unity).
    """
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "data",
        "unity_vote_cases.txt",
    )
    cases = [line.split() for line in open(path, encoding="utf-8")]
    assert len(cases) == 1500
    bad = [h for h, v in cases if ts.unity_vote([int(c) for c in h]) != int(v)]
    assert not bad, f"{len(bad)} mismatches"


# ---------------- raw-vote scoring / failures ----------------
def test_score_block_raw_for_live_ignores_unity_result():
    logs = {
        "A": [
            (10.0 + 0.025 * i, 1, 0.9, 0, True) for i in range(120)
        ],  # A raw = left, sent = right (flipped)
        "B": [(10.0 + 0.025 * i, 0, 0.1) for i in range(120)],
    }
    trials = {
        0: {"end": 15.0, "label": 1, "wrong_cut": 13.0}
    }  # Unity saw "right" -> WRONG_CUT
    scores, per = ts.score_block(trials, logs, {0: "A"}, raw_for_live=False)
    assert per[0]["A"] is False and per[0]["unity"] is False
    scores, per = ts.score_block(trials, logs, {0: "A"}, raw_for_live=True)
    assert (
        per[0]["A"] is True
        and per[0]["B"] is False
        and per[0]["unity"] is False
    )
    assert (
        ts.sent_vote_at(logs["A"], 13.0) == 0
        and ts.unity_vote_at(logs["A"], 13.0) == 1
    )
    assert ts.changed_in_vote_window(logs["A"], 13.0) == 100


def test_failures_use_raw_vote_in_experiment():
    from main.EEG.EEG_Train import EEGFineTunePipeline

    data = {"failures": np.array([True, False]), "trial_ids": np.array([0, 1])}
    per = {
        0: {"live": "A", "A": True, "B": False},
        1: {"live": "A", "A": False, "B": None},
    }
    legacy = EEGFineTunePipeline._failures_per_model(
        data, per, raw_for_all=False
    )
    assert legacy["A"].tolist() == [True, False] and legacy["B"].tolist() == [
        True,
        False,
    ]
    raw = EEGFineTunePipeline._failures_per_model(data, per, raw_for_all=True)
    assert raw["A"].tolist() == [False, True]  # A judged by its own raw vote
    assert raw["B"].tolist() == [
        True,
        False,
    ]  # unscored B trial keeps the stored flag


# ---------------- schedule / progress ----------------
def test_phase_sequence_and_training_points():
    plan = sp.SessionPlan(
        {"assisted": 2, "standard": 2, "bias": 4, "washout": 2}
    )
    seq = [plan.phase_at(k)[:2] for k in range(11)]
    assert seq == [
        ("assisted", 1),
        ("assisted", 2),
        ("standard", 1),
        ("standard", 2),
        ("bias", 1),
        ("bias", 2),
        ("bias", 3),
        ("bias", 4),
        ("washout", 1),
        ("washout", 2),
        ("extra", 1),
    ]
    assert [plan.training_due(k) for k in range(11)] == [
        None,
        None,
        "m0",
        None,
        "m1",
        None,
        None,
        None,
        None,
        None,
        None,
    ]
    assert (
        plan.models_needed(1) == []
        and plan.models_needed(2) == ["m0"]
        and plan.models_needed(4) == ["m0", "m1"]
    )


def test_progress_counts_completed_valid_runs_and_redo_last():
    d = tempfile.mkdtemp()
    try:
        write_run(d, 1)  # lobby only (no task) -> no info
        write_run(d, 2, phase="assisted", status="completed", valid=True)
        write_run(
            d, 3, phase="assisted", status="started", valid=True
        )  # interrupted -> not counted
        write_run(
            d, 4, phase="assisted", status="completed", valid=False
        )  # wrong scene -> not counted
        write_run(d, 5, phase="assisted", status="completed", valid=True)
        assert [n for n, _, _ in sp.completed_runs(d)] == [2, 5]
        assert sp.mark_redo_last(d) == 5
        assert [n for n, _, _ in sp.completed_runs(d)] == [2]
        assert sp.read_run_info(os.path.join(d, "run5"))["redo"] is True
        assert sp.mark_redo_last(d) == 2 and sp.mark_redo_last(d) is None
    finally:
        shutil.rmtree(d)


def test_model_runs_follow_the_counted_runs():
    d = tempfile.mkdtemp()
    try:
        for n, phase in enumerate(
            ("assisted", "assisted", "standard", "standard"), start=1
        ):
            write_run(d, n, phase=phase, status="completed", valid=True)
        assert sp.model_runs(d, "m0") == [1, 2]
        assert sp.model_runs(d, "m1") == [3, 4]
        assert sp.model_runs(d, "m1", include_assisted=True) == [1, 2, 3, 4]
        sp.mark_redo_last(d)
        write_run(d, 5, phase="standard", status="completed", valid=True)
        assert sp.model_runs(d, "m1") == [3, 5]
        try:
            sp.model_phases("m2")
            raise AssertionError("m2 must be rejected")
        except ValueError:
            pass
    finally:
        shutil.rmtree(d)


def test_other_session_checks():
    d = tempfile.mkdtemp()
    try:
        for ses, group, bias in (("1", "adaptive", "left"),):
            os.makedirs(os.path.join(d, f"ses{ses}"))
            with open(
                os.path.join(d, f"ses{ses}", "run_config.json"), "w"
            ) as f:
                json.dump({"args": {"group": group, "bias": bias}}, f)
        assert sp.check_other_sessions(d, "2", "adaptive", "right") == []
        w = sp.check_other_sessions(d, "2", "static", "left")
        assert len(w) == 2 and "組別" in w[0] and "偏誤方向" in w[1]
        assert (
            sp.check_other_sessions(d, "1", "static", "left") == []
        )  # its own session is skipped
    finally:
        shutil.rmtree(d)


def test_model_assignment_table():
    def a(phase, group, **k):
        return sp.model_assignment(phase, group, "base", "m0", "m1", **k)

    assert a("assisted", "adaptive") == {
        "A": "base",
        "B": "base",
        "update": None,
        "feedback": "sham",
    }
    assert a("standard", "static") == {
        "A": "m0",
        "B": "m0",
        "update": None,
        "feedback": "real",
    }
    assert a("bias", "adaptive") == {
        "A": "m1",
        "B": "m1",
        "update": "A",
        "feedback": "flip",
    }
    assert a("bias", "adaptive", adaptive_chain="cA_004") == {
        "A": "cA_004",
        "B": "m1",
        "update": "A",
        "feedback": "flip",
    }
    assert a("bias", "static", static_chain="cB_006") == {
        "A": "m1",
        "B": "cB_006",
        "update": "B",
        "feedback": "flip",
    }
    assert a("washout", "static") == {
        "A": "m1",
        "B": "m1",
        "update": None,
        "feedback": "real",
    }


def test_fixed_updates_six_per_48_trial_bias_run_only():
    def n(phase, valid=True, upd="A"):
        return sum(
            sp.should_update(phase, valid, upd, i, 8) for i in range(48)
        )

    assert n("bias") == 6 and [
        i for i in range(48) if sp.should_update("bias", True, "A", i, 8)
    ] == [7, 15, 23, 31, 39, 47]
    assert (
        n("assisted", upd=None)
        == n("standard", upd=None)
        == n("washout", upd=None)
        == 0
    )
    assert n("bias", valid=False) == 0


# ---------------- Experiment runtime ----------------
def fake_game():
    slots = {
        name: types.SimpleNamespace(buffer=None, positions=list(range(22)))
        for name in ("A", "B")
    }
    return types.SimpleNamespace(
        ft_pipeline=types.SimpleNamespace(slots=slots)
    )


def make_experiment(env, group="adaptive", bias="left", runs=None):
    from main.experiment import Experiment

    cfg = dict(
        config.EXPERIMENT,
        runs=runs or {"assisted": 1, "standard": 1, "bias": 2, "washout": 1},
    )
    exp = Experiment("99", "1", group, bias, exp_cfg=cfg, log=silent)
    gv.experiment = exp
    make_ckpt(exp.base_checkpoint)
    return exp


def write_fake_model(exp, name):
    """Save base weights as M0 / M1, trained on the runs counted now."""
    path = exp.model_file(name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copyfile(exp.base_checkpoint, path)
    runs = sp.model_runs(
        exp.session_dir, name, exp.cfg["m1_include_assisted"]
    )
    with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
        json.dump({"data_runs": [{"run": n} for n in runs]}, f)


def fake_models(exp):
    for name in ("m0", "m1"):
        write_fake_model(exp, name)


class FakeTrainer:
    """Stands in for offline_calibration.train_phase_model."""

    def __init__(self, exp):
        from main.EEG import offline_calibration as oc

        self.exp, self.oc, self.calls = exp, oc, []
        self.saved = oc.train_phase_model
        oc.train_phase_model = self

    def __call__(self, session_dir, name, include_assisted=None, log=print):
        assert include_assisted == self.exp.cfg["m1_include_assisted"]
        self.calls.append(name)
        write_fake_model(self.exp, name)

    def close(self):
        self.oc.train_phase_model = self.saved


def finish_fake_run(exp, run, scene, updated_to=None):
    """Play an empty run; updated_to = checkpoint the update left."""
    gv.runCount = run
    exp.prepare_lobby()
    exp.buffer_ready = True  # buffer prefill tested separately
    exp.begin_run(scene, fake_game())
    if updated_to:
        name = exp.run["update"]
        shutil.copyfile(exp.base_checkpoint, updated_to)
        setattr(gv, f"{name}_CHECKPOINT", updated_to)
    return exp.finish_run()


def play_trials(exp, n, label_of, t0, ok_of=None, reader=None):
    """Play n trials through the experiment hooks.

    Sends START / CUT|WRONG_CUT / END with fake live predictions.
    """
    for i in range(n):
        label = label_of(i)
        start = t0 + 10 * i
        gv.feedback.on_trial_start(i, label)
        exp.on_trial_start(i, start, label)
        with gv.prediction_log_lock:
            for k in range(120):
                raw = label if k % 3 else 1 - label
                sent, changed = gv.feedback.transform(raw)
                gv.prediction_logs["A"].append(
                    (start + 1 + 0.025 * k, raw, 0.7, sent, changed)
                )
                gv.prediction_logs["B"].append(
                    (start + 1 + 0.025 * k, 1 - raw, 0.3)
                )
        vote = start + 4.0
        sent_vote = ts.sent_vote_at(gv.prediction_logs["A"], vote)
        exp.on_trial_vote(
            i, vote, sent_vote == label if ok_of is None else ok_of(i)
        )
        exp.on_trial_end(i, start + 5.0, label)
        gv.feedback.on_trial_end(i)


def test_wrong_scene_marks_run_invalid_without_updates():
    env = TempSession()
    try:
        exp = make_experiment(env)
        exp.prepare_lobby()
        exp.begin_run(
            "task", fake_game()
        )  # assisted needs the BeatSaber scene
        info = sp.read_run_info(env.run_dir())
        assert (
            info["valid"] is False
            and info["feedback"] == "real"
            and info["update"] is None
        )
        assert "場景錯誤" in info["invalid_reason"]
        assert gv.feedback.mode == "real"
        assert not any(exp.should_update(i) for i in range(48))
        exp.finish_run()
        assert (
            exp.n_completed() == 0 and exp.next_phase()[0] == "assisted"
        )  # the phase is repeated
    finally:
        env.close()


def test_full_day_flow_feedback_models_updates_and_files():
    env = TempSession()
    try:
        exp = make_experiment(
            env, group="static", bias="right"
        )  # suppressed = left (1)
        expected = [
            ("assisted", "beatsaber", "sham", None),
            ("standard", "task", "real", None),
            ("bias", "task", "flip", "B"),
            ("bias", "task", "flip", "B"),
            ("washout", "task", "real", None),
        ]
        t0 = time.time()
        for run, (phase, scene, fb, upd) in enumerate(expected, start=1):
            gv.runCount = run
            gv.run_start_time = 0.0
            for log in gv.prediction_logs.values():
                log.clear()
            if phase != "assisted":  # M0 / M1 "trained" at phase ends
                fake_models(exp)
            exp.prepare_lobby()
            if phase == "bias":
                assert gv.A_CHECKPOINT == exp.model_file(
                    "m1"
                )  # static: A frozen M1
                assert gv.B_CHECKPOINT == (
                    exp.model_file("m1")
                    if run == 3
                    else os.path.join(env.ckpt_dir(), "cB_003.pth")
                )  # B goes on from where bias run 1 ended
            exp.buffer_ready = True  # buffer prefill tested separately
            exp.begin_run(scene, fake_game())
            info = sp.read_run_info(env.run_dir())
            assert (
                info["phase"],
                info["valid"],
                info["feedback"],
                info["update"],
            ) == (phase, True, fb, upd)
            assert gv.feedback.mode == fb
            updates = [i for i in range(48) if exp.should_update(i)]
            assert updates == (
                [7, 15, 23, 31, 39, 47] if phase == "bias" else []
            )
            assert exp.gates() == {"A": False, "B": upd == "B"}
            for _ in updates:
                exp.record_swap(t0 + 10 * run)  # pretend the swaps happened
            if phase == "bias":  # the updated B checkpoint of this run
                updated = os.path.join(env.ckpt_dir(), f"cB_{run:03d}.pth")
                shutil.copyfile(exp.base_checkpoint, updated)
                gv.B_CHECKPOINT = updated
            play_trials(exp, 48, lambda i: i % 2, t0 + 1000 * run)
            done = exp.finish_run()
            assert (
                done["status"] == "completed"
                and done["checks"]["sent_vote_mismatch"] == 0
            )
            rows = list(
                csv.DictReader(
                    open(
                        os.path.join(env.run_dir(), "trials.csv"),
                        encoding="utf-8",
                    )
                )
            )
            assert len(rows) == 48 and {r["phase"] for r in rows} == {phase}
            if phase == "assisted":
                planned = [int(r["sham_planned_ok"]) for r in rows]
                assert sum(planned[0::2]) == 18 and sum(planned[1::2]) == 18
                assert all(
                    int(r["unity_ok"]) == int(r["sham_planned_ok"])
                    for r in rows
                )
            if phase == "bias":
                assert done["end_checkpoint_B"] == updated
                assert done["end_checkpoint_A"] == exp.model_file("m1")
                assert done["flip_summary"]["suppressed"] == LEFT
                assert (
                    done["flip_summary"]["n_flipped"]
                    == (3 * done["flip_summary"]["n_suppressed"]) // 10
                )
                assert any(int(r["n_changed_in_window"]) > 0 for r in rows)
            if fb == "real":
                assert (
                    all(r["raw_vote_A"] == r["unity_vote"] for r in rows)
                    and done["checks"]["raw_vote_mismatch"] == 0
                )
        assert exp.n_completed() == 5 and exp.next_phase()[0] == "extra"
    finally:
        env.close()


def test_restart_resumes_and_redo_last_repeats_the_phase():
    env = TempSession()
    try:
        exp = make_experiment(env)
        for run, scene in ((1, "beatsaber"), (2, "task")):
            gv.runCount = run
            if run == 2:
                fake_models(exp)
            exp.prepare_lobby()
            exp.begin_run(scene, fake_game())
            exp.finish_run()
        gv.runCount = 3
        exp.begin_run(
            "task", fake_game()
        )  # bias run 1 interrupted: never finished
        from main.experiment import Experiment

        again = Experiment(
            "99", "1", "adaptive", "left", exp_cfg=exp.cfg, log=silent
        )  # Python restarted
        assert again.n_completed() == 2 and again.next_phase()[:2] == (
            "bias",
            1,
        )
        again.startup(redo_last=True)  # redo the standard run
        assert again.n_completed() == 1 and again.next_phase()[:2] == (
            "standard",
            1,
        )
    finally:
        env.close()


def test_redo_of_a_calibration_run_retrains_m0_and_m1():
    from main.experiment import Experiment

    env = TempSession()
    exp = make_experiment(env)  # 1 assisted, 1 standard, 2 bias
    trainer = FakeTrainer(exp)
    try:
        finish_fake_run(exp, 1, "beatsaber")
        finish_fake_run(exp, 2, "task")
        exp.prepare_lobby()
        assert trainer.calls == ["m0", "m1"] and not exp.blocked
        # restart with --redo_last: the standard run 2 does not count
        exp = Experiment(
            "99", "1", "adaptive", "left", exp_cfg=exp.cfg, log=silent
        )
        trainer.exp = exp
        exp.startup(redo_last=True)
        assert any("重新訓練" in line for line in exp.summary_lines())
        finish_fake_run(exp, 3, "task")  # standard again
        exp.prepare_lobby()
        assert trainer.calls == ["m0", "m1", "m1"]
        assert sp.model_runs(exp.session_dir, "m1") == [3]
        assert json.load(open(exp.model_file("m1")[:-4] + ".json"))[
            "data_runs"
        ] == [{"run": 3}]
        models = os.listdir(os.path.dirname(exp.model_file("m1")))
        stale = [m for m in models if m.startswith("m1_stale_")]
        assert sorted(os.path.splitext(m)[1] for m in stale) == [
            ".json",
            ".pth",
        ]
        assert gv.A_CHECKPOINT == exp.model_file("m1")  # bias run 1 next
        # a new M0 makes M1 out of date even when its runs still match
        with open(exp.model_file("m0")[:-4] + ".json", "w") as f:
            json.dump({"data_runs": [{"run": 99}]}, f)
        exp.prepare_lobby()
        assert trainer.calls[-2:] == ["m0", "m1"]
        exp.prepare_lobby()  # all up to date now
        assert len(trainer.calls) == 5
    finally:
        trainer.close()
        env.close()


def test_redone_or_crashed_bias_run_leaves_no_model_updates():
    from main.experiment import Experiment

    for group, name in (("adaptive", "A"), ("static", "B")):
        env = TempSession()
        exp = make_experiment(env, group=group)
        trainer = FakeTrainer(exp)

        def ckpt(k):
            return os.path.join(env.ckpt_dir(), f"c{name}_{k:03d}.pth")

        def again(redo=False):
            new = Experiment(
                "99", "1", group, "left", exp_cfg=exp.cfg, log=silent
            )
            trainer.exp = new
            new.startup(redo_last=redo)
            return new

        try:
            finish_fake_run(exp, 1, "beatsaber")
            finish_fake_run(exp, 2, "task")
            done = finish_fake_run(exp, 3, "task", updated_to=ckpt(1))
            assert done["phase"] == "bias" and done["update"] == name
            assert done[f"end_checkpoint_{name}"] == ckpt(1)
            # bias run 2 updates to 2, then Python crashes
            gv.runCount = 4
            exp.prepare_lobby()
            assert getattr(gv, f"{name}_CHECKPOINT") == ckpt(1)
            exp.begin_run("task", fake_game())
            shutil.copyfile(exp.base_checkpoint, ckpt(2))
            exp = again()
            exp.prepare_lobby()
            assert exp.next_phase()[:2] == ("bias", 2)
            assert getattr(gv, f"{name}_CHECKPOINT") == ckpt(1)
            # the repeated run updates to 3 and is then redone
            finish_fake_run(exp, 5, "task", updated_to=ckpt(3))
            exp = again(redo=True)
            exp.prepare_lobby()
            assert exp.next_phase()[:2] == ("bias", 2)
            assert getattr(gv, f"{name}_CHECKPOINT") == ckpt(1)
            other = "B" if name == "A" else "A"
            assert getattr(gv, f"{other}_CHECKPOINT") == exp.model_file("m1")
            assert trainer.calls == ["m0", "m1"]
        finally:
            trainer.close()
            env.close()


def test_prefill_buffers_with_standard_runs_and_saved_failures():
    from main.EEG.MI_train import ReplayBuffer
    from main.experiment import save_failures

    env = TempSession()
    try:
        exp = make_experiment(env)
        d_std = write_run(
            env.session_dir,
            2,
            phase="standard",
            status="completed",
            valid=True,
        )
        d_bias = write_run(
            env.session_dir, 3, phase="bias", status="completed", valid=True
        )
        rng = np.random.RandomState(0)
        for d, n in ((d_std, 6), (d_bias, 4)):
            path = os.path.join(d, "data_20260101_000000.pt")
            torch.save(
                {
                    "x_data": rng.randn(n, config.N_CHANNELS, 2000),
                    "y_data": np.arange(n) % 2,
                    "failures": np.zeros(n, dtype=bool),
                    "trial_ids": np.arange(n),
                },
                path,
            )
        save_failures(
            os.path.join(d_bias, "data_20260101_000000.pt"),
            {"A": np.ones(4, bool), "B": np.zeros(4, bool)},
        )
        game = types.SimpleNamespace(
            ft_pipeline=types.SimpleNamespace(
                slots={
                    n: types.SimpleNamespace(
                        buffer=None, positions=config.channel_positions(22)
                    )
                    for n in ("A", "B")
                }
            )
        )
        exp.prefill_buffers(game)
        for name, slot in game.ft_pipeline.slots.items():
            assert isinstance(slot.buffer, ReplayBuffer)
            train, val = slot.buffer.sizes()
            assert train == {
                0: 5 * 16,
                1: 5 * 16,
            }  # 10 trials x 16 windows, half per class
        wA = sorted(
            set(
                it[2]
                for lab in game.ft_pipeline.slots["A"].buffer.train.values()
                for it in lab
            )
        )
        wB = sorted(
            set(
                it[2]
                for lab in game.ft_pipeline.slots["B"].buffer.train.values()
                for it in lab
            )
        )
        assert wA == [1.0, 2.0] and wB == [
            1.0
        ]  # raw-vote failures of the bias block
        assert exp.buffer_ready
    finally:
        env.close()


# ---------------- markers ----------------
def test_unity_reader_task_stage_cue_result_and_sham_label():
    from main.Utils.UnityMarkerReader import UnityTCPReader

    env = TempSession()
    try:
        reader = UnityTCPReader()
        reader.start_write_log()
        gv.task_requested = False
        reader.process_message("Task", None)
        assert gv.task_requested and gv.unity_marker_string_stage == "Task"
        gv.feedback.set_sham(ShamSchedule(1))
        now = time.time()
        for msg in (
            f"Trial 0 CUE: {now:.3f} LABEL: 1",
            f"Trial 0 START: {now + 1:.3f} LABEL: 1 MODE: Task",
            f"Trial 0 CUT: {now + 5:.3f}",
            f"Trial 0 RESULT: {now + 5.05:.3f} OK: 1",
            f"Trial 0 END: {now + 6:.3f} LABEL: 1",
            "TASK_ORDER: seed=5 1,0",
        ):
            reader.process_message(msg, None)
        assert (
            0 in gv.feedback.sham_targets
            and gv.feedback.sham_targets[0][0] == 1
        )
        reader.stop_and_save_log()
        lines = open(reader.filename, encoding="utf-8").read().splitlines()
        assert [line.split(":")[0] for line in lines] == [
            "Trial 0 CUE",
            "Trial 0 START",
            "Trial 0 CUT",
            "Trial 0 RESULT",
            "Trial 0 END",
            "TASK_ORDER",
        ]
        from main.Utils.file_pointer_reader import readLogFromPointer

        trials, _, _ = readLogFromPointer(
            reader.filename, 0
        )  # training parser skips CUE / RESULT
        assert set(trials[0]) == {"start", "cut", "end", "label"} and trials[
            0
        ]["start"] == float(f"{now + 1:.3f}")
    finally:
        gv.unity_marker_string_stage = config.GameSTATE.LOBBY.value
        env.close()


def test_predictions_csv_has_raw_and_sent():
    env = TempSession()
    try:
        gv.run_start_time = 0.0
        with gv.prediction_log_lock:
            gv.prediction_logs["A"].append((1.0, 0, 0.2, 1, True))
            gv.prediction_logs["B"].append((1.5, 1, 0.9, None, False))
        rows = (
            open(ts.dump_predictions(), encoding="utf-8").read().splitlines()
        )
        assert rows == [
            "model,time,pred,prob1,sent,changed",
            "A,1.000,0,0.2000,1,1",
            "B,1.500,1,0.9000,,",
        ]
    finally:
        env.close()


def test_live_predictor_sends_flipped_values_and_logs_raw():
    from main.EEG.EEGPrediction import EEGPredictor

    env = TempSession()
    try:
        make_ckpt(os.path.join(env.main_dir, "cA_000.pth"))
        gv.A_CHECKPOINT = gv.B_CHECKPOINT = os.path.join(
            env.main_dir, "cA_000.pth"
        )
        sent = []
        server = types.SimpleNamespace(broadcast=sent.append)
        preds = {
            n: EEGPredictor(tcp_server=server, name=n, live=(n == "A"))
            for n in ("A", "B")
        }

        class Always(
            torch.nn.Module
        ):  # always predicts the suppressed hand (right = 0)
            def forward(self, x):
                return torch.tensor([[2.0, -2.0]])

        for p in preds.values():
            p.model = Always()
        gv.eeg_buffer = np.random.randn(config.N_CHANNELS, config.BUFFER_SIZE)
        gv.feedback.set_flip(RIGHT)
        for p in preds.values():
            p.start_predict_eeg_thread()
        time.sleep(1.5)
        for p in preds.values():
            p.end_predict_eeg_thread()
        a, b = list(gv.prediction_logs["A"]), list(gv.prediction_logs["B"])
        assert len(a) >= 20 and len(b) >= 20
        assert all(
            e[1] == RIGHT for e in a + b
        )  # raw stays the model's decision
        assert all(e[3] is None for e in b)  # B never sends
        assert [int(s) for s in sent] == [
            e[3] for e in a
        ]  # only A broadcasts, the sent values
        n_flip = sum(e[4] for e in a)
        assert n_flip == (3 * len(a)) // 10 and all(
            (e[3] == LEFT) == e[4] for e in a
        )
    finally:
        env.close()


# ---------------- offline M0 / M1 ----------------
def synthetic_run(d, n_trials, seed, shift=0):
    """Make trials whose class is a 10 Hz power difference of 2 channels."""

    rng = np.random.RandomState(seed)
    t = np.arange(2000) / 500.0
    x = rng.randn(n_trials, config.N_CHANNELS, 2000) * 2
    y = (np.arange(n_trials) + shift) % 2
    c3, c4 = config.channel_index.index(18), config.channel_index.index(20)
    for i in range(n_trials):
        ch = c3 if y[i] == 1 else c4
        x[i, ch] += 6 * np.sin(2 * np.pi * 10 * t + rng.rand() * 6)
    torch.save(
        {
            "x_data": x,
            "y_data": y,
            "failures": np.zeros(n_trials, bool),
            "trial_ids": np.arange(n_trials),
        },
        os.path.join(d, "data_20260101_000000.pt"),
    )


def test_unity_lost_warning_names_the_open_run():
    import time as _time
    from main.Utils.TCPServer import TCPServer

    env = TempSession()
    try:
        exp = make_experiment(env)
        assert exp.lost_note() is None  # lobby: nothing to add
        gv.runCount = 1
        exp.prepare_lobby()
        exp.buffer_ready = True
        exp.begin_run("beatsaber", fake_game())
        note = exp.lost_note()
        assert "run1" in note and "重做" in note, note

        server, out = TCPServer(), []
        server.lost_note = exp.lost_note
        server.ever_connected = True  # Unity was there, now gone
        server.start_watchdog(
            check_s=0.02, grace_s=0.05, repeat_s=1.0, log=out.append
        )
        _time.sleep(0.2)
        server.stop_event.set()
        assert out and "Connection to unity lost" in out[0], out
        assert note in out[0], out
        exp.finish_run()
        assert exp.lost_note() is None
    finally:
        env.close()


def test_offline_m0_m1_training_files_skip_and_chain():
    from main.EEG import offline_calibration as oc

    env = TempSession()
    saved = dict(config.EXPERIMENT_OFFLINE)
    saved_exp = dict(config.EXPERIMENT)
    try:
        config.EXPERIMENT_OFFLINE.update(max_epochs=3, patience=2)
        # pin the settings this test checks (config.json may differ)
        config.EXPERIMENT.update(m0_skip_trials=4, m1_include_assisted=False)
        make_ckpt(os.path.join(env.main_dir, "cA_000.pth"))
        for n, phase, seed in (
            (1, "assisted", 1),
            (2, "assisted", 2),
            (3, "standard", 3),
            (4, "standard", 4),
        ):
            d = write_run(
                env.session_dir, n, phase=phase, status="completed", valid=True
            )
            synthetic_run(d, 20, seed)
        m0 = oc.train_phase_model(env.session_dir, "m0", log=silent)
        assert os.path.exists(
            oc.model_path(env.session_dir, "m0")
        ) and os.path.exists(
            oc.model_path(env.session_dir, "m0")[:-4] + ".json"
        )
        assert m0["data_runs"] == [
            {"run": 1, "phase": "assisted", "n_trials": 16, "skipped": 4},
            {"run": 2, "phase": "assisted", "n_trials": 20, "skipped": 0},
        ]
        assert (
            m0["n_trials"] == 36
            and m0["n_val_trials"] == 8
            and m0["n_train_trials"] == 28
        )
        assert (
            m0["start_checkpoint"].endswith("cA_000.pth")
            and m0["val_after"]["acc_left"] is not None
        )
        m1 = oc.train_phase_model(env.session_dir, "m1", log=silent)
        assert m1["start_checkpoint"] == oc.model_path(env.session_dir, "m0")
        assert [u["phase"] for u in m1["data_runs"]] == [
            "standard",
            "standard",
        ] and m1["n_trials"] == 40
        both = oc.train_phase_model(
            env.session_dir,
            "m1",
            include_assisted=True,
            out_name="m1_with_assisted",
            log=silent,
        )
        assert both["n_trials"] == 76 and os.path.exists(
            oc.model_path(env.session_dir, "m1_with_assisted")
        )
        ck = torch.load(
            oc.model_path(env.session_dir, "m1"), weights_only=False
        )
        assert ck["n_chans"] == 22 and "model_state_dict" in ck
    finally:
        config.EXPERIMENT_OFFLINE.clear()
        config.EXPERIMENT_OFFLINE.update(saved)
        config.EXPERIMENT.clear()
        config.EXPERIMENT.update(saved_exp)
        env.close()


def test_offline_training_learns_a_separable_signal():
    from main.EEG import offline_calibration as oc

    env = TempSession()
    saved = dict(config.EXPERIMENT_OFFLINE)
    try:
        config.EXPERIMENT_OFFLINE.update(max_epochs=15, patience=15)
        make_ckpt(os.path.join(env.main_dir, "cA_000.pth"))
        for n in (1, 2):
            synthetic_run(
                write_run(
                    env.session_dir,
                    n,
                    phase="assisted",
                    status="completed",
                    valid=True,
                ),
                40,
                n,
            )
        m = oc.train_phase_model(env.session_dir, "m0", log=silent)
        assert m["val_after"]["acc"] >= 0.8, m[
            "val_after"
        ]  # a clear 10 Hz lateralisation is learned
        assert m["val_after"]["loss"] <= m["val_before"]["loss"]
    finally:
        config.EXPERIMENT_OFFLINE.clear()
        config.EXPERIMENT_OFFLINE.update(saved)
        env.close()


def test_experiment_config_from_json():
    exp = config.JSON_CONFIG["experiment"]
    assert (
        config.EXPERIMENT["runs"] == exp["runs"]
        and config.EXPERIMENT["update_interval"] == 8
    )
    assert (config.EXPERIMENT["flip_step"], config.EXPERIMENT["flip_den"]) == (
        3,
        10,
    )
    assert (
        config.EXPERIMENT["sham_successes"],
        config.EXPERIMENT["sham_trials_per_hand"],
    ) == (18, 24)
    assert (
        config.EXPERIMENT["sham_send_num"],
        config.EXPERIMENT["sham_send_den"],
    ) == (8, 10)
    assert (
        config.EXPERIMENT_OFFLINE["val_fraction"] == 0.2
        and config.EXPERIMENT["m1_include_assisted"] is False
    )


if __name__ == "__main__":
    tests = [
        (k, v)
        for k, v in sorted(globals().items())
        if k.startswith("test_") and callable(v)
    ]
    failed = 0
    for name, fn in tests:
        t = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time() - t:.1f}s)")
        except Exception as e:
            failed += 1
            import traceback

            traceback.print_exc()
            print(f"FAIL {name}: {e!r}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
