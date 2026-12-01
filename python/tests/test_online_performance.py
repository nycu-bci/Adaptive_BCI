# C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_online_performance.py
"""
Tests for python/analysis/online_performance.py on a small hand-made session (known answers), plus the ERD helpers on
synthetic signals.
"""
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
sys.path.insert(0, os.path.join(HERE, ".."))
import online_performance as op

T0 = 1_800_000_000.0
AB_HEADER = "block,n_trials,correct_A,correct_B,streak,live,ckpt_A,ckpt_B,failed,mode,ft_A,ft_B,ft_seconds,swap_time,trigger,sprt_A,sprt_B,gate_A,gate_B"


def log_lines(i, label, a_pred, b_pred, live="A", cut=True, mode="Adaptive"):
    s = T0 + 7 * i
    return [f"Trial {i} START: {s:.3f} LABEL: {label} MODE: {mode}",
            f"Trial {i} {'CUT' if cut else 'WRONG_CUT'}: {s + 3:.3f}",
            f"Trial {i} END: {s + 3.7:.3f} LABEL: {label} MODEL_PREDICTION: A={a_pred} B={b_pred} LIVE={live} AT: {s + 3:.3f}"]


def make_session(root):
    """sub99/ses1: run1 with 8 trials (A live, A = sprt, B = block) and an ab_blocks / sprt_trials; run2 empty; run3 Static frozen."""
    d = os.path.join(root, "sub99", "ses1")
    r1, r2, r3 = (os.path.join(d, f"run{i}") for i in (1, 2, 3))
    for r in (r1, r2, r3):
        os.makedirs(r)
    # A right on trials 0,1,4,5,6,7 (wrong 2,3); B right on 0,2,4 only. Labels alternate 1,0.
    a_ok = [1, 1, 0, 0, 1, 1, 1, 1]
    b_ok = [1, 0, 1, 0, 1, 0, 0, 0]
    lines = []
    for i in range(8):
        lab = 1 - i % 2
        lines += log_lines(i, lab, lab if a_ok[i] else 1 - lab, lab if b_ok[i] else 1 - lab, cut=bool(a_ok[i]))
    open(os.path.join(r1, "log_x.txt"), "w").write("\n".join(lines) + "\n")
    # A fires mid-block after trial 3 (sprt), weights loaded before trial 4's vote; B fires at both block ends.
    swap = T0 + 7 * 4 + 1
    rows = [AB_HEADER,
            f"1,4,2,2,0,A,cA_000.pth,cB_000.pth,,Adaptive,1,1,3.00,{swap:.3f},sprt,0.000,-1.0,sprt,block",
            f"2,4,4,1,0,A,cA_001.pth,cB_001.pth,,Adaptive,0,1,2.50,{T0 + 7 * 8:.3f},block,0.5,-1.0,sprt,block"]
    open(os.path.join(r1, "ab_blocks.csv"), "w").write("\n".join(rows) + "\n")
    sp = ["trial,model,live,correct,step,score,decision,p0,p1,alpha,beta,gate",
          "3,B,A,0,-0.847,-1.694,shadow_finetune,0.65,0.85,0.05,0.2,block",
          "4,A,A,1,0,0,stale,0.65,0.85,0.05,0.2,sprt"]
    open(os.path.join(r1, "sprt_trials.csv"), "w").write("\n".join(sp) + "\n")
    open(os.path.join(r2, "log_y.txt"), "w").write("")
    lines = []
    for i in range(4):
        lab = 1 - i % 2
        lines += log_lines(i, lab, lab, 1 - lab, mode="Static")       # A always right, B always wrong
    open(os.path.join(r3, "log_z.txt"), "w").write("\n".join(lines) + "\n")
    cfg = {"args": {"live_model": "A"}, "config": {"online_adaptation": {"finetune_gate": {"A": "sprt", "B": "block"}}}}
    json.dump(cfg, open(os.path.join(d, "run_config.json"), "w"))


def with_session(fn):
    def wrapper():
        root = tempfile.mkdtemp()
        saved = op.DATA
        try:
            make_session(root)
            op.DATA = root
            fn(op.load_session("99", "1"))
        finally:
            op.DATA = saved
            shutil.rmtree(root, ignore_errors=True)
    wrapper.__name__ = fn.__name__
    return wrapper


@with_session
def test_load_skips_empty_runs_and_reads_gates(sess):
    assert [r["name"] for r in sess["runs"]] == ["run1", "run3"] and sess["skipped"] == ["run2"]
    assert sess["gates"] == {"A": "sprt", "B": "block"}
    assert len(sess["runs"][0]["trials"]) == 8 and sess["runs"][1]["blocks"] == []


@with_session
def test_scoring_live_by_cut_background_by_vote(sess):
    t = sess["runs"][0]["trials"]
    assert [x["ok_A"] for x in t] == [True, True, False, False, True, True, True, True]
    assert [x["ok_B"] for x in t] == [True, False, True, False, True, False, False, False]
    assert op.accuracy(t, "A") == (0.75, 8) and op.accuracy(t, "B") == (0.375, 8)
    t[0]["wrong_cut"] = True                                        # Unity's result wins over the END prediction for the live model
    assert op.score(t[0], "A") is False
    t[0]["live"] = "B"; t[0]["A"] = "None"
    assert op.score(t[0], "A") is None


@with_session
def test_mcnemar_counts(sess):
    a, b, both, nei, p = op.mcnemar(sess["runs"][0]["trials"])
    assert (a, b, both, nei) == (4, 1, 2, 1), (a, b, both, nei)
    assert abs(p - 0.375) < 1e-9                                    # two-sided binomial 4 of 5


@with_session
def test_fires_swap_and_first_new_trial(sess):
    run = sess["runs"][0]
    fa, fb = op.fires(run, "A"), op.fires(run, "B")
    assert [f["after"] for f in fa] == [3] and fa[0]["trigger"] == "sprt" and fa[0]["seconds"] == 3.0
    assert [f["after"] for f in fb] == [3, 7]
    assert op.first_trial_after(run["trials"], fa[0]["swap"]) == 4
    assert op.first_trial_after(run["trials"], fb[1]["swap"]) is None
    assert op.shadow_fires(run, "B") == [3] and op.shadow_fires(run, "A") == []
    assert op.stale_count(run, "A") == 1 and op.stale_count(run, "B") == 0


def test_replay_block_rule():
    oks = [True, True, False, True, True, True, True, True, False, False, True, None]
    # block 1: 1 wrong, run 3/4 = 0.75 not < 0.75; block 2: no wrong; block 3: 2 wrong, run 8/11 < 0.75 -> fires after trial 11
    assert op.replay_block_rule(oks) == [11]
    assert op.replay_block_rule(oks, threshold=0.8) == [3, 11]
    assert op.replay_block_rule(oks[:3]) == []                      # incomplete block never fires


@with_session
def test_before_after_windows(sess):
    run = sess["runs"][0]
    ba = op.before_after(run, "A", win=4)
    assert ba[0]["first_new"] == 4 and ba[0]["pre"] == 0.5 and ba[0]["post"] == 1.0 and (ba[0]["n_pre"], ba[0]["n_post"]) == (4, 4)
    bb = op.before_after(run, "B", win=4)
    assert bb[1]["first_new"] is None and bb[1]["n_post"] == 0 and bb[1]["post"] != bb[1]["post"]


def test_erd_from_power_known_drop():
    times = np.arange(-2.0, 5.0, 0.01)
    p = np.ones((6, 2, len(times)))
    task = (times >= 0.5) & (times <= 3.0)
    p[:3, 0, task] = 0.6                                            # label 1: channel 0 drops 40 %
    p[3:, 1, task] = 1.5                                            # label 0: channel 1 rises 50 %
    erd = op.erd_from_power(p, times, [1, 1, 1, 0, 0, 0])
    assert np.allclose(erd[1][0, task], -40.0) and np.allclose(erd[1][1], 0.0)
    assert np.allclose(erd[0][1, task], 50.0) and np.allclose(erd[0][0], 0.0)


def test_erd_median_baseline_is_median_whole_trial_power():
    times = np.arange(-2.0, 5.0, 0.01)
    whole = (times >= 0.0) & (times <= 4.0)
    p = np.ones((3, 1, len(times)))
    p[0] *= 1.0; p[1] *= 2.0; p[2] *= 10.0                          # trial means 1, 2, 10 -> median 2 (mean would be 4.33)
    e, base = op.erd_median_run(p, times)
    assert np.allclose(base, [2.0])
    assert np.allclose(e[0], -50.0) and np.allclose(e[1], 0.0) and np.allclose(e[2], 400.0)
    q = np.ones((2, 1, len(times)))
    task = (times >= 1.0) & (times <= 3.5)
    q[:, 0, task] = 0.5                                             # 50 % drop in the task: baseline includes it -> compressed ERD
    e2, base2 = op.erd_median_run(q, times)
    frac = task[whole].mean()
    assert abs(base2[0] - (1 - 0.5 * frac)) < 1e-9
    assert np.allclose(e2[0, 0, task], (0.5 / base2[0] - 1) * 100)  # a real 50 % drop shows as about -27 %
    assert -30.0 < e2[0, 0, task].mean() < -25.0


def test_band_power_epochs_sees_a_mu_drop():
    fs, dur = op.FS, 60.0
    ts = np.arange(int(dur * fs)) / fs
    rng = np.random.default_rng(0)
    x = rng.standard_normal((len(ts), 32)) * 2.0
    starts = np.arange(5.0, 50.0, 7.0)
    amp = np.ones(len(ts)) * 20.0
    for s in starts:
        amp[(ts >= s + 0.5) & (ts <= s + 3.0)] = 8.0                 # 10 Hz amplitude drops 60 % during the task
    x[:, 0] += amp * np.sin(2 * np.pi * 10 * ts)
    x[:, 2] += 20.0 * np.sin(2 * np.pi * 10.7 * ts + 1.0)            # steady rhythm: no ERD expected
    p, times, ok = op.band_power_epochs(x, ts, starts, (8.0, 13.0))
    assert p.shape[0] == len(starts) == len(ok) and p.shape[1] == 32
    erd = op.erd_from_power(p, times, [1] * len(ok))
    task = (times >= 1.0) & (times <= 2.5)
    assert erd[1][0, task].mean() < -70.0, erd[1][0, task].mean()   # power drop 1 - 0.4^2 = 84 %
    assert abs(erd[1][2, task].mean()) < 10.0, erd[1][2, task].mean()


def test_window_ends_cover_start_plus_1s_to_vote():
    t = {"start": 100.0, "vote": 103.05}
    ends = op.window_ends(t)
    assert len(ends) == 21 and abs(ends[0] - 101.0) < 1e-9 and abs(ends[-1] - 103.0) < 1e-9
    assert len(op.window_ends({"start": 100.0, "vote": None})) == 21      # no vote time: START + 3 s
    assert op.window_ends({"start": 100.0, "vote": 100.5}) == []


def test_saliency_finds_the_channel_and_frequency_a_model_reads():
    import torch
    fs, n_ch, s = op.FS, 6, op.FS
    t = np.arange(s) / fs
    w = torch.zeros(n_ch, s)
    w[2] = torch.from_numpy(np.sin(2 * np.pi * 10 * t)).float()          # the model only reads channel 2's 10 Hz component

    class Lin(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(w.clone())

        def forward(self, x):
            z = (x * self.w).sum(dim=(1, 2)) / 50.0
            return torch.stack([-z, z], dim=1)

    rng = np.random.default_rng(0)
    labels = np.array([1, 0] * 20)
    x = rng.standard_normal((40, n_ch, s)).astype(np.float32)
    x[:, 2] += np.where(labels[:, None] == 1, 1.0, -1.0) * np.sin(2 * np.pi * 10 * t).astype(np.float32)
    r = op.compute_saliency(Lin(), x, labels, batch=16, device=torch.device("cpu"))
    assert r["acc"] == 1.0 and r["n"] == 40
    for k in ("all", 0, 1):
        assert abs(r["spatial"][k].sum() - 1.0) < 1e-9 and int(np.argmax(r["spatial"][k])) == 2
    assert r["spatial"]["all"][2] > 0.9
    assert abs(r["freqs"][np.argmax(r["psd"])] - 10.0) <= 2.0
    assert op.band_shares(r["freqs"], r["psd"])["mu 8-13"] > 0.8
    ch = ["FC3", "C3", "Cz", "Fp1", "Pz", "T7"]
    sh = op.region_shares(r["spatial"]["all"], ch)
    assert sh["motor"] > 0.9 and abs(sum(sh.values()) - (1 - r["spatial"]["all"][5])) < 1e-9


def test_session_checkpoints_start_and_last_by_number():
    root = tempfile.mkdtemp()
    try:
        ck = os.path.join(root, "checkpoints")
        os.makedirs(ck)
        for f in ("cA_002.pth", "cA_011.pth", "cA_009.pth", "cB_026.pth", "cB_100.pth"):
            open(os.path.join(ck, f), "w").close()
        got = op.session_checkpoints({"dir": root, "config": {"checkpoints": {"A": "base/cA_000.pth", "B": "base/cB_000.pth"}}})
        assert got == {"start": "base/cA_000.pth", "final A": os.path.join(ck, "cA_011.pth"), "final B": os.path.join(ck, "cB_100.pth")}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_welch_tf_finds_the_frequency_and_time_of_a_burst():
    fs, dur = op.FS, 40.0
    ts = np.arange(int(dur * fs)) / fs
    rng = np.random.default_rng(1)
    x = rng.standard_normal((len(ts), 32))
    starts = np.arange(6.0, 30.0, 8.0)
    for s in starts:                                                  # 20 Hz burst on channel 3 from 1 to 2 s after START
        m = (ts >= s + 1.0) & (ts <= s + 2.0)
        x[m, 3] += 15.0 * np.sin(2 * np.pi * 20 * ts[m])
    p, freqs, centres, ok = op.welch_tf_epochs(x, ts, starts, [3, 10])
    assert p.shape[:2] == (len(starts), 2) and p.shape[2] == len(freqs) and p.shape[3] == len(centres) and len(ok) == len(starts)
    assert abs(centres[0] - op.EPOCH[0]) < 1e-9 and abs(centres[-1] - op.EPOCH[1]) < 1e-9 and freqs[-1] <= op.TFR_FMAX
    assert abs(freqs[1] - freqs[0] - 2.0) < 1e-9                       # 0.5 s Welch segments -> 2 Hz bins
    m = p[:, 0].mean(axis=0)
    f_i, t_i = np.unravel_index(np.argmax(m), m.shape)
    assert abs(freqs[f_i] - 20) <= 1 and 1.0 <= centres[t_i] <= 2.0, (freqs[f_i], centres[t_i])
    assert m.max() > 10 * p[:, 1].mean(axis=0).max()                  # channel 10 has no burst


def test_continuous_welch_tracks_a_rhythm_switching_on():
    fs = op.FS
    t = np.arange(int(60 * fs)) / fs
    rng = np.random.default_rng(2)
    y = rng.standard_normal((2, len(t)))
    y[0, t >= 30] += 10 * np.sin(2 * np.pi * 10 * t[t >= 30])      # 10 Hz from 30 s on, channel 0 only
    psd, freqs, centres = op.continuous_welch(y)
    assert psd.shape == (2, len(freqs), len(centres)) and abs(freqs[1] - freqs[0] - 1.0) < 1e-9
    assert abs(centres[0] - 1.0) < 1e-9 and abs(centres[1] - centres[0] - 1.0) < 1e-9 and freqs[-1] <= op.TFR_FMAX
    f10 = int(np.argmin(np.abs(freqs - 10)))
    before, after = psd[0, f10, centres < 28].mean(), psd[0, f10, centres > 32].mean()
    assert after > 100 * before and psd[1, f10, centres > 32].mean() < 2 * psd[1, f10, centres < 28].mean()
    assert op.continuous_welch(y[:, :100])[0] is None


def test_session_gates_fallbacks():
    runs_blocks = [{"blocks": [{"gate_A": "block", "gate_B": "sprt"}]}]
    assert op.session_gates({}, runs_blocks) == {"A": "block", "B": "sprt"}
    assert op.session_gates({"config": {"online_adaptation": {"finetune_gate": "sprt"}}}, [{"blocks": [{"n_trials": "4"}]}]) == {"A": "sprt", "B": "sprt"}
    assert op.session_gates({}, [{"blocks": []}]) == {"A": "none", "B": "none"}


def test_sprt_bounds_match_the_gate_decisions():
    from main.Utils.sprt_gate import SprtGate
    sp = (0.65, 0.85, 0.05, 0.2)
    lo, hi, be = op.sprt_bounds([2, 10, 11], *sp)
    assert lo[0] > 0 and lo[0] < 0.5 and hi[1] > 1 and hi[2] <= 1 and abs(be - 0.7596) < 1e-3  # 2 wrong / 11 right
    rng = np.random.default_rng(0)
    for _ in range(300):                                   # first decision of the gate == first accuracy outside the lines
        g, c = SprtGate(*sp), 0
        for k in range(1, 60):
            ok = bool(rng.random() < 0.76)
            c += ok
            d = g.update(ok)
            lo, hi, _ = op.sprt_bounds(k, *sp)
            assert d == ("finetune" if c / k <= lo + 1e-12 else "good" if c / k >= hi - 1e-12 else None), (k, c, d)
            if d:
                break


def test_sprt_scores_replay_adds_up_and_restarts_after_a_decision():
    trials = [{"trial": i, "ok_B": o} for i, o in enumerate((True, None, False, False, False, True))]
    sc = op.sprt_scores({"trials": trials, "sprt": []}, "B", "block", (0.65, 0.85, 0.05, 0.2))
    assert [x[0] for x in sc] == [0, 1, 2, 3, 4, 5] and [x[2] for x in sc] == [True, False, True, True, True, True]
    assert [round(x[1], 3) for x in sc] == [0.268, 0.268, -0.579, -1.426, -2.274, 0.268]   # right, -, wrong x3 -> finetune
    assert sc[4][3] == "finetune"


def test_sprt_scores_online_rows_keep_stale_trials_at_the_logged_score():
    # online: decision at trial 8, trial 9 still counted (batched), reset when the finetune was applied, 10 stale at 0
    rows = [("8", "0", "-0.847", "-2.048", "finetune"), ("9", "1", "0.268", "0.268", ""), ("10", "1", "0.000", "0.000", "stale"),
            ("12", "1", "0.268", "0.268", ""), ("13", "1", "0.268", "0.537", "")]
    run = {"trials": [{"trial": t} for t in (8, 9, 10, 12, 13)],
           "sprt": [{"trial": t, "model": "A", "correct": c, "step": s, "score": v, "decision": d} for t, c, s, v, d in rows]}
    sc = op.sprt_scores(run, "A", "sprt", (0.65, 0.85, 0.05, 0.2))
    assert [x[0] for x in sc] == [0, 1, 2, 3, 4] and sc[0][3] == "finetune"
    assert [x[2] for x in sc] == [True, True, False, True, True] and sc[2][1] == 0.0 and sc[2][4] is True


def test_score_segments_restart_where_the_score_was_reset():
    # online: decision at trial 8, trial 9 still counted (batched, from 0), reset when the finetune was applied,
    # stale trial left out, trial 12 from 0 again
    sc = [(0, -2.048, True, "finetune", False), (1, 0.268, True, "", True), (3, 0.268, True, "", True),
          (4, 0.537, True, "", True)]
    segs = op.score_segments(sc, 0.65, 0.85)
    # trial 1's segment ends without a decision and was reset again -> dropped (drawn like a stale trial)
    assert [[p[0] for p in s] for s in segs] == [[-0.5, 0], [2.5, 3, 4]]
    assert segs[1][0] == (2.5, 0.0) and segs[1][-1] == (4, 0.537)
    # the run's last segment stays even without a decision
    assert [[p[0] for p in s] for s in op.score_segments(sc[:2], 0.65, 0.85)] == [[-0.5, 0], [0.5, 1]]


def test_end_label_y_pushes_close_labels_apart():
    assert op.end_label_y([54.2, 62.4]) == [54.2, 62.4]                      # 8.2 apart: left as they are
    assert [round(y, 6) for y in op.end_label_y([79.2, 81.2])] == [76.7, 83.7]
    assert [round(y, 6) for y in op.end_label_y([66.7, 62.5])] == [68.1, 61.1]

def test_run_accuracy_is_cumulative_over_scored_trials():
    trials = [{"ok_B": o} for o in (True, None, False, True, True)]
    assert op.run_accuracy(trials, "B") == [(0, 1.0), (2, 0.5), (3, 2 / 3), (4, 0.75)]


def test_sprt_stretches_split_at_decisions_and_skip_unscored():
    steps = [(0, True, ""), (1, None, "stale"), (2, False, ""), (3, False, "finetune"),
             (4, True, ""), (5, True, "shadow_good"), (6, False, "")]
    st = op.sprt_stretches(steps)
    assert [s["end"] for s in st] == ["finetune", "good", "open"]
    assert st[0]["idx"] == [0, 2, 3] and st[0]["n"] == [1, 2, 3] and abs(st[0]["acc"][-1] - 1 / 3) < 1e-9
    assert st[1]["n"] == [1, 2] and st[1]["acc"] == [1.0, 1.0] and st[2]["acc"] == [0.0]


def test_fire_points_go_to_the_decision_not_to_later_saved_trials():
    trials = [{"trial": i} for i in range(8)]
    st = [{"idx": [0, 1, 2], "n": [1, 2, 3], "acc": [1.0, 0.5, 1 / 3], "end": "finetune"},
          {"idx": [3, 4, 5, 6, 7], "n": [1, 2, 3, 4, 5], "acc": [1.0, 1.0, 1.0, 0.75, 0.8], "end": "open"}]
    run = {"trials": trials, "blocks": [{"n_trials": "4", "ft_A": "1"}, {"n_trials": "4", "ft_A": "1"}]}
    # SPRT model: decision at trial 2, save covered trial 3 too -> placed on the finetune end (3, 1/3); 2nd has no decision
    assert op.fire_points(run, "A", "sprt", st) == ([(2, 3, 1 / 3)], 1)
    # block model: fires after trials 3 and 7 -> at those block ends (n / acc from the last counted trial up to there)
    assert op.fire_points(run, "A", "block", st) == ([(3, 1, 1.0), (7, 5, 0.8)], 0)
    run["blocks"][1]["n_trials"] = "3"                      # save after trial 6: the block end at or before it is trial 3
    assert op.fire_points(run, "A", "block", []) == ([(3, None, None), (3, None, None)], 0)


@with_session
def test_sprt_steps_online_csv_for_sprt_model_replay_for_block_model(sess):
    run = sess["runs"][0]
    run["sprt"] = [{"trial": str(t["trial"]), "model": "A", "correct": "0" if k == 1 else "1",
                    "decision": "stale" if k == 0 else "", "score": "0"} for k, t in enumerate(run["trials"])]
    st = op.sprt_steps(run, "A", "sprt", (0.65, 0.85, 0.05, 0.2))
    assert st[0] == (0, None, "stale") and st[1] == (1, False, "") and len(st) == len(run["trials"])
    rp = op.sprt_steps(run, "B", "block", (0.65, 0.85, 0.05, 0.2))
    assert [x[1] for x in rp] == [t["ok_B"] for t in run["trials"]]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        t = time.perf_counter()
        try:
            fn()
            print(f"PASS {name} ({time.perf_counter() - t:.1f}s)")
        except Exception as e:
            import traceback
            failed += 1
            print(f"FAIL {name}: {e!r}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
