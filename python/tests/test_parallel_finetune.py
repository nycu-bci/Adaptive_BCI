"""
A/B 雙模型平行微調、live 切換規則、MODEL_PREDICTION log 的測試 (不需要 Unity / EEG 裝置，用暫存資料夾)。

用法：/opt/anaconda3/envs/AdenVRBCI/bin/python python/tests/test_parallel_finetune.py   (或 pytest 這個檔案)
"""
import io
import os
import re
import sys
import time
import hashlib
import tempfile
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch

import main.Utils.config as config
import main.Utils.global_value as gv
import main.Utils.trial_scoring as ts
from main.EEG.models import SCCNet
from main.EEG.EEGPrediction import EEGPredictor
from main.EEG.EEG_Train import EEGFineTunePipeline
from main.Utils.UnityMarkerReader import UnityTCPReader
from main.Utils.file_pointer_reader import readLogFromPointer

LIVE_PATTERN = re.compile(r'Trial\s+(\d+)\s+(START|CUT|END):\s*([\d\.]+)(?:\s+LABEL:\s*(\d+))?', re.IGNORECASE)


def make_ckpt(path, n_chans, seed=0):
    torch.manual_seed(seed)
    m = SCCNet(samples=500, channels=n_chans, n_classes=2, sfreq=500)
    torch.save({"model_state_dict": m.state_dict(), "n_chans": n_chans, "n_outputs": 2, "n_times": 500}, path)


class Env:
    """把 checkpoint / 暫存 / run 資料夾導向暫存目錄，並重設 global_value 的 A/B 狀態"""

    def __init__(self):
        self.dir = tempfile.mkdtemp()
        self.saved = {k: getattr(gv, k) for k in
                      ("A_CHECKPOINT", "B_CHECKPOINT", "NOW_TRAINED_CHECKPOINT", "LIVE_MODE", "live_model",
                       "train_np_data", "last_block_trials", "eeg_buffer")}
        self.saved_cfg = (config.EEG_CHECKPOINT_TMP_BASE_FILE, config.getRunDataDir)
        gv.A_CHECKPOINT = os.path.join(self.dir, "cA_000.pth")
        gv.B_CHECKPOINT = os.path.join(self.dir, "cB_000.pth")
        gv.NOW_TRAINED_CHECKPOINT = gv.A_CHECKPOINT
        gv.LIVE_MODE, gv.live_model = "A", "A"
        gv.train_np_data, gv.last_block_trials = [], None
        for log in gv.prediction_logs.values():
            log.clear()
        config.EEG_CHECKPOINT_TMP_BASE_FILE = os.path.join(self.dir, "tmp") + os.sep
        os.makedirs(config.EEG_CHECKPOINT_TMP_BASE_FILE)
        config.getRunDataDir = lambda: self.dir
        make_ckpt(gv.A_CHECKPOINT, 22)  # 預訓練 A：22 通道

    def close(self):
        for k, v in self.saved.items():
            setattr(gv, k, v)
        config.EEG_CHECKPOINT_TMP_BASE_FILE, config.getRunDataDir = self.saved_cfg

    def new_block(self, t0, seed):
        """產生一個 4-trial block：.pt、trial 時間/標籤、兩個模型在 trial 期間的假 live 預測"""
        rng = np.random.default_rng(seed)
        y = np.array([0, 1, 0, 1])
        path = os.path.join(self.dir, f"data_{seed}.pt")
        torch.save({"x_data": rng.standard_normal((4, config.N_CHANNELS, 1000)),
                    "y_data": y, "failures": np.zeros(4)}, path)
        gv.train_np_data.append(path)
        trials = {i: {"start": t0 + 10 * i, "end": t0 + 10 * i + 6, "label": int(y[i])} for i in range(4)}
        gv.last_block_trials = trials
        with gv.prediction_log_lock:
            for i, t in trials.items():
                for k in range(20):
                    tt = t["start"] + 0.3 * k
                    gv.prediction_logs["A"].append((tt, t["label"], 0.9 if t["label"] else 0.1))      # A 全對
                    gv.prediction_logs["B"].append((tt, 1 - t["label"], 0.1 if t["label"] else 0.9))  # B 全錯
        return trials


def test_unity_vote_matches_autosaber():
    assert ts.unity_vote([1]) is None and ts.unity_vote([]) is None
    # n=2：權重 1,5 -> total 6，count1 只有最新=1 時 5 >= 3
    assert ts.unity_vote([0, 1]) == 1 and ts.unity_vote([1, 0]) == 0
    # n=5：權重 1,2,3,4,5 total 15；[1,1,1,0,0] -> count1=6 < 7.5 -> 0；[0,0,1,1,1] -> 12 -> 1
    assert ts.unity_vote([1, 1, 1, 0, 0]) == 0 and ts.unity_vote([0, 0, 1, 1, 1]) == 1
    # 只看最後 100 個
    assert ts.unity_vote([1] * 500 + [0] * 100) == 0
    # 半數捨入 (round half to even)：n=3 權重 1,3,5；total 9，[0,0,1] -> 5>=4.5 -> 1
    assert ts.unity_vote([0, 0, 1]) == 1


def test_window_vote_tie_uses_mean_probability():
    e = lambda p, q: (0.0, p, q)
    assert ts.window_vote([e(1, .9), e(1, .8), e(0, .1)]) == 1
    assert ts.window_vote([e(1, .6), e(0, .1)]) == 0     # 平手，mean prob 0.35 -> 0
    assert ts.window_vote([e(1, .9), e(0, .8)]) == 1     # 平手，mean 0.85 -> 1
    assert ts.window_vote([]) is None


def test_model_prediction_suffix_and_parse():
    logs = {"A": [(100.0 + 0.01 * i, 1, 0.9) for i in range(200)], "B": []}
    gv.live_model = "A"
    suffix = ts.model_prediction_suffix(102.47, logs)
    assert suffix == "MODEL_PREDICTION: A=1 B=NA LIVE=A AT: 102.000", suffix
    line = f"Trial 2 END: 102.470 LABEL: 0 {suffix}"
    m = LIVE_PATTERN.match(line)
    assert m and float(m.group(3)) == 102.47 and m.group(4) == "0"


def test_end_line_written_only_on_end():
    gv.live_model = "A"
    reader = UnityTCPReader()
    reader.csv_file = io.StringIO()
    now = time.time()
    with gv.prediction_log_lock:
        for log in gv.prediction_logs.values():
            log.clear()
        for k in range(200):
            gv.prediction_logs["A"].append((now - 3 + 0.01 * k, 1, 0.9))
            gv.prediction_logs["B"].append((now - 3 + 0.01 * k, 0, 0.1))
    gv.run_mode = ""
    for msg in (f"Trial 0 START: {now - 3:.3f} LABEL: 1 MODE: Adaptive", f"Trial 0 CUT: {now - 1:.3f}",
                f"Trial 0 END: {now:.3f} LABEL: 1", "Close eyes: 123.456"):
        reader.process_message(msg, None)
    lines = reader.csv_file.getvalue().splitlines()
    assert lines[0].endswith("LABEL: 1 MODE: Adaptive") and "MODEL_PREDICTION" not in lines[0]
    assert gv.run_mode == "Adaptive"
    assert lines[1] == f"Trial 0 CUT: {now - 1:.3f}"
    assert lines[2].startswith(f"Trial 0 END: {now:.3f} LABEL: 1 MODEL_PREDICTION: A=1 B=0 LIVE=A AT: ")
    assert lines[3] == "Close eyes: 123.456"

    path = os.path.join(tempfile.mkdtemp(), "log.txt")
    open(path, "w").write("\n".join(lines) + "\n")
    trials, _, n = readLogFromPointer(path, 0)
    assert n == 4 and trials[0]["label"] == 1 and "start" in trials[0] and "end" in trials[0] and len(trials[0]["cut"]) == 1


def test_run_dir_uses_subject_and_session():
    base = tempfile.mkdtemp()
    saved = (getattr(config, "__REALTIME_BASE_FILE"), gv.subject, gv.session, gv.runCount)
    try:
        setattr(config, "__REALTIME_BASE_FILE", base)
        gv.runCount = 2
        gv.subject = gv.session = ""
        assert config.getRunDataDir() == os.path.join(base, "run2")
        gv.subject, gv.session = "01", "3"
        assert config.getRunDataDir() == os.path.join(base, "sub01", "ses3", "run2")
        assert os.path.isdir(os.path.join(base, "sub01", "ses3", "run2"))
    finally:
        setattr(config, "__REALTIME_BASE_FILE", saved[0])
        gv.subject, gv.session, gv.runCount = saved[1:]


def test_switch_rule_strict_two_in_a_row():
    env = Env()
    try:
        p = EEGFineTunePipeline()
        gv.LIVE_MODE = "auto"
        S = lambda a, b: {"A": (a, 4), "B": (b, 4)}
        p._decide_live(S(2, 3)); assert gv.live_model == "A" and p.streak == 1
        p._decide_live(S(3, 3)); assert gv.live_model == "A" and p.streak == 0   # 平手重設
        p._decide_live(S(2, 3)); p._decide_live(S(4, 3)); assert gv.live_model == "A" and p.streak == 0  # 輸了重設
        p._decide_live(S(1, 2)); p._decide_live(S(1, 4)); assert gv.live_model == "B" and p.streak == 0  # 連兩次 -> 切換
        p._decide_live(S(4, 3)); p._decide_live(S(3, 4)); assert gv.live_model == "B" and p.streak == 0  # A 贏一次又輸 -> 不切
        p._decide_live(S(4, 3)); p._decide_live(S(4, 0)); assert gv.live_model == "A"                    # 可切回
        p._decide_live({"A": (0, 0), "B": (3, 4)}); assert gv.live_model == "A" and p.streak == 0        # 無可計分 trial
        gv.LIVE_MODE = "B"; p._decide_live(S(4, 0)); assert gv.live_model == "B"                          # 固定模式
    finally:
        env.close()


def test_parallel_finetune_two_chains_and_stale_guard():
    env = Env()
    try:
        pred_b = EEGPredictor(tcp_server=None, name="B", live=False)  # 檔案不存在 -> 產生 32 通道隨機 cB_000
        assert os.path.exists(gv.B_CHECKPOINT)
        assert torch.load(gv.B_CHECKPOINT, map_location="cpu")["n_chans"] == config.N_CHANNELS
        a_before = hashlib.md5(open(gv.A_CHECKPOINT, "rb").read()).hexdigest()

        pipe = EEGFineTunePipeline(tcp_server=None)
        pipe.init_pipeline()
        assert pipe.slots["A"].n_chans == 22 and pipe.slots["B"].n_chans == config.N_CHANNELS
        assert pipe.slots["A"].buffer is not pipe.slots["B"].buffer

        t0 = 1_000_000.0
        env.new_block(t0, seed=1)
        pipe.run_calibration()
        env.new_block(t0 + 100, seed=2)
        pipe.run_calibration()

        names = sorted(os.listdir(env.dir))
        for f in ("cA_001.pth", "cA_002.pth", "cB_001.pth", "cB_002.pth", "ab_blocks.csv"):
            assert f in names, (f, names)
        ck = lambda f: torch.load(os.path.join(env.dir, f), map_location="cpu")
        assert ck("cA_002.pth")["n_chans"] == 22 and ck("cB_002.pth")["n_chans"] == config.N_CHANNELS
        assert gv.A_CHECKPOINT.endswith("cA_002.pth") and gv.B_CHECKPOINT.endswith("cB_002.pth")
        assert gv.NOW_TRAINED_CHECKPOINT == gv.A_CHECKPOINT                    # live = A
        assert hashlib.md5(open(os.path.join(env.dir, "cA_000.pth"), "rb").read()).hexdigest() == a_before
        # 各自的 replay buffer、各自的暫存 checkpoint
        n_a = sum(len(v) for v in pipe.slots["A"].buffer.values())
        n_b = sum(len(v) for v in pipe.slots["B"].buffer.values())
        assert n_a == n_b > 0 and pipe.slots["A"].buffer is gv.replay_buffer
        tmp = os.listdir(config.EEG_CHECKPOINT_TMP_BASE_FILE)
        assert "ftA-best.pth" in tmp and "ftB-best.pth" in tmp
        # A 的預測全對、B 全錯 -> 計分正確
        rows = open(os.path.join(env.dir, "ab_blocks.csv")).read().splitlines()
        assert len(rows) == 3 and rows[1].split(",")[2:4] == ["4", "0"]
        assert rows[0].endswith(",mode") and rows[1].endswith(f",{gv.run_mode}")

        # 舊資料保護：沒有新 block 時不訓練、不新增檔案，仍會廣播 calibration done
        sent = []
        pipe.tcp_server = type("T", (), {"broadcast": lambda self, m: sent.append(m)})()
        before = sorted(os.listdir(env.dir))
        pipe.run_calibration()
        assert sorted(os.listdir(env.dir)) == before and sent == [config.CALIBRATION_FINISH_STR]
        assert pipe.block == 2
        # B 變成 live：NOW_TRAINED_CHECKPOINT 指向 B 的鏈
        gv.LIVE_MODE = "B"
        env.new_block(t0 + 200, seed=3)
        pipe.run_calibration()
        assert gv.live_model == "B" and gv.NOW_TRAINED_CHECKPOINT == gv.B_CHECKPOINT and gv.B_CHECKPOINT.endswith("cB_003.pth")
        del pred_b
    finally:
        env.close()


def test_predictor_subset_channels_and_only_live_broadcasts():
    env = Env()
    try:
        make_ckpt(gv.B_CHECKPOINT, config.N_CHANNELS, seed=1)
        gv.eeg_buffer = np.random.default_rng(0).standard_normal((config.N_CHANNELS, 500))
        sent = []
        tcp = type("T", (), {"broadcast": lambda self, m: sent.append(m)})()
        a = EEGPredictor(tcp, name="A", live=True)
        b = EEGPredictor(tcp, name="B", live=False)
        assert len(a.channel_pos) == 22 and len(b.channel_pos) == config.N_CHANNELS
        a.start_predict_eeg_thread(); b.start_predict_eeg_thread()
        time.sleep(1.5)
        a.end_predict_eeg_thread(); b.end_predict_eeg_thread()
        assert len(gv.prediction_logs["A"]) > 5 and len(gv.prediction_logs["B"]) > 5
        assert len(sent) == len(gv.prediction_logs["A"])                    # 只有 live 的 A 送給 Unity
        assert all(m in ("0", "1") for m in sent)
        # 切換 live
        a.live, b.live = False, True
        sent.clear()
        n_a = len(gv.prediction_logs["A"]); n_b = len(gv.prediction_logs["B"])
        a.start_predict_eeg_thread(); b.start_predict_eeg_thread()
        time.sleep(1.0)
        a.end_predict_eeg_thread(); b.end_predict_eeg_thread()
        assert len(sent) == len(gv.prediction_logs["B"]) - n_b > 0
    finally:
        env.close()


def test_channel_mismatch_raises_and_does_not_overwrite():
    env = Env()
    try:
        # 32 通道權重卻標成 22 通道 -> 載入失敗；檔案不能被改寫
        make_ckpt(gv.A_CHECKPOINT, 32)
        ck = torch.load(gv.A_CHECKPOINT, map_location="cpu"); ck["n_chans"] = 22; torch.save(ck, gv.A_CHECKPOINT)
        before = hashlib.md5(open(gv.A_CHECKPOINT, "rb").read()).hexdigest()
        try:
            EEGPredictor(None, name="A")
            raise AssertionError("應該要報錯")
        except RuntimeError:
            pass
        assert hashlib.md5(open(gv.A_CHECKPOINT, "rb").read()).hexdigest() == before
    finally:
        env.close()


def test_switch_streak_is_read_from_config():
    env = Env()
    old = config.SWITCH_STREAK
    try:
        gv.LIVE_MODE = "auto"
        S = lambda a, b: {"A": (a, 4), "B": (b, 4)}
        config.SWITCH_STREAK = 3
        p = EEGFineTunePipeline()
        for _ in range(2):
            p._decide_live(S(1, 3))
        assert gv.live_model == "A" and p.streak == 2        # 2 次還不夠
        p._decide_live(S(1, 3))
        assert gv.live_model == "B"                          # 第 3 次才切換
        config.SWITCH_STREAK = 1
        p._decide_live(S(4, 0)); assert gv.live_model == "A"  # 1 次就切回 A
    finally:
        config.SWITCH_STREAK = old
        env.close()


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
