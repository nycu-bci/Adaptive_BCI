"""
Runtime of the biased-feedback experiment.

One object per Python process, created by main_start. Python decides
everything; Unity only shows the screen and sends markers:
  - which phase the next run belongs to (from the completed runs of this
    session, see Utils/session_plan.py)
  - which checkpoints A (live) and B (recorded only) load, and which one
    is updated
  - what A sends to Unity: real prediction / label flip (bias) / sham
    (assisted calibration)
  - when to update: bias runs only, every experiment.update_interval
    trials, no accuracy gate; a bias run starts from the end checkpoint
    of the last counted bias run (updates of a redone / crashed run are
    dropped)
  - M0 / M1 offline training when the assisted / standard phase ends,
    again when the runs they were trained on no longer count
Files per run: run_info.json (phase, scene, valid, status, checkpoints,
flip ratio, checks) and trials.csv.
"""

import csv
import glob
import os
import threading
import time
import traceback

import numpy as np

import main.Utils.config as config
import main.Utils.global_value as global_value
from main.Utils import session_plan, trial_scoring
from main.Utils.feedback_policy import ShamSchedule, sham_seed, suppressed_hand
from main.Utils.some_functions import highest_version

TAG_INFO = config.TAGS.INFO.value
TAG_WARN = config.TAGS.WARNING.value
TAG_ERR = config.TAGS.ERROR.value
PHASE_ZH = session_plan.PHASE_NAMES_ZH
SCENE_ZH = session_plan.SCENE_NAMES_ZH
TRIALS_HEADER = [
    "trial",
    "phase",
    "label",
    "vote_ts",
    "unity_vote",
    "unity_ok",
    "sent_vote",
    "raw_vote_A",
    "raw_vote_B",
    "raw_ok_A",
    "raw_ok_B",
    "n_changed_in_window",
    "sham_planned_ok",
    "updates_before_vote",
    "stale",
]


class Experiment:
    def __init__(self, subject, session, group, bias, exp_cfg=None, log=print):
        if group not in session_plan.GROUPS:
            raise ValueError(f"group must be one of {session_plan.GROUPS}")
        self.subject, self.session, self.group, self.bias = (
            str(subject),
            str(session),
            group,
            bias,
        )
        self.cfg = dict(config.EXPERIMENT if exp_cfg is None else exp_cfg)
        self.plan = session_plan.SessionPlan(self.cfg["runs"])
        self.suppressed = suppressed_hand(bias)
        self.log = log
        self.lock = threading.Lock()
        self.buffer_ready = False
        # reason the next run cannot be valid (e.g. M0 training failed)
        self.blocked = None
        self._reset_run(None)

    # ---------- paths ----------
    @property
    def session_dir(self):
        return config.getSessionDir()

    @property
    def base_checkpoint(self):
        return os.path.join(config.EEG_CHECKPOINT_MAIN_BASE_FILE, "cA_000.pth")

    def model_file(self, name):
        from main.EEG.offline_calibration import model_path

        return model_path(self.session_dir, name)

    def chain_checkpoint(self, prefix):
        """Newest checkpoint file of a chain (cA_ / cB_), None if none."""
        d = config.getSessionCheckpointDir()
        top = highest_version(d, prefix)
        return (
            None if top is None else os.path.join(d, f"{prefix}{top:03d}.pth")
        )

    def bias_start(self, name):
        """Checkpoint model A / B starts the next bias run from.

        The end checkpoint of the last counted bias run, so the updates of
        a redone or crashed run are dropped. None before the first bias
        run (start from M1).
        """
        done = session_plan.runs_of_phase(self.session_dir, "bias")
        if not done:
            return None
        end = done[-1][2].get(f"end_checkpoint_{name}")
        if end:
            return end
        # run_info.json written before end checkpoints were recorded
        return self.chain_checkpoint(f"c{name}_")

    # ---------- progress ----------
    def n_completed(self):
        return len(session_plan.completed_runs(self.session_dir))

    def next_phase(self):
        return self.plan.phase_at(self.n_completed())

    def summary_lines(self):
        hand = {0: "右手", 1: "左手"}
        done = self.n_completed()
        phase, k, n = self.plan.phase_at(done)
        cfg = self.cfg
        updated = "A" if self.group == "adaptive" else "B"
        schedule = " → ".join(
            f"{PHASE_ZH[p]} {self.plan.runs[p]}" for p in session_plan.PHASES
        )
        lines = [
            f"受試者 {self.subject}  session {self.session}  "
            f"組別 {self.group}  偏誤 {self.bias}"
            f"（偏袒{hand[1 - self.suppressed]}、"
            f"壓制{hand[self.suppressed]}）",
            f"改 label 比例 {cfg['flip_step']}/{cfg['flip_den']}；"
            f"更新：偏誤 run 每 {cfg['update_interval']} 個 trial"
            f"（{updated}）；A 是 live",
            f"排程：{schedule}",
            f"已完成 {done} 個 run；下一個：{PHASE_ZH[phase]} {k}"
            + (f" / {n}" if n else ""),
        ]
        include = self.cfg["m1_include_assisted"]
        for name in ("m0", "m1"):
            path = self.model_file(name)
            if not os.path.exists(path):
                state = "尚未訓練"
            elif self._model_current(name, include):
                state = path
            else:
                state = f"{path}（訓練用的 run 已變動，到時會重新訓練）"
            lines.append(f"{name.upper()}: {state}")
        return lines

    def _model_current(self, name, include_assisted):
        from main.EEG.offline_calibration import is_up_to_date

        return is_up_to_date(self.session_dir, name, include_assisted)

    def startup(self, redo_last=False):
        if redo_last:
            n = session_plan.mark_redo_last(self.session_dir)
            if n is None:
                self.log(
                    f"{TAG_WARN} --redo_last：這個 session 還沒有完成的 run，"
                    "沒有東西要重做"
                )
            else:
                self.log(
                    f"{TAG_INFO} --redo_last：run{n} 標記為重做，不算進進度"
                )
        for w in session_plan.check_other_sessions(
            os.path.dirname(self.session_dir),
            self.session,
            self.group,
            self.bias,
        ):
            self.log(f"{TAG_WARN} {w}")
        self.log(f"{TAG_INFO} ===== 偏誤回饋實驗設定，請核對 =====")
        for line in self.summary_lines():
            self.log(f"{TAG_INFO}   {line}")

    # ---------- lobby: models for the next run ----------
    def ensure_models(self):
        """Train the M0 / M1 the finished phases need.

        A model is trained when it is missing, or again when the runs it
        was trained on are not the counted ones any more (--redo_last of
        a phase's last run); the old file is kept as
        {name}_stale_{time}.pth. A new M0 makes M1 out of date too,
        because M1 starts from M0. Returns True when every needed model
        exists.
        """
        from main.EEG.offline_calibration import (
            archive_model,
            train_phase_model,
        )

        ok = True
        include = self.cfg["m1_include_assisted"]
        retrained = False
        for name in self.plan.models_needed(self.n_completed()):
            exists = os.path.exists(self.model_file(name))
            if exists and not retrained and self._model_current(name, include):
                continue
            phase_done = "assisted" if name == "m0" else "standard"
            try:
                if exists:
                    old = archive_model(self.session_dir, name)
                    reason = (
                        "M0 重新訓練了"
                        if retrained
                        else "訓練用的 run 和目前算數的 run 不同"
                    )
                    self.log(
                        f"{TAG_WARN} {name.upper()} 過期（{reason}），"
                        f"舊模型改名為 {os.path.basename(old)}"
                    )
                self.log(
                    f"{TAG_INFO} {PHASE_ZH[phase_done]}結束，"
                    f"開始離線訓練 {name.upper()}"
                    "（請等訓練完成再開始下一個 run）"
                )
                train_phase_model(
                    self.session_dir,
                    name,
                    include_assisted=include,
                    log=self.log,
                )
                retrained = True
            except Exception as e:
                traceback.print_exc()
                self.log(
                    f"{TAG_ERR} {name.upper()} 訓練失敗：{e}。"
                    "下一個 run 會標記為無效；修好後重開 Python 會再訓練一次"
                )
                ok = False
                break
        return ok

    def prepare_lobby(self):
        """Get ready for the next run when the lobby opens.

        Called before the predictors reload: trains the models that are
        due and sets the A / B checkpoints.
        """
        self.blocked = None if self.ensure_models() else "M0 / M1 訓練失敗"
        phase, k, n = self.next_phase()
        a = self.assignment(phase)
        for name in ("A", "B"):
            path = a[name]
            if not (path and os.path.exists(path)):
                path = self.base_checkpoint
            if a[name] and path != a[name]:
                self.log(
                    f"{TAG_WARN} {name} 的 checkpoint 不存在：{a[name]}，"
                    f"暫時用 {os.path.basename(path)}"
                )
                self.blocked = self.blocked or f"{name} 的 checkpoint 不存在"
            setattr(global_value, f"{name}_CHECKPOINT", path)
        global_value.LIVE_MODE = global_value.live_model = "A"
        global_value.NOW_TRAINED_CHECKPOINT = global_value.A_CHECKPOINT
        global_value.feedback.set_real()
        scene = SCENE_ZH[session_plan.SCENE_OF[phase]]
        if phase == "extra":
            self.log(
                f"{TAG_WARN} 今天的排程已經全部完成；再跑的 run 會記為「額外」"
                "(M1、真實回饋、不算進分析)"
            )
        self.log(
            f"{TAG_INFO} ===== 下一個 run：{PHASE_ZH[phase]} {k}"
            + (f" / {n}" if n else "")
            + f"，請選「{scene}」 ====="
        )
        self.log(f"{TAG_INFO} A = {global_value.A_CHECKPOINT}")
        self.log(f"{TAG_INFO} B = {global_value.B_CHECKPOINT}")
        if self.blocked:
            self.log(f"{TAG_ERR} 這個 run 會標記為無效：{self.blocked}")

    def assignment(self, phase):
        return session_plan.model_assignment(
            phase,
            self.group,
            self.base_checkpoint,
            self.model_file("m0"),
            self.model_file("m1"),
            adaptive_chain=self.bias_start("A"),
            static_chain=self.bias_start("B"),
        )

    # ---------- a run ----------
    def _reset_run(self, info):
        self.run = info
        self.trials = {}
        # time.time() of each update trigger (after the trial END)
        self.triggers = []
        # swap time of each update (new weights in use), None = no change
        self.swaps = []

    def begin_run(self, scene, game):
        """Start a run when a scene opens from the lobby.

        scene is "beatsaber" or "task".
        """
        phase, k, n = self.next_phase()
        expected = session_plan.SCENE_OF[phase]
        valid = scene == expected and phase != "extra" and not self.blocked
        a = self.assignment(phase)
        info = {
            "run": global_value.runCount,
            "phase": phase,
            "phase_index": k,
            "phase_runs": n,
            "scene": scene,
            "expected_scene": expected,
            "valid": bool(valid),
            "status": "started",
            "group": self.group,
            "bias": self.bias,
            "suppressed": self.suppressed,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint_A": global_value.A_CHECKPOINT,
            "checkpoint_B": global_value.B_CHECKPOINT,
            "update": a["update"] if valid else None,
            "feedback": a["feedback"] if valid else "real",
            "flip": f"{self.cfg['flip_step']}/{self.cfg['flip_den']}",
        }
        if self.blocked:
            info["invalid_reason"] = self.blocked
        elif scene != expected:
            info["invalid_reason"] = (
                f"場景錯誤：選了 {scene}，排程是 {expected}"
            )
            self.log(
                f"{TAG_WARN} 場景和排程不符（{PHASE_ZH[phase]} 應該用"
                f"「{SCENE_ZH[expected]}」）：這個 run 標記為無效，"
                "不訓練、不更新、不算進度。請回大廳選正確的場景"
            )
        elif phase == "extra":
            info["invalid_reason"] = "排程已完成"
        with self.lock:
            self._reset_run(info)
        session_plan.write_run_info(config.getRunDataDir(), info)

        fb = info["feedback"]
        if fb == "sham":
            global_value.feedback.set_sham(
                ShamSchedule(
                    sham_seed(
                        self.subject, self.session, global_value.runCount
                    ),
                    self.cfg["sham_trials_per_hand"],
                    self.cfg["sham_successes"],
                ),
                self.cfg["sham_send_num"],
                self.cfg["sham_send_den"],
            )
        elif fb == "flip":
            global_value.feedback.set_flip(
                self.suppressed, self.cfg["flip_step"], self.cfg["flip_den"]
            )
        else:
            global_value.feedback.set_real()
        if info["update"] and not self.buffer_ready:
            self.prefill_buffers(game)
        self.log(
            f"{TAG_INFO} run{global_value.runCount} 開始：{PHASE_ZH[phase]} {k}"
            + (f" / {n}" if n else "")
            + f"，回饋 {fb}，更新 {info['update'] or '無'}，有效 {valid}"
        )

    def prefill_buffers(self, game):
        """Fill the replay buffers before the first bias run of this process.

        They start with the standard-calibration windows, then the blocks
        of earlier bias runs (after a Python restart), in order.
        """
        import torch
        from main.EEG.EEG_Train import prepare_calibration_dataset
        from main.EEG.MI_train import ReplayBuffer

        runs = session_plan.runs_of_phase(
            self.session_dir, "standard"
        ) + session_plan.runs_of_phase(self.session_dir, "bias")
        for slot in game.ft_pipeline.slots.values():
            slot.buffer = ReplayBuffer()
        n_files = 0
        for n, d, _ in runs:
            for path in sorted(glob.glob(os.path.join(d, "data_*.pt"))):
                data = torch.load(path, map_location="cpu", weights_only=False)
                for name, slot in game.ft_pipeline.slots.items():
                    fails = data.get(f"failures_{name}", data["failures"])
                    slot.buffer.add(
                        prepare_calibration_dataset(
                            [np.asarray(data["x_data"])[:, slot.positions, :]],
                            [data["y_data"]],
                            [fails],
                        )
                    )
                n_files += 1
        self.buffer_ready = True
        sizes = {
            name: slot.buffer.sizes()
            for name, slot in game.ft_pipeline.slots.items()
        }
        self.log(
            f"{TAG_INFO} replay buffer 預先放入 {len(runs)} 個 run（{n_files} 個檔）："
            + "; ".join(
                f"{k} train {v[0]} val {v[1]}" for k, v in sizes.items()
            )
        )

    # ---------- markers (TCP thread) ----------
    def on_trial_start(self, idx, ts, label):
        with self.lock:
            self.trials.setdefault(idx, {})["start"] = ts
            if label is not None:
                self.trials[idx]["label"] = label

    def on_trial_vote(self, idx, ts, ok):
        with self.lock:
            t = self.trials.setdefault(idx, {})
            t["vote_ts"], t["unity_ok"] = ts, bool(ok)

    def on_trial_end(self, idx, ts, label):
        with self.lock:
            t = self.trials.setdefault(idx, {})
            t["end"] = ts
            if label is not None:
                t.setdefault("label", label)

    def should_update(self, idx):
        run = self.run
        if not run:
            return False
        if session_plan.should_update(
            run["phase"],
            run["valid"],
            run["update"],
            idx,
            self.cfg["update_interval"],
        ):
            with self.lock:
                self.triggers.append(time.time())
            return True
        return False

    def gates(self):
        upd = (self.run or {}).get("update")
        return {"A": upd == "A", "B": upd == "B"}

    def record_swap(self, swap_time):
        """Record one update trigger.

        swap_time is the time the new weights were swapped in, or None
        when nothing changed.
        """
        with self.lock:
            self.swaps.append(swap_time)
        self.write_trials()

    # ---------- end of run ----------
    def trial_rows(self):
        logs = trial_scoring.snapshot_logs()
        with self.lock:
            trials = {k: dict(v) for k, v in self.trials.items()}
            triggers, swaps = list(self.triggers), list(self.swaps)
        sham = dict(global_value.feedback.sham_targets)
        phase = (self.run or {}).get("phase", "")
        rows = []
        for idx in sorted(trials):
            t = trials[idx]
            label = t.get("label")
            vote_ts = t.get("vote_ts")
            if vote_ts is None and "end" in t:
                vote_ts = t["end"] - config.PREDICTION_LOG_OFFSET_S
            if vote_ts is None or label is None:
                continue
            unity_ok = t.get("unity_ok")
            unity_vote = None
            if unity_ok is not None:
                unity_vote = label if unity_ok else 1 - label
            raw = {
                n: trial_scoring.unity_vote_at(logs[n], vote_ts)
                for n in ("A", "B")
            }
            sent = trial_scoring.sent_vote_at(logs["A"], vote_ts)
            changed = trial_scoring.changed_in_vote_window(logs["A"], vote_ts)
            # stale: an update was triggered before this vote but its new
            # weights were not in use yet
            stale = any(
                tr < vote_ts
                and (
                    i >= len(swaps)
                    or (swaps[i] is not None and swaps[i] > vote_ts)
                )
                for i, tr in enumerate(triggers)
            )
            ok = {n: None if raw[n] is None else int(raw[n] == label)
                  for n in ("A", "B")}
            rows.append({
                "trial": idx,
                "phase": phase,
                "label": label,
                "vote_ts": f"{vote_ts:.3f}",
                "unity_vote": _blank(unity_vote),
                "unity_ok": _blank(None if unity_ok is None
                                   else int(unity_ok)),
                "sent_vote": _blank(sent),
                "raw_vote_A": _blank(raw["A"]),
                "raw_vote_B": _blank(raw["B"]),
                "raw_ok_A": _blank(ok["A"]),
                "raw_ok_B": _blank(ok["B"]),
                "n_changed_in_window": changed,
                "sham_planned_ok": (
                    int(sham[idx][1]) if idx in sham else ""
                ),
                "updates_before_vote": sum(
                    1 for s in swaps if s is not None and s < vote_ts
                ),
                "stale": int(stale),
            })
        return rows

    def write_trials(self, rows=None):
        rows = self.trial_rows() if rows is None else rows
        path = os.path.join(config.getRunDataDir(), "trials.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRIALS_HEADER)
            w.writeheader()
            w.writerows(rows)
        return path

    def lost_note(self):
        """Text for the Unity-connection-lost warning while a run is open.

        A run only counts when Unity returns to the lobby; if Unity stays
        away (Play stopped, crash), the run stays "started" and its phase
        is repeated.
        """
        run = self.run
        if not run:
            return None
        return (
            f"run{run['run']}（{PHASE_ZH[run['phase']]}）還沒結束。"
            "如果 Unity 沒有回到大廳，這個 run 不會計入，下次會重做這個階段"
        )

    def finish_run(self):
        """Close the run when Python is back in the lobby.

        The run now counts (status completed) and gets its summary.
        """
        if not self.run:
            return None
        rows = self.trial_rows()
        self.write_trials(rows)
        n_unity = [r for r in rows if r["unity_vote"] != ""]
        sent_mismatch = sum(
            1
            for r in n_unity
            if r["sent_vote"] != "" and r["sent_vote"] != r["unity_vote"]
        )
        raw_mismatch = sum(
            1
            for r in n_unity
            if r["raw_vote_A"] != "" and r["raw_vote_A"] != r["unity_vote"]
        )
        flip = global_value.feedback.flip_summary()
        checks = {
            "n_trials": len(rows),
            "n_voted": len(n_unity),
            "sent_vote_mismatch": sent_mismatch,
            "raw_vote_mismatch": raw_mismatch,
        }
        info = session_plan.update_run_info(
            config.getRunDataDir(),
            status="completed",
            finished=time.strftime("%Y-%m-%d %H:%M:%S"),
            n_updates=sum(1 for x in self.swaps if x is not None),
            end_checkpoint_A=global_value.A_CHECKPOINT,
            end_checkpoint_B=global_value.B_CHECKPOINT,
            flip_summary=flip,
            checks=checks,
        )
        phase = info.get("phase")
        self.log(
            f"{TAG_INFO} run{info.get('run')} 結束"
            f"（{PHASE_ZH.get(phase, phase)}）：{len(rows)} 個 trial，"
            f"更新 {info['n_updates']} 次"
        )
        if flip:
            ratio = "—"
            if flip["ratio"] is not None:
                ratio = f"{flip['ratio'] * 100:.1f}%"
            target = self.cfg["flip_step"] * 100 // self.cfg["flip_den"]
            self.log(
                f"{TAG_INFO} 改 label：被壓制手判決 {flip['n_suppressed']} 個，"
                f"改了 {flip['n_flipped']} 個（{ratio}，應為 {target}%）"
            )
        if sent_mismatch:
            self.log(
                f"{TAG_WARN} {sent_mismatch} 個 trial 用送出的 0/1 重算的投票"
                "和 Unity 的結果不同（應為 0，可能是時間對齊問題）"
            )
        if info.get("feedback") == "real" and raw_mismatch:
            self.log(
                f"{TAG_WARN} 真實回饋 run：{raw_mismatch} 個 trial 的原始判決"
                "投票和 Unity 結果不同（應為 0）"
            )
        global_value.feedback.set_real()
        with self.lock:
            self.run = None
        return info


def _blank(value):
    """CSV cell: empty for None."""
    return "" if value is None else value


def save_failures(path, failures):
    """Store each model's raw-vote failure flags in the block's .pt file.

    Called after a fixed update; the flags are used to rebuild the replay
    buffer after a Python restart.
    """

    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    for name, f in failures.items():
        data[f"failures_{name}"] = np.asarray(f)
    torch.save(data, path)
