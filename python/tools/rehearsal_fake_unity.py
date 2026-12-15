"""
Full-day rehearsal of the biased-feedback experiment without Unity or EEG.

It starts the real Python system (main_start.py) as a subprocess and plays
the other two parts itself:
  - EEG: an LSL outlet named like the Cygnus stream (32 channels, 500 Hz)
    with a simulated participant: background noise plus 10 Hz alpha on C3
    and C4. During left-hand MI the C4 alpha drops, during right-hand MI
    the C3 alpha drops (event-related desynchronisation), so the models
    can learn. --erd / --noise set how easy that is.
  - Unity: a TCP client that sends the same messages as the lobby, MI_v2
    (BeatSaber) and MI_Task scenes, keeps the last 100 predictions it
    receives and votes with the same weighted rule
    (trial_scoring.unity_vote).
Then it checks every run folder (run_info.json, trials.csv, ab_blocks.csv,
checkpoints, M0 / M1) and prints a report.

Scenario (default): the full daily schedule from the rehearsal config, plus
  - one deliberately wrong scene (task scene when an assisted run is due):
    must be invalid and repeated,
  - Python killed in the first bias run after its first update and
    restarted: the interrupted run must be repeated from M1 (its update
    dropped) and the replay buffer rebuilt from disk,
  - a --redo_last restart after the last standard run: M1 must be
    retrained on the repeated run (old M1 kept as m1_stale_*),
  - a --redo_last restart after the last bias run: the repeated run must
    start from where the previous counted bias run ended.

Usage (from the python folder; ~15-25 min with the default short trials):
  python tools/rehearsal_fake_unity.py --group adaptive --bias left
  python tools/rehearsal_fake_unity.py --group static --bias right --keep
Data goes to a temporary folder (BCI_REALTIME_DIR) unless --out is given;
the real real_time_data folder is not touched.
"""

import argparse
import csv
import json
import os
import queue
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

PY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PY_DIR)

STREAM = "Cygnus-329018-RawEEG"
FS = 500
# CSV / channel_index numbering (Fp1 = 2 ... C3 = 17, Cz = 18, C4 = 19)
C3_COL, C4_COL = 17, 19


# ---------------- simulated participant (LSL) ----------------
class Participant(threading.Thread):
    def __init__(self, seed=0, alpha=8.0, erd=0.6, noise=3.0):
        super().__init__(daemon=True)
        from pylsl import StreamInfo, StreamOutlet

        info = StreamInfo(STREAM, "EEG", 32, FS, "float32", "rehearsal-cygnus")
        self.outlet = StreamOutlet(info, chunk_size=10)
        self.rng = np.random.RandomState(seed)
        self.alpha, self.erd, self.noise = alpha, erd, noise
        self.mi = None  # (label, until) during MI
        self.stop = threading.Event()
        self.lock = threading.Lock()

    def imagine(self, label, seconds):
        with self.lock:
            self.mi = (label, time.time() + seconds)

    def run(self):
        from pylsl import local_clock

        n, t0 = 0, local_clock()
        phase = self.rng.rand(32) * 6.28
        while not self.stop.is_set():
            due = int((local_clock() - t0) * FS)
            if due - n < 10:
                time.sleep(0.004)
                continue
            k = due - n
            t = (n + np.arange(k)) / FS
            x = self.rng.randn(k, 32) * self.noise
            with self.lock:
                mi = self.mi if self.mi and time.time() < self.mi[1] else None
            amp = {C3_COL: self.alpha, C4_COL: self.alpha}
            if mi is not None:
                # left MI (1) -> C4 desynchronises, right MI (0) -> C3
                amp[C4_COL if mi[0] == 1 else C3_COL] *= 1 - self.erd
            for col, a in amp.items():
                x[:, col - 2] += a * np.sin(
                    2 * np.pi * 10 * t + phase[col - 2]
                )
            self.outlet.push_chunk(
                x.astype(np.float32).tolist(), local_clock()
            )
            n = due


# ---------------- fake Unity (TCP) ----------------
class FakeUnity:
    def __init__(self, port, log):
        self.port, self.log = port, log
        self.history = []
        self.lock = threading.Lock()
        self.sock = None
        self.n_received = 0

    def connect(self, timeout=120):
        end = time.time() + timeout
        while time.time() < end:
            try:
                self.sock = socket.create_connection(
                    ("127.0.0.1", self.port), timeout=2
                )
                self.sock.settimeout(None)
                threading.Thread(target=self._recv, daemon=True).start()
                self.send("send_python_tcp_model_str")
                return
            except OSError:
                time.sleep(1)
        raise RuntimeError("could not connect to Python")

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass

    def _recv(self):
        while True:
            try:
                data = self.sock.recv(4096)
            except OSError:
                return
            if not data:
                return
            msg = data.decode("utf-8", "ignore")
            # predictions; Unity drops glued ones ("01"), so do the same
            if re.fullmatch(r"[01]+", msg):
                if len(msg) == 1:
                    with self.lock:
                        self.history.append(int(msg))
                        self.history = self.history[-100:]
                        self.n_received += 1

    def send(self, msg):
        self.sock.sendall(msg.encode("utf-8"))
        time.sleep(0.06)  # Unity sends one message per write; keep them apart

    def vote_left(self):
        from main.Utils.trial_scoring import unity_vote

        with self.lock:
            h = list(self.history)
        v = unity_vote(h)
        return v == 1 if v is not None else True


def now():
    return f"{time.time():.3f}"


def task_order(n_trials, rng, max_run=3):
    while True:
        order = [0, 1] * (n_trials // 2)
        rng.shuffle(order)
        run = best = 1
        for i in range(1, len(order)):
            run = run + 1 if order[i] == order[i - 1] else 1
            best = max(best, run)
        if best <= max_run:
            return order


def play_task_run(unity, person, n_trials, rng, t, stop_after=None):
    unity.send("Task")
    time.sleep(1.5)
    order = task_order(n_trials, rng)
    unity.send("TASK_ORDER: seed=0 " + ",".join(map(str, order)))
    time.sleep(t["start"])
    for i, label in enumerate(order):
        if stop_after is not None and i >= stop_after:
            return False
        unity.send(f"Trial {i} CUE: {now()} LABEL: {label}")
        time.sleep(t["cue"])
        unity.send(f"Trial {i} START: {now()} LABEL: {label} MODE: Task")
        person.imagine(label, t["mi"])
        time.sleep(t["mi"])
        left = unity.vote_left()
        ok = left == (label == 1)
        unity.send(f"Trial {i} {'CUT' if ok else 'WRONG_CUT'}: {now()}")
        unity.send(f"Trial {i} RESULT: {now()} OK: {int(ok)}")
        time.sleep(t["result"])
        unity.send(f"Trial {i} END: {now()} LABEL: {label}")
        time.sleep(rng.uniform(t["rest"], t["rest"] * 1.5))
    time.sleep(1.0)
    unity.send("Lobby")
    return True


def play_beatsaber_run(unity, person, n_trials, rng, t):
    """Play MI_v2 with the Calibration song.

    Song name, MI stage, then per trial START (MODE: Static), the vote
    ~3.5 s later and END 0.7 s after the vote.
    """
    unity.send("Calibration")
    time.sleep(1.0)
    unity.send("MI")
    time.sleep(t["start"])
    order = task_order(n_trials, rng)
    for i, label in enumerate(order):
        unity.send(f"Trial {i} START: {now()} LABEL: {label} MODE: Static")
        person.imagine(label, t["mi"])
        time.sleep(t["mi"])
        left = unity.vote_left()
        ok = left == (label == 1)
        unity.send(f"Trial {i} {'CUT' if ok else 'WRONG_CUT'}: {now()}")
        time.sleep(0.7)
        unity.send(f"Trial {i} END: {now()} LABEL: {label}")
        time.sleep(t["rest"])
    time.sleep(1.0)
    unity.send("Lobby")
    return True


# ---------------- Python subprocess ----------------
class PythonProcess:
    def __init__(self, args, env, log_path):
        self.lines = queue.Queue()
        self.all = []
        self.log = open(log_path, "a", encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "main_start.py", *args],
            cwd=PY_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.proc.stdout:
            self.log.write(line)
            self.log.flush()
            self.all.append(line)
            self.lines.put(line)

    def wait_for(self, pattern, timeout):
        end = time.time() + timeout
        rx = re.compile(pattern)
        while time.time() < end:
            try:
                line = self.lines.get(timeout=0.5)
            except queue.Empty:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"Python exited ({self.proc.returncode}) "
                        f"while waiting for {pattern!r}"
                    )
                continue
            if rx.search(line):
                return line
        raise TimeoutError(f"timeout waiting for {pattern!r}")

    def kill(self):
        self.proc.kill()
        self.proc.wait()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# ---------------- checks ----------------
def mean_of(values):
    """Mean of the non-empty 0/1 cells, nan when there are none."""
    cells = [int(v) for v in values if v != ""]
    return sum(cells) / len(cells) if cells else float("nan")


def read_csv(path):

    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def same_path(a, b):
    return bool(a and b) and os.path.normcase(
        os.path.abspath(a)
    ) == os.path.normcase(os.path.abspath(b))


def check_model_chain(session_dir, group):
    """Problems with the checkpoints the counted runs started / ended at.

    Bias runs: the updated model starts at M1, then where the previous
    counted bias run ended (redone / crashed runs leave no trace); the
    frozen one is M1. Washout: both M1.
    """
    from main.Utils import session_plan as sp

    problems = []
    m1 = os.path.join(session_dir, "models", "m1.pth")
    upd = "A" if group == "adaptive" else "B"
    frozen = "B" if upd == "A" else "A"
    start = m1
    for n, _, info in sp.runs_of_phase(session_dir, "bias"):
        if not same_path(info.get(f"checkpoint_{upd}"), start):
            problems.append(
                f"run{n}: bias run started {upd} at "
                f"{info.get(f'checkpoint_{upd}')}, expected {start}"
            )
        if not same_path(info.get(f"checkpoint_{frozen}"), m1):
            problems.append(f"run{n}: frozen {frozen} is not M1")
        start = info.get(f"end_checkpoint_{upd}")
    for n, _, info in sp.runs_of_phase(session_dir, "washout"):
        if not all(same_path(info.get(f"checkpoint_{x}"), m1) for x in "AB"):
            problems.append(f"run{n}: washout run does not use M1")
    return problems


def report(
    session_dir,
    group,
    bias,
    n_trials,
    interval,
    runs_cfg,
    events,
    include_assisted=False,
):
    from main.Utils import session_plan as sp

    problems, lines = [], []
    sup = 0 if bias == "left" else 1
    runs = sp.list_runs(session_dir)
    for n, d, info in runs:
        if not info:
            lines.append(f"run{n}: (lobby only)")
            continue
        rows = read_csv(os.path.join(d, "trials.csv"))
        blocks = read_csv(os.path.join(d, "ab_blocks.csv"))
        flip = info.get("flip_summary") or {}
        checks = info.get("checks") or {}
        per_hand = {
            hand: mean_of(r["unity_ok"] for r in rows
                          if int(r["label"]) == hand)
            for hand in (0, 1)
        }
        flip_txt = ""
        if flip:
            flip_txt = (
                f"flip={flip.get('n_flipped')}/{flip.get('n_suppressed')}"
            )
        ckpt_a = os.path.basename(info.get("checkpoint_A", ""))
        ckpt_b = os.path.basename(info.get("checkpoint_B", ""))
        lines.append(
            f"run{n}: {info.get('phase'):8s} scene={info.get('scene'):9s} "
            f"valid={str(info.get('valid')):5s} "
            f"status={info.get('status'):9s} "
            f"redo={bool(info.get('redo'))!s:5s} trials={len(rows):2d} "
            f"updates={info.get('n_updates', 0)} "
            f"unity_ok R/L={per_hand[0]:.2f}/{per_hand[1]:.2f} "
            f"rawA={mean_of(r['raw_ok_A'] for r in rows):.2f} "
            f"rawB={mean_of(r['raw_ok_B'] for r in rows):.2f} {flip_txt}"
            f" mismatch sent/raw={checks.get('sent_vote_mismatch')}"
            f"/{checks.get('raw_vote_mismatch')}  A={ckpt_a} B={ckpt_b}"
        )
        if info.get("status") != "completed":
            continue
        phase = info.get("phase")
        if checks.get("sent_vote_mismatch"):
            problems.append(
                f"run{n}: {checks['sent_vote_mismatch']} trials where the "
                "vote on the sent values != Unity result"
            )
        if (
            info.get("valid")
            and info.get("feedback") == "real"
            and checks.get("raw_vote_mismatch")
        ):
            problems.append(
                f"run{n}: real-feedback run with "
                f"{checks['raw_vote_mismatch']} raw/Unity mismatches"
            )
        if info.get("valid") and phase == "bias":
            want = n_trials // interval
            if info.get("n_updates") != want or len(blocks) != want:
                problems.append(
                    f"run{n}: {info.get('n_updates')} updates / "
                    f"{len(blocks)} blocks, expected {want}"
                )
            if flip.get("suppressed") != sup:
                problems.append(
                    f"run{n}: suppressed hand {flip.get('suppressed')} "
                    f"!= {sup}"
                )
            n_sup = flip.get("n_suppressed")
            if n_sup and flip.get("n_flipped") != (3 * n_sup) // 10:
                problems.append(
                    f"run{n}: flipped {flip.get('n_flipped')} of {n_sup} "
                    "(not exactly 3/10)"
                )
            upd = "A" if group == "adaptive" else "B"
            if any(r["ft_" + upd] != "1" for r in blocks) or any(
                r["ft_" + ("B" if upd == "A" else "A")] != "0" for r in blocks
            ):
                problems.append(
                    f"run{n}: wrong model updated (ab_blocks ft_A/ft_B)"
                )
            if any(r["trigger"] != "fixed" for r in blocks):
                problems.append(f"run{n}: ab_blocks trigger not 'fixed'")
        if info.get("valid") and phase == "assisted":
            if any(
                r["sham_planned_ok"] == ""
                or r["unity_ok"] != r["sham_planned_ok"]
                for r in rows
            ):
                problems.append(f"run{n}: sham outcome differs from the plan")
        if (
            info.get("valid")
            and phase in ("assisted", "standard", "washout")
            and info.get("n_updates")
        ):
            problems.append(f"run{n}: {phase} run must not update")
    for name in ("m0", "m1"):
        meta = os.path.join(session_dir, "models", f"{name}.json")
        if not os.path.exists(meta):
            problems.append(f"{name}.json missing")
            continue
        m = json.load(open(meta, encoding="utf-8"))
        trained = [u["run"] for u in m["data_runs"]]
        counted = sp.model_runs(session_dir, name, include_assisted)
        if trained != counted:
            problems.append(
                f"{name.upper()} trained on runs {trained}, "
                f"counted runs are {counted}"
            )
        va = m.get("val_after") or {}
        lines.append(
            f"{name.upper()}: "
            f"start={os.path.basename(m['start_checkpoint'])} "
            f"trials={m['n_trials']} "
            f"runs={[u['run'] for u in m['data_runs']]} "
            f"val acc {va.get('acc')} (L {va.get('acc_left')} / "
            f"R {va.get('acc_right')}) {m['seconds']}s "
            f"best epoch {m['best_epoch']}"
        )
    problems += check_model_chain(session_dir, group)
    stale = [
        f
        for f in os.listdir(os.path.join(session_dir, "models"))
        if f.startswith("m1_stale_") and f.endswith(".pth")
    ]
    if any("standard" in e and "--redo_last" in e for e in events):
        if not stale:
            problems.append("M1 was not retrained after the standard redo")
        lines.append(f"stale models kept: {sorted(stale)}")
    done = sp.completed_runs(session_dir)
    phases = [i["phase"] for _, _, i in done]
    expect = [p for p in sp.PHASES for _ in range(runs_cfg[p])]
    if phases != expect:
        problems.append(f"counted phases {phases} != schedule {expect}")
    for e in events:
        lines.append("event: " + e)
    return lines, problems


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--group", choices=["adaptive", "static"], default="adaptive"
    )
    p.add_argument("--bias", choices=["left", "right"], default="left")
    p.add_argument(
        "--trials",
        type=int,
        default=16,
        help="trials per run (even, multiple of the update interval)",
    )
    p.add_argument("--runs", default="assisted=2,standard=2,bias=2,washout=1")
    p.add_argument("--mi", type=float, default=4.0)
    p.add_argument("--cue", type=float, default=0.5)
    p.add_argument("--result", type=float, default=0.5)
    p.add_argument("--rest", type=float, default=0.8)
    p.add_argument("--port", type=int, default=50017)
    p.add_argument(
        "--erd",
        type=float,
        default=0.6,
        help="alpha drop during MI (0..1); smaller = harder participant",
    )
    p.add_argument("--noise", type=float, default=3.0, help="noise SD")
    p.add_argument(
        "--out", default=None, help="data folder (default: a new temp folder)"
    )
    p.add_argument(
        "--keep", action="store_true", help="keep the temp data folder"
    )
    p.add_argument(
        "--no_faults",
        action="store_true",
        help="skip the wrong-scene / crash / redo_last steps",
    )
    a = p.parse_args()

    runs_cfg = {
        k: int(v) for k, v in (kv.split("=") for kv in a.runs.split(","))
    }
    out = a.out or tempfile.mkdtemp(prefix="bci_rehearsal_")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(PY_DIR, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["tcp_network"]["port"] = a.port
    cfg["experiment"]["runs"] = runs_cfg
    cfg["eeg_settings"]["is_simulated_eeg"] = False
    cfg_path = os.path.join(out, "config_rehearsal.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    env = dict(
        os.environ,
        BCI_CONFIG=cfg_path,
        BCI_REALTIME_DIR=out,
        PYTHONIOENCODING="utf-8",
    )
    interval = cfg["experiment"]["update_interval"]
    t = {
        "start": 1.0,
        "cue": a.cue,
        "mi": a.mi,
        "result": a.result,
        "rest": a.rest,
    }
    rng = random.Random(1)
    log_path = os.path.join(out, "python_stdout.txt")
    print(f"data folder: {out}\nPython output: {log_path}")

    person = Participant(erd=a.erd, noise=a.noise)
    person.start()
    events = []
    base_args = [
        "--subject",
        "90",
        "--session",
        "1",
        "--group",
        a.group,
        "--bias",
        a.bias,
    ]
    session_dir = os.path.join(out, "sub90", "ses1")
    from main.Utils import session_plan as sp

    plan = sp.SessionPlan(runs_cfg)

    def start_python(extra=()):
        py = PythonProcess(base_args + list(extra), env, log_path)
        py.wait_for("歡迎來到遊戲大廳", 900)
        unity = FakeUnity(a.port, print)
        unity.connect()
        time.sleep(2)
        return py, unity

    py, unity = start_python()
    wrong_done = crash_done = a.no_faults
    redo_left = set() if a.no_faults else {"standard", "bias"}
    try:
        while True:
            done = len(sp.completed_runs(session_dir))
            phase, k, n = plan.phase_at(done)
            if phase == "extra":
                break
            scene = sp.SCENE_OF[phase]
            if not wrong_done and phase == "assisted" and k == 1:
                wrong_done = True
                events.append(
                    "wrong scene: played the task scene when assisted run 1 "
                    "was due"
                )
                print("== wrong scene on purpose")
                play_task_run(unity, person, 4, rng, t)
            elif not crash_done and phase == "bias" and k == 1:
                crash_done = True
                stop = min(interval + 2, a.trials - 1)
                print(f"== bias run 1: kill Python after {stop} trials")
                events.append(
                    f"Python killed after {stop} trials (1 update) of bias "
                    "run 1, restarted"
                )
                play_task_run(unity, person, a.trials, rng, t, stop_after=stop)
                py.wait_for("校正微調完成", 600)  # the update was saved
                py.kill()
                unity.close()
                py, unity = start_python()
                continue
            else:
                print(f"== run: {phase} {k}/{n} ({scene})")
                if scene == "task":
                    play_task_run(unity, person, a.trials, rng, t)
                else:
                    play_beatsaber_run(unity, person, a.trials, rng, t)
            # back in the lobby (M0 / M1 trained if due)
            py.wait_for("歡迎來到遊戲大廳", 900)
            time.sleep(2)
            if phase in redo_left and k == n:
                redo_left.discard(phase)
                print(f"== restart with --redo_last and redo the {phase} run")
                events.append(
                    f"restart with --redo_last after the last {phase} run, "
                    f"{phase} repeated"
                )
                py.stop()
                unity.close()
                py, unity = start_python(["--redo_last"])
        print(f"predictions received by fake Unity: {unity.n_received}")
    finally:
        py.stop()
        unity.close()
        person.stop.set()

    lines, problems = report(
        session_dir,
        a.group,
        a.bias,
        a.trials,
        interval,
        runs_cfg,
        events,
        include_assisted=cfg["experiment"]["m1_include_assisted"],
    )
    print("\n".join(lines))
    with open(log_path, encoding="utf-8") as f:
        tracebacks = [line for line in f if "Traceback" in line]
    if tracebacks:
        problems.append(f"{len(tracebacks)} Python tracebacks in {log_path}")
    if problems:
        print("\nPROBLEMS:")
        print("\n".join(" - " + x for x in problems))
    else:
        print("\nALL CHECKS PASSED")
    if not a.keep and not a.out and not problems:
        shutil.rmtree(out, ignore_errors=True)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
