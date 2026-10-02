"""
Phase 2：部署模型 vs 隨機起點，在「真實專案流程」下的線上校正模擬
================================================================

問題：陌生人使用 Calibration 歌曲時，從跨受試者預訓練模型開始，會不會比現在從隨機權重開始更好？

模擬的流程逐條對應線上系統與 Unity 的程式碼：

  每個 trial (group 有 5 個 note，只有最後一個 note 由腦波控制)
    - 模型的決定：最後一刀時，Unity 對最近 100 個預測做加權投票 (AutoSaber.cs，權重由舊到新 1→5)。
      這裡用 trial 結尾前 1 秒內、每 20 ms 一個 500 點視窗的預測來重現 (--decision_end_s 可調)。
    - Sham (Calibration.cs)：base_score 起始 65，答對 +1、答錯 −3；低於 65 時 Unity 會往預測佇列塞入正確答案，
      該 trial 顯示為答對。sham 只影響「受試者看到的結果」，模型真正的決定另外記錄。
    - failures：受試者看到答錯 (cut 數 < group_note_num) → 這個 trial 在校正時權重 ×2 (data_process_np.py)。
  每 4 個 trial (TimeLogger.cs，trial_train_interval)
    - 只有在這 4 個 trial 內出現新的答錯、且本 run 累積命中率 < 0.75 時，才送出 calibration 指令。
    - Python 把「上次存檔之後」的所有 trial 存成 .pt 並校正 (game_state.py 的 pointer 機制)，
      所以沒觸發的區塊會累積到下一次校正。
    - run 結束時還沒存的 trial 會被丟掉 (新 run 重設 pointer)。
    - 校正本身：prepare_calibration_dataset + OnlineCalibrationTrainer.online_train，
      超參數讀 config.json 的 online_adaptation，每次校正前固定 seed (EEGFineTunePipeline.run_calibration)。
  Session
    - s1 run1..7 依序進行，模型與 replay buffer 跨 run 延續。
    - s2 (隔天，重新啟動程式)：從 s1 最後的模型繼續，replay buffer 清空，同樣每 4 個 trial 校正。

起點：
  pretrained : fullcov_p20 中「沒看過這位受試者」的 fold 模型 (部署模型 fold1 就是其中之一)
  random     : 隨機初始化 SCCNet，seed 42 (與 generate_random_models 的 c_000 起點相同方式)
  static     : pretrained 起點但永不校正 (對照組，不畫在主圖)
  seen       : positive control — 從「有看過」這位受試者的 fold 模型開始 (訓練資料含他的 s1、s2)，
               用來檢查校正流程是否會抹掉起點的優勢
  own        : positive control — 只用該受試者自己 s1 訓練的模型 (--own_models)，建議搭配 --sessions s2
  ownstatic  : own 起點但永不校正

回報：模型「真正的」最後一刀決定正確率 (不含 sham 輔助)，另外記錄受試者看到的命中率、
      校正觸發次數與 sham 輔助次數。

用法：
  python python/else/pretraining/phase2_calibration_sim.py
  python python/else/pretraining/phase2_calibration_sim.py --decision_end_s 3.0 --tag decision3s
"""
import os
import sys
import json
import glob
import time
import random
import argparse
from datetime import datetime

import numpy as np
import torch

_script_dir = os.path.dirname(os.path.abspath(__file__))
_python_dir = os.path.dirname(os.path.dirname(_script_dir))
if _python_dir not in sys.path:
    sys.path.insert(0, _python_dir)

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import main.Utils.config as config
import main.Utils.global_value as global_value
from main.EEG.models import SCCNet
from main.EEG.MI_train import OnlineCalibrationTrainer
from main.EEG.EEG_Train import prepare_calibration_dataset

RESULT_DIR = os.path.join(_python_dir, "Aden", "pretrained_result")
DEFAULT_FOLD_DIR = os.path.join(RESULT_DIR, "experiments", "fullcov_p20")
DEFAULT_DATA_DIR = os.path.join(_python_dir, "Aden", "data_np", "DATA_Cygnus")
DEFAULT_OUT_DIR = os.path.join(RESULT_DIR, "experiments", "phase2_calibration")

NO_CALIB = ("static", "ownstatic")   # 不做線上校正的起點
SEG = 500               # 模型輸入長度 (samples)
FS = 500                # 取樣率
BASE_SCORE_START = 65   # Calibration.cs
SHAM_BELOW = 65
GATE_SCORE = 0.75       # TimeLogger.cs


def parse_args():
    p = argparse.ArgumentParser(description="Phase 2：部署模型 vs 隨機起點的真實流程校正模擬")
    p.add_argument("--fold_dir", default=DEFAULT_FOLD_DIR)
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--mi_name", default="mi_22.pt")
    p.add_argument("--subjects", default=None, help="逗號分隔；預設為 fold 模型涵蓋的全部受試者")
    p.add_argument("--seeds", default="42", help="逗號分隔；每個 seed 各跑一次 (隨機起點的初始權重 + 校正時的 shuffle)")
    p.add_argument("--decision", choices=["trial_mode", "last_cut"], default="trial_mode",
                   help="trial_mode = 整個 trial 16 個視窗的多數決 (前人做法，平手判 0)；"
                        "last_cut = 最後一刀前 1 秒的 Unity 加權投票")
    p.add_argument("--gate", choices=["previous", "live"], default="previous",
                   help="previous = 近 4 trial 正確率 < 0.75 且本 run 正確率 < 0.75，只用這 4 個 trial 校正，"
                        "沒觸發的區塊直接丟掉 (前人做法)；live = 新的答錯且本 run 命中率 < 0.75，未觸發的區塊累積到下一次")
    p.add_argument("--no_ab_rule", action="store_true",
                   help="關掉 A/B 條件 (預設開啟：condition A 只在 run 1-3 校正，B 全部 run 都校正；條件讀 metrics_summary.csv)")
    p.add_argument("--skipped_run", type=int, default=3,
                   help="只有 6 個 run 的 session，缺的是第幾個真實 run (用於 A/B 規則與作圖位置)")
    p.add_argument("--arms", default="pretrained,random,static")
    p.add_argument("--sessions", default="s1,s2", help="依序進行的 session；第二個之後視為隔天 (清空 replay buffer)")
    p.add_argument("--decision_end_s", type=float, default=3.6,
                   help="最後一刀在錄下的 trial 中的時間點 (秒)；預設 3.6 = raw log 中第 5 刀距 START 的中位數 "
                        "(受試者 35、38，476 個 trial)；用它之前 --decision_span_s 秒的預測投票")
    p.add_argument("--decision_span_s", type=float, default=1.0, help="對應 Unity 最近 100 個預測 (約 1 秒)")
    p.add_argument("--decision_step", type=int, default=10, help="預測間隔 (samples)，10 = 20 ms")
    p.add_argument("--own_models", default=None,
                   help="positive control：subject=path,...；該受試者只用自己 s1 訓練的模型 (arms own / ownstatic)")
    p.add_argument("--no_sham", action="store_true", help="關掉 sham (預設依 Calibration.cs 開啟)")
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--tag", default="real")
    return p.parse_args()


def load_folds(fold_dir):
    """回傳 (held, seen)：
    held[subject] = 唯一一個「沒看過」該受試者的 fold；
    seen[subject] = 下一個 fold (有用該受試者的 s1、s2 訓練過)，作為 positive control。"""
    folds = []
    for path in sorted(glob.glob(os.path.join(fold_dir, "fold*.pth"))):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        meta = ck["pretrain_meta"]
        folds.append((os.path.basename(path), meta["model_kwargs"], ck["model_state_dict"],
                      {str(s) for s in meta["val_subjects"]}))
    held, seen = {}, {}
    for i, (name, kw, st, val) in enumerate(folds):
        for s in val:
            assert s not in held, f"subject {s} held out by two folds"
            held[s] = (name, kw, st)
            nxt = folds[(i + 1) % len(folds)]
            assert s not in nxt[3]
            seen[s] = nxt[:3]
    return held, seen


def load_runs(data_dir, subject, session, mi_name):
    runs = []
    for d in sorted(glob.glob(os.path.join(data_dir, subject, session, "run*")),
                    key=lambda p: int(os.path.basename(p)[3:])):
        f = os.path.join(d, mi_name)
        if os.path.exists(f):
            data = torch.load(f, map_location="cpu", weights_only=False)
            runs.append((os.path.basename(d), np.asarray(data["x_data"]), np.asarray(data["y_data"]).astype(int)))
    return runs


def dumps_readable(obj, indent=2, level=0):
    """JSON 每個欄位一行；只含數字/字串/布林的 list 保持在同一行 (例如 40 個 trial 結果)。"""
    pad, inner = " " * (indent * level), " " * (indent * (level + 1))
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{inner}{json.dumps(str(k), ensure_ascii=False)}: {dumps_readable(v, indent, level + 1)}"
                 for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(obj, (list, tuple)):
        if all(not isinstance(v, (dict, list, tuple)) for v in obj):
            return json.dumps(list(obj), ensure_ascii=False)
        return "[\n" + ",\n".join(inner + dumps_readable(v, indent, level + 1) for v in obj) + "\n" + pad + "]"
    return json.dumps(obj, ensure_ascii=False)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Decider:
    """重現 AutoSaber 的最後一刀：對 trial 結尾前 span 秒內的預測做 Unity 的線性加權投票。"""

    def __init__(self, n_samples, end_s, span_s, step):
        end = min(int(round(end_s * FS)), n_samples)
        start = max(SEG, end - int(round(span_s * FS)) + step)
        self.ends = list(range(start, end + 1, step))          # 每個預測視窗的結尾 (sample)
        n = len(self.ends)
        tt = np.arange(n) / max(n - 1, 1)
        self.w = 1.0 + (5.0 - 1.0) * tt                        # Mathf.Lerp(1, 5, tt)
        self.w_round = np.round(self.w)                        # count1 += Mathf.RoundToInt(weight)
        self.total = self.w.sum()

    @torch.no_grad()
    def decide(self, model, x_trial, device):
        """x_trial: (channel, sample)。回傳 Unity 會揮哪一隻手 (1 = left, 0 = right)。"""
        segs = np.stack([x_trial[:, e - SEG:e] for e in self.ends])            # (n, C, 500)
        ds = prepare_calibration_dataset([segs], [np.zeros(len(segs), int)], [np.zeros(len(segs))])
        model.eval()
        pred = model(ds.tensors[0].to(device).float().squeeze(1)).argmax(1).cpu().numpy()
        count1 = float(self.w_round[pred == 1].sum())
        return 1 if count1 >= self.total / 2.0 else 0


def trial_mode_decision(model, x_trial, device):
    """前人做法：整個 trial 切成 16 個 500 點視窗 (stride 100)，逐視窗預測後取眾數；平手時取較小的類別 (scipy mode)。"""
    ds = prepare_calibration_dataset([x_trial[None]], [np.zeros(1, int)], [np.zeros(1)])
    model.eval()
    with torch.no_grad():
        pred = model(ds.tensors[0].to(device).float().squeeze(1)).argmax(1).cpu().numpy()
    n1 = int((pred == 1).sum())
    return 1 if n1 > len(pred) - n1 else 0


def real_run_numbers(n_runs, skipped):
    """processed 資料夾是 run1..runN 連號；只有 6 個 run 時把缺的真實 run 補回編號。"""
    if n_runs >= 7:
        return list(range(1, n_runs + 1))
    return [r for r in range(1, 8) if r != skipped][:n_runs]


def run_subject(arm, subject, fold, sessions, args, device, seed, conditions):
    fold_name, model_kwargs, state = fold
    seed_all(seed)   # random 起點的初始權重
    trainer = OnlineCalibrationTrainer(
        model_class=SCCNet, model_kwargs=model_kwargs,
        batch_size=config.adaption_batch_size, num_epochs=config.adaption_epochs,
        lr=config.adaption_learning_rate, device=device, ft=True)
    if arm in ("pretrained", "static", "seen", "own", "ownstatic"):
        trainer.model.load_state_dict(state)

    out = []
    for si, (sess, runs) in enumerate(sessions):
        # 每個 session 是一次新的程式啟動：replay buffer 清空，模型沿用
        global_value.replay_buffer = {0: [], 1: []}
        global_value.replay_buffer_val = {0: [], 1: []}
        cond = conditions.get((subject, sess), "B")
        real_nums = real_run_numbers(len(runs), args.skipped_run)
        for (run_name, x, y), real_run in zip(runs, real_nums):
            # A/B 規則：condition A 只有真實 run 1-3 會校正，B 每個 run 都校正
            adaptive = (arm not in NO_CALIB) and (args.no_ab_rule or cond == "B" or real_run <= 3)
            decider = Decider(x.shape[2], args.decision_end_s, args.decision_span_s, args.decision_step)
            run_correct = 0
            block = []                            # previous gate：只保留最近 4 個 trial
            correct_hit = wrong_hit = 0          # AutoSaber 計數，每個 run (場景) 重來
            base_score, sham = BASE_SCORE_START, False
            pre_wrong, counter = 0, config.trial_train_interval
            pending = []                          # 上次存檔後累積的 trial (index, 是否失敗)
            trials, n_calib, n_sham = [], 0, 0
            for t in range(len(y)):
                if args.decision == "trial_mode":
                    decision = trial_mode_decision(trainer.model, x[t], device)
                else:
                    decision = decider.decide(trainer.model, x[t], device)
                true_ok = bool(decision == y[t])
                assisted = sham and not args.no_sham and not true_ok
                shown_ok = true_ok or (sham and not args.no_sham)
                n_sham += int(assisted)
                trials.append(dict(true=true_ok, shown=shown_ok, sham=bool(sham and not args.no_sham)))

                if shown_ok:
                    correct_hit += 1
                    base_score += 1
                else:
                    wrong_hit += 1
                    base_score -= 3
                sham = base_score < SHAM_BELOW
                pending.append((t, not shown_ok))
                run_correct += int(true_ok)
                block.append((t, true_ok))

                if args.gate == "previous":
                    if (t + 1) % config.trial_train_interval == 0:
                        recent_acc = np.mean([ok for _, ok in block])
                        run_acc = run_correct / (t + 1)
                        if adaptive and recent_acc < GATE_SCORE and run_acc < GATE_SCORE:
                            idx = [i for i, _ in block]
                            fail = np.array([not ok for _, ok in block], dtype=bool)
                            ds = prepare_calibration_dataset([x[idx]], [y[idx]], [fail])
                            seed_all(seed)
                            trainer.online_train(ds)
                            n_calib += 1
                        block = []                # 不論有沒有校正，這 4 個 trial 都清掉
                    continue

                counter -= 1
                if counter <= 0 and adaptive:
                    counter = config.trial_train_interval
                    score = correct_hit / (correct_hit + wrong_hit) if (correct_hit + wrong_hit) else 0.0
                    if wrong_hit != pre_wrong and score < GATE_SCORE:
                        idx = [i for i, _ in pending]
                        fail = np.array([f for _, f in pending], dtype=bool)
                        ds = prepare_calibration_dataset([x[idx]], [y[idx]], [fail])
                        seed_all(seed)   # EEGFineTunePipeline.run_calibration 每次都固定 seed
                        trainer.online_train(ds)
                        n_calib += 1
                        pending = []
                    pre_wrong = wrong_hit
                elif counter <= 0:
                    counter = config.trial_train_interval
            # run 結束：未存檔的 pending trial 被丟棄 (下一個 run 重設 pointer)
            out.append(dict(session=sess, run=run_name, real_run=real_run, condition=cond, adaptive=adaptive,
                            n_trials=len(y),
                            true_acc=float(np.mean([tr["true"] for tr in trials])),
                            shown_acc=float(np.mean([tr["shown"] for tr in trials])),
                            n_calibrations=n_calib, n_sham_assisted=n_sham,
                            trials=[int(tr["true"]) for tr in trials]))
    return dict(arm=arm, subject=subject, seed=seed, fold=fold_name, runs=out)


def main():
    args = parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    work_dir = os.path.join(args.out_dir, f".work_{args.tag}")
    os.makedirs(work_dir, exist_ok=True)
    config.EEG_CHECKPOINT_TMP_BASE_FILE = work_dir + os.sep   # 不寫進線上系統的 checkpoints/

    folds, seen_folds = load_folds(args.fold_dir)
    own = {}
    for item in (args.own_models.split(",") if args.own_models else []):
        sid, path = item.split("=")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        own[sid] = (os.path.basename(path), ck["pretrain_meta"]["model_kwargs"], ck["model_state_dict"])
    subjects = args.subjects.split(",") if args.subjects else sorted(folds, key=int)
    unknown = [s for s in subjects if s not in folds]
    if unknown:
        raise SystemExit(f"❌ 這些受試者沒有對應的 held-out fold 模型: {unknown}")
    arms = args.arms.split(",")
    sess_names = args.sessions.split(",")
    seeds = [int(v) for v in args.seeds.split(",")]
    conditions = {}
    import csv
    for row in csv.DictReader(open(os.path.join(_python_dir, "metrics_summary.csv"))):
        conditions[(row["subject_id"], row["session"])] = row["condition"]

    print("=" * 78)
    print("Phase 2 calibration simulation (real project flow)")
    print(f"  subjects : {len(subjects)} {subjects}")
    print(f"  arms     : {arms}   seeds {seeds}   sessions {sess_names}")
    print(f"  decision : {args.decision}")
    print(f"  gate     : {args.gate}   A/B rule: {'off' if args.no_ab_rule else 'on (A: runs 1-3 calibrate)'}"
          f"   6-run sessions skip real run {args.skipped_run}")
    print(f"  sham     : {'off' if args.no_sham else f'on (base {BASE_SCORE_START}, +1 / -3, sham below {SHAM_BELOW})'}")
    print(f"  online_adaptation: batch {config.adaption_batch_size}, lr {config.adaption_learning_rate} (×2 inside), "
          f"epochs {config.adaption_epochs}, use_val {config.adaption_use_val}, buffer {config.REPLAY_BUFFER_LIMIT}/class")
    print("=" * 78, flush=True)

    results, t0 = [], time.perf_counter()
    for s in subjects:
        sessions = [(sn, load_runs(args.data_dir, s, sn, args.mi_name)) for sn in sess_names]
        for arm in arms:
          for seed in (seeds if arm not in NO_CALIB else seeds[:1]):
            start = seen_folds[s] if arm == "seen" else own[s] if arm in ("own", "ownstatic") else folds[s]
            r = run_subject(arm, s, start, sessions, args, device, seed, conditions)
            results.append(r)
            txt = " | ".join(" ".join(f"{u['true_acc'] * 100:3.0f}" for u in r["runs"] if u["session"] == sn)
                             for sn in sess_names)
            nc = sum(u["n_calibrations"] for u in r["runs"])
            print(f"[{(time.perf_counter() - t0) / 60:5.1f} min] subj {s:>3} {arm:<10} seed {seed} {txt}   calib {nc}",
                  flush=True)

    out = dict(created=datetime.now().isoformat(timespec="seconds"), args=vars(args),
               game=dict(trial_train_interval=config.trial_train_interval, gate_score=GATE_SCORE,
                         base_score=BASE_SCORE_START, sham_below=SHAM_BELOW, sham=not args.no_sham),
               online_adaptation=dict(batch_size=config.adaption_batch_size, lr=config.adaption_learning_rate,
                                      epochs=config.adaption_epochs, use_val=config.adaption_use_val,
                                      replay_buffer_limit=config.REPLAY_BUFFER_LIMIT),
               results=results)
    path = os.path.join(args.out_dir, f"calibration_{args.tag}.json")
    with open(path, "w") as f:
        f.write(dumps_readable(out))

    print("\nModel's true last-cut accuracy, mean over subjects (%)")
    for arm in arms:
        rows = [r for r in results if r["arm"] == arm]
        parts = []
        for sn in sess_names:
            k = max(sum(u["session"] == sn for u in r["runs"]) for r in rows)
            vals = []
            for j in range(k):
                v = [[u for u in r["runs"] if u["session"] == sn][j]["true_acc"] for r in rows
                     if sum(u["session"] == sn for u in r["runs"]) > j]
                vals.append(np.mean(v) * 100)
            parts.append(" ".join(f"{v:5.1f}" for v in vals))
        print(f"  {arm:<10} " + "  |  ".join(parts))
    print(f"\n結果已存: {path}")


if __name__ == "__main__":
    main()
