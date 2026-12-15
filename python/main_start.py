# 偏誤回饋實驗：
#   python python/main_start.py --subject 01 --session 1 \
#       --group adaptive --bias left [--redo_last]
#   --group adaptive | static (同一位受試者兩天相同)
#   --bias left | right (兩天相反)；第幾天 = --session
#   各階段 run 數、改 label 比例等在 config.json 的 "experiment"；
#   A 固定是 live，A、B 的 checkpoint 由排程決定
#   --redo_last：最後一個完成的 run 不算，下一個 run 重做同一個階段
import os
import sys
import argparse
from functools import wraps
import main.Utils.config as config
import main.Utils.global_value as global_value
from main.Utils.run_config import build_record, git_info, write_run_config
from main.game_state import Game
from main.Utils import session_plan


# 自動儲存 log
class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def tee_log(log_file=None):
    """裝飾器：將 print 輸出同時存檔與顯示；預設存到 sub{S}/ses{N}/session_log_<時間>.txt (呼叫時才決定路徑，需在 setup_args 之後)"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            original_stdout = sys.stdout
            path = log_file or config.getSessionLogPath()
            with open(path, "w", encoding="utf-8") as f:
                sys.stdout = Tee(original_stdout, f)
                try:
                    result = func(*args, **kwargs)
                finally:
                    sys.stdout = original_stdout
            print(f"✅ 輸出已保存到 {path}")
            return result

        return wrapper

    return decorator


# ----------------------------
# Main flow
# ----------------------------
def record_run_config(args):
    """sub{S}/ses{N}/run_config.json；同一個 session 重開且設定相同就覆寫，設定不同就保留舊檔並警告"""
    # --redo_last 只影響這次啟動，不算設定改變
    recorded = {k: v for k, v in vars(args).items() if k != "redo_last"}
    record = build_record(recorded, config.JSON_CONFIG,
                          config.CONFIG_FILE_LOADED,
                          git_info(config.REPO_ROOT),
                          global_value.runCount + 1,
                          {"A": global_value.A_CHECKPOINT,
                           "B": global_value.B_CHECKPOINT})

    path, changed, archived = write_run_config(config.getSessionDir(), record)
    print(f"{config.TAGS.INFO.value} run_config: {path} (git {record['git']['commit']}, dirty={record['git']['dirty']})")
    if changed:
        print(f"{config.TAGS.WARNING.value} 這個 session 的設定和上次啟動不同，從 run{record['first_run']} 起使用新設定；"
              f"舊設定保留在 {archived}；改變的項目: {', '.join(changed)}")


@tee_log()
def main_flow(args):
    record_run_config(args)
    # marker_outlet = LSL.setup_lsl_outlet(config.TO_UNITY_LSL_STREAM)  # to unity
    game = Game()
    game.start()


def setup_args(argv=None):
    """解析命令列參數並寫入 global_value

    受試者、session、接續的 run 編號、偏誤回饋實驗設定。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True, help="受試者代號，例如 01、02")
    parser.add_argument("--session", required=True,
                        help="session 代號 (第幾天)，例如 1、2")
    parser.add_argument("--group", required=True,
                        choices=session_plan.GROUPS,
                        help="adaptive = 偏誤 run 更新 live 模型 A；"
                             "static = A 凍結，只更新不控制畫面的 B")
    parser.add_argument("--bias", required=True,
                        choices=session_plan.BIASES,
                        help="left = 偏袒左手 (壓制右手)；"
                             "right = 偏袒右手 (壓制左手)")
    parser.add_argument("--redo_last", action="store_true",
                        help="最後一個完成的 run 不算進進度，"
                             "下一個 run 重做同一個階段 (例如 run 中斷後)")
    args = parser.parse_args(argv)
    if not (args.subject.isdigit() and args.session.isdigit()):
        parser.error("--subject 與 --session 必須是數字，例如 --subject 01 --session 1")
    global_value.subject, global_value.session = args.subject, args.session
    session_dir = config.getSessionDir()
    os.makedirs(session_dir, exist_ok=True)
    # 同一個 session 重開 Python 時接續 run 編號，避免新資料混進舊的 run 資料夾
    global_value.runCount = max([int(d[3:]) for d in os.listdir(session_dir) if d.startswith("run") and d[3:].isdigit()], default=0)
    print(f"{config.TAGS.INFO.value} Subject {args.subject} Session {args.session} -> {session_dir} (next run: {global_value.runCount + 1})")
    # 本實驗固定 A 為 live
    global_value.LIVE_MODE = global_value.live_model = "A"
    from main.experiment import Experiment
    global_value.experiment = Experiment(
        args.subject, args.session, args.group, args.bias)
    global_value.experiment.startup(redo_last=args.redo_last)
    # 起點 checkpoint：進入大廳時由排程 (Experiment.prepare_lobby) 決定；
    # 這裡先放 base，record_run_config 記錄用
    base = global_value.experiment.base_checkpoint
    global_value.A_CHECKPOINT = base
    global_value.B_CHECKPOINT = base
    global_value.NOW_TRAINED_CHECKPOINT = base

    return args


if __name__ == "__main__":
    args = setup_args()
    try:
        main_flow(args)
    except KeyboardInterrupt:
        print(f"{config.TAGS.WARNING.value} Interrupted by user. Exiting.")
