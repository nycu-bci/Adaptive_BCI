# python python/main_start.py --subject 01 --session 1 --live_model auto   (live_model: A | B | auto, default A)
import os
import sys
import argparse
from datetime import datetime
from functools import wraps
import main.Utils.config as config
import main.Utils.global_value as global_value
from main.game_state import Game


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
    """裝飾器：將 print 輸出同時存檔與顯示"""
    if log_file is None:
        log_file = f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            original_stdout = sys.stdout
            with open(log_file, "w", encoding="utf-8") as f:
                sys.stdout = Tee(original_stdout, f)
                try:
                    result = func(*args, **kwargs)
                finally:
                    sys.stdout = original_stdout
            print(f"✅ 輸出已保存到 {log_file}")
            return result

        return wrapper

    return decorator


# ----------------------------
# Main flow
# ----------------------------
@tee_log(f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
def main_flow():
    # marker_outlet = LSL.setup_lsl_outlet(config.TO_UNITY_LSL_STREAM)  # to unity
    game = Game()
    game.start()


def setup_args():
    """解析命令列參數並寫入 global_value (live 模型、受試者、session、接續的 run 編號)"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--live_model", choices=["A", "B", "auto"], default="A",
                        help="哪個模型把預測送給 Unity；auto = 另一個模型連續 2 個 block trial accuracy 嚴格較高才切換")
    parser.add_argument("--start_model", choices=["A", "B"], default="A",
                        help="--live_model auto 時最初由哪個模型控制遊戲 (A / B 固定時忽略)")
    parser.add_argument("--subject", required=True, help="受試者代號，例如 01、02")
    parser.add_argument("--session", required=True, help="session 代號，例如 1、2")
    args = parser.parse_args()
    if not (args.subject.isdigit() and args.session.isdigit()):
        parser.error("--subject 與 --session 必須是數字，例如 --subject 01 --session 1")
    global_value.subject, global_value.session = args.subject, args.session
    session_dir = config.getSessionDir()
    os.makedirs(session_dir, exist_ok=True)
    # 同一個 session 重開 Python 時接續 run 編號，避免新資料混進舊的 run 資料夾
    global_value.runCount = max([int(d[3:]) for d in os.listdir(session_dir) if d.startswith("run") and d[3:].isdigit()], default=0)
    print(f"{config.TAGS.INFO.value} Subject {args.subject} Session {args.session} -> {session_dir} (next run: {global_value.runCount + 1})")
    global_value.LIVE_MODE = args.live_model
    global_value.live_model = args.start_model if args.live_model == "auto" else args.live_model


if __name__ == "__main__":
    setup_args()
    try:
        main_flow()
    except KeyboardInterrupt:
        print(f"{config.TAGS.WARNING.value} Interrupted by user. Exiting.")
