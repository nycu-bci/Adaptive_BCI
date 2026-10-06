# python python/main_start.py --live_model auto   (A | B | auto, default A)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live_model", choices=["A", "B", "auto"], default="A",
                        help="哪個模型把預測送給 Unity；auto = 另一個模型連續 2 個 block trial accuracy 嚴格較高才切換")
    args = parser.parse_args()
    global_value.LIVE_MODE = args.live_model
    global_value.live_model = "B" if args.live_model == "B" else "A"
    try:
        main_flow()
    except KeyboardInterrupt:
        print(f"{config.TAGS.WARNING.value} Interrupted by user. Exiting.")
