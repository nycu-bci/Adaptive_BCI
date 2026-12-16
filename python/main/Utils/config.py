"""
VR-BCI 系統全域設定模組 (System Configuration)
支援自動讀取共用設定檔 config.json (Single Source of Truth)，
並動態適配 8, 13, 22, 32 通道設定與模型參數。
"""

import os
import sys
import json
from datetime import datetime
from enum import Enum
from braindecode.models import ShallowFBCSPNet, EEGNetv4, EEGConformer, ATCNet
from main.EEG.models import SCCNet

# --- 1. 路徑基礎配置 ---
_current_dir = os.path.dirname(os.path.abspath(__file__))
BASE_FILE = os.path.dirname(_current_dir)  # python/main
PYTHON_DIR = os.path.dirname(BASE_FILE)    # python
REPO_ROOT = os.path.dirname(PYTHON_DIR)    # VR_BCI repo root

# --- 2. 搜尋並載入 config.json (Single Source of Truth) ---
CONFIG_CANDIDATES = [
    # 測試 / 演練用：環境變數 BCI_CONFIG 指定另一份 config.json
    *([os.environ["BCI_CONFIG"]] if os.environ.get("BCI_CONFIG") else []),
    os.path.join(PYTHON_DIR, "config.json"),
    os.path.join(REPO_ROOT, "unity", "Assets", "StreamingAssets", "config.json"),
    os.path.join(REPO_ROOT, "unity_noVR", "Assets", "StreamingAssets", "config.json"),
    os.path.join(os.getcwd(), "config.json"),
]

JSON_CONFIG = {}
CONFIG_FILE_LOADED = None
for candidate in CONFIG_CANDIDATES:
    if os.path.exists(candidate):
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                JSON_CONFIG = json.load(f)
                CONFIG_FILE_LOADED = candidate
                break
        except Exception as e:
            print(f"[WARNING] 讀取設定檔 {candidate} 失敗: {e}")

# --- 3. 通道定義設定 (8, 13, 22, 32 通道) ---
DEFAULT_CHANNEL_DEFINITIONS = {
    "8": list(range(2, 10)),  # [2, 3, 4, 5, 6, 7, 8, 9]
    "13": [7, 8, 9, 12, 13, 14, 17, 18, 19, 22, 23, 24, 28],
    "22": [2, 3, 4, 5, 7, 8, 9, 12, 13, 14, 17, 18, 19, 22, 23, 24, 27, 28, 29, 31, 32, 33],
    "32": list(range(2, 34))  # 2~33
}

CHANNEL_DEFINITIONS = JSON_CONFIG.get("channel_definitions", DEFAULT_CHANNEL_DEFINITIONS)
ACTIVE_CHANNEL_MODE = str(JSON_CONFIG.get("active_channels", "32"))

if ACTIVE_CHANNEL_MODE not in CHANNEL_DEFINITIONS:
    print(f"[WARNING] 未知 active_channels '{ACTIVE_CHANNEL_MODE}', 自動切換為預設 32 通道")
    ACTIVE_CHANNEL_MODE = "32"

channel_index = CHANNEL_DEFINITIONS[ACTIVE_CHANNEL_MODE]
N_CHANNELS = len(channel_index)
EEG_CHANNELS = len(channel_index)

# --- 4. 網路與 LSL 設定 ---
tcp_net = JSON_CONFIG.get("tcp_network", {})
TCP_PORT = int(tcp_net.get("port", 50007))
TCP_HOST = str(tcp_net.get("python_bind_host", "0.0.0.0"))
SEPARATE_STR = str(tcp_net.get("separate_str", "@@@"))

lsl_cfg = JSON_CONFIG.get("lsl_settings", {})
RECEIVE_CYGNUS_LSL_STREAM = str(lsl_cfg.get("receive_cygnus_lsl_stream", "Cygnus-329018-RawEEG"))
TO_UNITY_LSL_STREAM = str(lsl_cfg.get("to_unity_lsl_stream", "MarkerStream"))

# --- 5. 訊號與腦波前處理參數 ---
eeg_cfg = JSON_CONFIG.get("eeg_settings", {})
SAMPLE_RATE = int(eeg_cfg.get("sample_rate", 500))
WINDOW_SECONDS = float(eeg_cfg.get("window_seconds", 1.0))
BUFFER_SIZE = int(SAMPLE_RATE * WINDOW_SECONDS)
PREDICTION_INTERVAL = 0.01

band_pass_low = float(eeg_cfg.get("band_pass_low", 1.0))
band_pass_high = float(eeg_cfg.get("band_pass_high", 40.0))
is_simulated_eeg = bool(eeg_cfg.get("is_simulated_eeg", False))
is_simulated_unity = bool(eeg_cfg.get("is_simulated_unity", False))
SAVE_CSV = bool(eeg_cfg.get("save_csv", True))
REPLAY_BUFFER_LIMIT = int(eeg_cfg.get("replay_buffer_limit", 320))

# --- 6. 模型架構與參數 ---
N_Class = 2  # left 1, right 0
USE_MODEL = SCCNet
LOAD_MODEL_PARAM = dict(samples=SAMPLE_RATE, channels=N_CHANNELS, n_classes=N_Class, sfreq=SAMPLE_RATE)
verbose = False
PREDICTION_LOG_OFFSET_S = float(eeg_cfg.get("prediction_log_offset_s", 0.70))  # END - brain vote (CUT / WRONG_CUT), median 0.698 s; only used when a trial has no vote line


def channel_positions(n_chans):
    """Row positions, inside the active channel list, of the n_chans-channel set (e.g. 22 inside 32)."""
    return [channel_index.index(c) for c in CHANNEL_DEFINITIONS[str(n_chans)]]

# --- 7. 遊戲設定 ---
game_cfg = JSON_CONFIG.get("game_settings", {})
group_note_num = int(game_cfg.get("group_note_num", 5))
cube_space_time = float(game_cfg.get("cube_space_time", 0.7))
trial_train_interval = int(game_cfg.get("trial_train_interval", 4))
adaptive_model = bool(game_cfg.get("adaptive_model", False))
SUCCESS_CUT_COUNT = int(game_cfg.get("success_cut_count", 1))  # trial 成功所需的 CUT 數：新 log (一次腦波投票一個 CUT) 為 1，舊資料為 5

# --- 8. 線上自適應訓練參數 ---
adapt_cfg = JSON_CONFIG.get("online_adaptation", {})
adaption_batch_size = int(adapt_cfg.get("batch_size", 8))
adaption_learning_rate = float(adapt_cfg.get("learning_rate", 2e-3))
adaption_epochs = int(adapt_cfg.get("epochs", 4))
adaption_use_val = bool(adapt_cfg.get("use_val", True))
FINETUNE_ACC_THRESHOLD = float(adapt_cfg.get("finetune_acc_threshold", 0.75))  # 模型本 run 的 Unity 式正確率低於這個值，且本 block 有錯，才微調
VOTE_OFFSET_S = float(adapt_cfg.get("vote_offset_s", 4.25))  # START 到 Unity 投票的秒數 (run 第一個 trial 用，之後用實測值)
SWAP_GUARD_S = float(adapt_cfg.get("swap_guard_s", 1.5))  # 投票前多久開始不換新權重
SWITCH_STREAK = max(1, int(adapt_cfg.get("switch_streak", 2)))  # --live_model auto：另一個模型連續幾個 block 的 trial accuracy 嚴格較高才切換
FINETUNE_GATE_CHOICES = ("sprt", "block", "fixed")


def parse_finetune_gates(value):
    """finetune_gate: "sprt" | "block" (兩個模型相同) 或 {"A": ..., "B": ...} (各自的 gate) -> {"A": gate, "B": gate}"""
    if isinstance(value, dict):
        gates = {str(k).upper(): str(v).lower() for k, v in value.items()}
        if set(gates) != {"A", "B"}:
            raise ValueError(f"online_adaptation.finetune_gate 需要 A 和 B 兩個 key，收到 {value}")
    else:
        gates = {"A": str(value).lower(), "B": str(value).lower()}
    bad = {k: v for k, v in gates.items() if v not in FINETUNE_GATE_CHOICES}
    if bad:
        raise ValueError(f"online_adaptation.finetune_gate 只能是 {FINETUNE_GATE_CHOICES}，收到 {bad}")
    return gates


FINETUNE_GATES = parse_finetune_gates(adapt_cfg.get("finetune_gate", "block"))
# "sprt"：至少一個模型用每個 trial 的 Wald SPRT (每個 trial 都處理)；"block"：兩個都用舊的每 4 trial gate (舊路徑)
# "fixed"：偏誤回饋實驗，偏誤 run 每 experiment.update_interval 個 trial
# 一定更新，不看正確率 (由 main/experiment.py 排程)
if "sprt" in FINETUNE_GATES.values():
    FINETUNE_GATE = "sprt"
elif set(FINETUNE_GATES.values()) == {"fixed"}:
    FINETUNE_GATE = "fixed"
else:
    FINETUNE_GATE = "block"


def gate_of(name):
    """模型 name 實際用的 gate；FINETUNE_GATE 是 "block" 時一律 block (舊路徑)"""
    if FINETUNE_GATE == "fixed":
        return "fixed"
    return FINETUNE_GATES.get(name, "sprt") if FINETUNE_GATE == "sprt" else "block"
SPRT_P0 = float(adapt_cfg.get("sprt_p0", 0.65))  # SPRT H0 (差) 的正確率
SPRT_P1 = float(adapt_cfg.get("sprt_p1", 0.85))  # SPRT H1 (夠好) 的正確率
SPRT_ALPHA = float(adapt_cfg.get("sprt_alpha", 0.05))  # 差的模型被判「好」(該微調卻沒微調) 的機率
SPRT_BETA = float(adapt_cfg.get("sprt_beta", 0.2))  # 好的模型被判「差」(不需要卻微調) 的機率

# --- 8b. 偏誤回饋實驗 ---
# (main/experiment.py、main/Utils/session_plan.py、
#  main/EEG/offline_calibration.py)
_exp_cfg = JSON_CONFIG.get("experiment", {})
_exp_runs = {"assisted": 2, "standard": 2, "bias": 4, "washout": 2}
_exp_runs.update(_exp_cfg.get("runs", {}))
EXPERIMENT = {
    "runs": _exp_runs,
    # 偏誤 run 每幾個 trial 更新一次
    "update_interval": int(_exp_cfg.get("update_interval", 8)),
    # 被壓制手的判決每次加 flip_step，滿 flip_den 就改一個 (3/10 = 30%)
    "flip_step": int(_exp_cfg.get("flip_step", 3)),
    "flip_den": int(_exp_cfg.get("flip_den", 10)),
    # 輔助校正每手 24 個 trial 中 18 個成功
    "sham_trials_per_hand": int(_exp_cfg.get("sham_trials_per_hand", 24)),
    "sham_successes": int(_exp_cfg.get("sham_successes", 18)),
    # 假回饋送出的 0/1：預定那一手 8 / 10
    "sham_send_num": int(_exp_cfg.get("sham_send_num", 8)),
    "sham_send_den": int(_exp_cfg.get("sham_send_den", 10)),
    # M0 不用第 1 個輔助校正 run 的前 4 個 trial
    "m0_skip_trials": int(_exp_cfg.get("m0_skip_trials", 4)),
    # M1 預設只用標準校正
    "m1_include_assisted": bool(
        _exp_cfg.get("m1_include_assisted", False)),
}
EXPERIMENT_OFFLINE = {
    "lr": 1e-3,
    "batch_size": 32,
    "max_epochs": 30,
    "patience": 5,
    "val_fraction": 0.2,
    "seed": 42,
}
EXPERIMENT_OFFLINE.update(_exp_cfg.get("offline", {}))

# --- 9. 檔案目錄設定 (跨平台標準寫法) ---
# 環境變數 BCI_REALTIME_DIR：演練用的資料夾 (不碰真正的 real_time_data)
__REALTIME_BASE_FILE = (os.environ.get("BCI_REALTIME_DIR")
                        or os.path.join(BASE_FILE, "real_time_data"))
CSV_FILENAME = os.path.join(__REALTIME_BASE_FILE, "eeg_record.csv")
LOG_FILENAME = os.path.join(__REALTIME_BASE_FILE, "log.txt")
PT_DATA_FILENAME = os.path.join(__REALTIME_BASE_FILE, "data.pt")

EEG_CHECKPOINT_MAIN_BASE_FILE = os.path.join(BASE_FILE, "EEG", "checkpoint_main") + os.sep
EEG_CHECKPOINT_TMP_BASE_FILE = os.path.join(BASE_FILE, "EEG", "checkpoints") + os.sep

os.makedirs(EEG_CHECKPOINT_MAIN_BASE_FILE, exist_ok=True)
os.makedirs(EEG_CHECKPOINT_TMP_BASE_FILE, exist_ok=True)
os.makedirs(__REALTIME_BASE_FILE, exist_ok=True)

MAIN_CHECKPOINT = os.path.join(EEG_CHECKPOINT_MAIN_BASE_FILE, "model.pth")
TRAINED_CHECKPOINT = os.path.join(EEG_CHECKPOINT_MAIN_BASE_FILE, "model_trained.pth")

TRAINING_FINISH_STR = "training done"
SENT_UNITY_MODEL_STR = "SENT_UNITY_MODEL_STR"
RECEIVE_UNITY_MODEL_STR = "send_python_tcp_model_str"
RECEIVE_UNITY_SELECT_MODEL_STR = "send_python_tcp_select_model_str"

RECEIVE_UNITY_CALIBRATION_START_STR = "send_python_tcp_calibration_start"
SENT_UNITY_CALIBRATION_DONE_STR = "SENT_UNITY_CALIBRATION_DONE_STR"
CALIBRATION_FINISH_STR = "calibration done"


def getSessionDir():
    """有指定受試者與 session 時回傳 real_time_data/sub{S}/ses{N}，否則回傳 real_time_data"""
    try:
        import main.Utils.global_value as global_value
        subject, session = global_value.subject, global_value.session
    except Exception:
        subject = session = ""
    if subject and session:
        return os.path.join(__REALTIME_BASE_FILE, f"sub{subject}", f"ses{session}")
    return __REALTIME_BASE_FILE


def getSessionLogPath():
    """整個 Python 程序的 stdout log：sub{S}/ses{N}/session_log_<時間>.txt (和 run*/log_*.txt 的 Unity log 分開)"""
    d = getSessionDir()
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"session_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")


def getSessionCheckpointDir():
    """微調後的 cA_NNN / cB_NNN 存放處：sub{S}/ses{N}/checkpoints"""
    d = os.path.join(getSessionDir(), "checkpoints")
    os.makedirs(d, exist_ok=True)
    return d


def getRunDataDir():
    """依據當前 global_value.runCount 回傳對應 run 資料夾路徑"""
    try:
        import main.Utils.global_value as global_value
        run_count = global_value.runCount
    except Exception:
        run_count = 0
    runDir = os.path.join(getSessionDir(), f"run{run_count}")
    os.makedirs(runDir, exist_ok=True)
    return runDir


def getRunCsvFilename():
    return os.path.join(getRunDataDir(), "eeg_record.csv")


def getRunLogFilename():
    return os.path.join(getRunDataDir(), "log.txt")


def getRunPtFilename():
    return os.path.join(getRunDataDir(), "data.pt")


# --- 10. 列舉型別 ---
class GameSTATE(Enum):
    Calibration = "Calibration"
    BeatSaber = "BeatSaber"
    MI = "MI"
    LOBBY = "Lobby"
    TRAIN = "Training"
    # 偏誤回饋實驗的 MI 任務場景 (MI_Task)，Unity 大廳 StartTask() 送出
    TASK = "Task"



class MIClass(Enum):
    LEFT = "left"
    RIGHT = "right"
    NONE = "none"


class TAGS(Enum):
    INFO = "[INFO]"
    MARKER = "[MARKER]"
    WARNING = "[WARNING]"
    ERROR = "[ERROR]"
