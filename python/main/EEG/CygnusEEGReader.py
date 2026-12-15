import time

import main.Utils.config as config
import main.Utils.global_value as global_value
import main.Utils.LSL as LSL
from main.Utils.TCPServer import on_lsl_connected
import csv
import threading
import numpy as np
from datetime import datetime
from main.Utils.some_functions import rename_file_with_time
import os
from pylsl import local_clock

class EEGReader():
    def __init__(self):
        self.save_csv = config.SAVE_CSV
        self.filename = config.CSV_FILENAME
        self.is_simulated = config.is_simulated_eeg
        self.csv_writer = None
        self.csv_file = None
        self.read_eeg_stop_event = threading.Event()
        self.read_eeg_thread = None

    def start_read_eeg_thread(self):
        if self.read_eeg_thread and self.read_eeg_thread.is_alive():
            print(f"{config.TAGS.WARNING.value} Marker thread is already running.")
            return  # 不要重啟

        print(f"{config.TAGS.INFO.value} Start read cygnus eeg...")
        self.filename = rename_file_with_time(config.getRunCsvFilename())  # config.CSV_FIELNAME
        self.read_eeg_stop_event.clear()  # 重置 stop_event，允許重新啟動

        self.read_eeg_thread = threading.Thread(target=self.read_eeg, daemon=True)  # 每次都重設定 thread
        self.read_eeg_thread.start()

    def end_read_eeg_thread(self):
        print(f"{config.TAGS.INFO.value} End read cygnus eeg...")
        self.read_eeg_stop_event.set()  # 設置停止事件
        if self.read_eeg_thread and self.read_eeg_thread.is_alive():
            self.read_eeg_thread.join()
            self.read_eeg_thread = None

    def read_eeg(self):
        """
        Continuously pull samples from inlet and append to eeg_buffer.
        Optionally write each sample + timestamp + marker to CSV.
        """
        self.csv_file, self.csv_writer = None, None  # 上一次 run 留下的已關閉檔案，避免誤用
        first_ts_lsl, ts, ts_lsl = None, None, None
        count = 0.000
        inlet = None
        time_correction = 0.0
        latency_values = []
        if not self.is_simulated:
            # 先連線再建 CSV，Record datetime 才能對齊第一筆 sample (Timestamp 0)，而不是 resolve 之前的時間
            try:
                inlet = LSL.setup_lsl_inlet(config.RECEIVE_CYGNUS_LSL_STREAM, timeout=2.0)
                inlet.open_stream(timeout=5.0)
            except RuntimeError as e:
                print(f"⚠️ [警告] 無法解析 LSL 腦波串流: {e}")
                print("👉 自動切換為「模擬隨機腦波 (Simulated EEG)」模式運行，確保測試流程不中斷！")
                print("💡 提示: 若欲手動指定模式，可在 python/config.json 將 is_simulated_eeg 設為 true。")
                self.is_simulated = True
            else:
                try:
                    time_correction = inlet.time_correction(timeout=2.0)  # 遠端 LSL clock -> 本機 LSL clock
                except RuntimeError as e:
                    print(f"{config.TAGS.WARNING.value} LSL time_correction failed ({e}); using 0.0")
        if self.is_simulated:
            on_lsl_connected()  # no EEG stream to wait for: start the Unity connection watchdog now
            self.build_csv_file(time.time())
        while not self.read_eeg_stop_event.is_set():
            if self.is_simulated:
                data = np.random.randint(-10001, 10001, size=(config.EEG_CHANNELS, 1)).reshape(-1)
                sample = np.random.randint(-10001, 10001, size=(config.N_CHANNELS, 1))  # shape: (15, 1)
                # global_value.eeg_buffer = np.hstack((global_value.eeg_buffer, sample))
                time.sleep(0.1 / config.SAMPLE_RATE)  # 模擬 sample rate 500, 0.002 穩一點所以 0.0002，讓他一定有資料讀取
            else:
                if config.verbose:
                    recv_time = local_clock()

                sample, ts = inlet.pull_sample(timeout=0.0)  # 可以在執行這個之前先清空 # 這裡拿到 sample 為 list
                # print(sample)
                if sample is None or ts is None:
                    continue
                if config.verbose:
                    latency = recv_time - ts
                    latency_values.append(latency)

                if first_ts_lsl is None:
                    first_ts_lsl = ts
                    # 第一筆 sample 的 Unix 時間，兩個 clock 連續讀取；CSV 在這裡才建立
                    fsample_ts = first_ts_lsl + time_correction + (time.time() - local_clock())
                    print(f"{config.TAGS.INFO.value} First EEG sample: fsample_ts={fsample_ts:.6f}, "
                          f"time_correction={time_correction * 1000:.3f} ms, "
                          f"arrival delay={(time.time() - fsample_ts) * 1000:.1f} ms")
                    self.build_csv_file(fsample_ts)
                if sample is None:
                    continue
                data = np.array(sample).reshape(-1)  # 不加入這個會顯示 [float]，而不是 float，用這個寫入文件
                # sample = np.array(sample[5:8] + sample[10:13] + sample[15:18] +
                #                   sample[20:23] + sample[25:28]).reshape(-1, 1)  # shape: (15,1) # 3 # 15 16 17
                # sample = np.array(sample[5:8] + sample[10:13] + sample[15:18] +  # shape: (13,1)
                #                   sample[20:23] + sample[26:27]).reshape(-1, 1)  # 3 # 15 16 17 拿掉 P3 P4
                if config.EEG_CHANNELS != 32:
                    sample = np.array([sample[i - 2] for i in config.channel_index])  # 根據設定 channel 做讀取
                else:
                    sample = np.array(sample).reshape(-1, 1) 
                # sample = np.array([sample[i - 2] for i in config.channel_index])  # 根據設定 channel 做讀取
                # sample = data.reshape(config.N_CHANNELS, 1)
                # arr = np.array(sample[0:4] + sample[5:8] + sample[10:13] + sample[15:18] +
                #                sample[20:23] + sample[25:28] + sample[29:32]).reshape(-1)  # shape: (22,1)
                # append to shared buffer under lock
            with global_value.buffer_lock:
                global_value.eeg_buffer = np.hstack((global_value.eeg_buffer, sample))
                if global_value.eeg_buffer.shape[1] > config.BUFFER_SIZE:
                    global_value.eeg_buffer = global_value.eeg_buffer[:, -config.BUFFER_SIZE:]

            # write CSV row if enabled
            if self.save_csv and self.csv_writer is not None:
                try:
                    if self.is_simulated:
                        ts_lsl = f"{count:.3f}"
                        count += 1 / config.SAMPLE_RATE
                    else:
                        ts_lsl = f"{ts - first_ts_lsl:.3f}"
                    row = [ts_lsl] + [999] + data.tolist()
                    self.csv_writer.writerow(row)
                except Exception as e:
                    print("[CSV] write error:", e)
            if len(latency_values) >= 1000:
                latency_array = np.array(latency_values)
                print(f"{config.TAGS.INFO.value} [LSL Latency]: {np.mean(latency_array):.3f} ms")
                latency_values.clear()
        self.close_csv_file()  # end to close csv file

    def build_csv_file(self, record_ts):
        """record_ts: Unix time (s) of Timestamp 0 (the first sample), written as Record datetime."""
        if self.save_csv:
            self.csv_file = open(self.filename, "w", newline="")
            self.csv_writer = csv.writer(self.csv_file)
            self.csv_writer.writerow([f"Simulating Cygnus version: 0.28.0.7,File version: 2021.11"])
            self.csv_writer.writerow([f"Operative system: Windows"])
            self.csv_writer.writerow([f"Record datetime: {datetime.fromtimestamp(record_ts).strftime('%Y-%m-%d %H:%M:%S.%f')}"])
            self.csv_writer.writerow([f"Simulating Device ID: STEEG_DG329018"])
            self.csv_writer.writerow([f"Device verison: "])
            self.csv_writer.writerow([f"Device bandwidth: DC to 131 Hz"])
            self.csv_writer.writerow([f"Device sampling rate: 500 samples/second"])
            self.csv_writer.writerow([f"Data type / unit: EEG / micro-volt (uV)"])
            self.csv_writer.writerow([f"Bandpass filter: None"])
            self.csv_writer.writerow([f"Notch filter: None"])
            header = ["Timestamp"] + ["Serial Number"] + [
                "Fp1", "Fp2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8",
                "FT7", "FC3", "FCz", "FC4", "FT8", "T7", "C3", "Cz", "C4", "T8",
                "TP7", "CP3", "CPz", "CP4", "TP8", "P7", "P3", "Pz", "P4", "P8",
                "O1", "Oz", "O2"
            ]
            self.csv_writer.writerow(header)
            print("[CSV] Start write EEG data to", self.filename)

    def flushCsv(self):
        """強制將 CSV writer buffer 寫入磁碟，供 pointer-based 讀取前呼叫"""
        if self.csv_file and not self.csv_file.closed:
            try:
                self.csv_file.flush()
                print(f"{config.TAGS.INFO.value} [DEBUG] flushCsv: CSV buffer 已寫入磁碟")
            except Exception as e:
                print(f"{config.TAGS.WARNING.value} flushCsv failed: {e}")

    def close_csv_file(self):
        if self.csv_file:
            try:
                self.csv_file.close()
                print("[CSV] Saved EEG data to", self.filename)
            except Exception:
                print("[CSV] Saved fail")
