# Changelog

Dated change log for the A/B online system. Newest first.

## 2026-10-18 (docs only)

- **Known issues** moved from `docs/plan_ab_online_scoring_gating.md` to the new `docs/known_issues.md` (content unchanged); the plan links to it.

## 2026-10-16 (2026-10-15 recording bug fixes)

Plan: `docs/plan_ab_online_scoring_gating.md` ("Recording findings and fixes"). Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_parallel_finetune.py` gives 31/31 passed (27 before, 4 new). Replay of a copy of `run1/log_20261015_151841.txt` (start at line 144, read the first 157 lines, then the full file): the first read returns trials 0-3 complete with the pointer on the `Trial 4 START` line (156); the second returns trial 4 complete plus trials 5-47, none repeated. Unity not compiled or run.

- **Log pointer**: `python/main/Utils/file_pointer_reader.py` `readLogFromPointer` holds the pointer on the START line of the last trial when it has no END yet.
- **Trials received in Lobby**: `python/main/game_state.py` `LobbyState.update` (clear flag + WARNING), new `Game.skipLogToEnd`, called from `MIState.start` and `CalibrationState.start`.
- **Connection WARNING**: `python/main/Utils/TCPServer.py` (`start_watchdog`, `on_lsl_connected`, `ever_connected`), `python/main/Utils/LSL.py` (hook after `Connected to LSL stream`).
- **Unity connection handling (`unity_noVR` only)**: `Assets/Script/TCP/TCP_Client.cs` (retry loop, pending messages, disconnect detection and reconnect, close on `OnDestroy`).
- **Status label**: `Assets/Script/TCP/TCP_Client.cs` (code-created top-right canvas, circle icon, TMP text).
- **AutoSaber lock**: `TCP_Client.update_history` and `Assets/Script/BeatSaber/Effect/AutoSaber.cs` (copy under lock, count outside).
- **Stage message crash**: `Assets/Script/Manager/GameManager.cs` `Start` sends only if `(int)now_stage < Config.Stage.Length`.
- **Tests added** (`python/tests/test_parallel_finetune.py`): pointer late read, pointer abandoned trial, Lobby flag and log skip, TCP watchdog.
- **Docs**: plan (known issues, findings section), this entry, README section 4 (start order, WARNINGs).

## 2026-10-15 (log verification, docs only)

Checked `real_time_data/sub01/ses1` runs 1 to 6 against the plan; no code changes. Everything matched (details in the plan's "Log verification" section). Finetune time growth (2.5 s to 9-14 s) recorded in known issues. Unity asset changes left uncommitted.

## 2026-10-14 (review fixes)

Tests: with the VRBCIenv interpreter, `python python/tests/test_parallel_finetune.py` gives 27/27 passed (24 before, 3 new, 2 existing adjusted). Unity not compiled or run.

- **Calibration song trigger (High)**: Unity sends `Calibration` and then `MI` right away, so the stage string was already `MI` during the calibration song and `MODE: Static` never triggered finetuning. New `global_value.is_calibration_run` is set when the `Calibration` stage message arrives (`UnityMarkerReader.process_message`), reset in `reset_run_state()`, used by `should_train_after`. Test replays Calibration, MI, START with `MODE: Static` and ENDs 0-3; and checks no trigger without the Calibration message.
- **No swap when nothing changed**: `EEGFineTunePipeline.models_changed` (any model trained or live model changed by `_decide_live`); `Game.swap_in_new_models` returns early otherwise (no vote flag wait, no reload, `swap_time` stays empty in `ab_blocks.csv`).
- **Duplicate import** of `trial_scoring` removed from `python/main/game_state.py`.
- **predictions.csv robustness**: new `Game.dump_predictions()` called after `run_calibration` in `MIState.update` and `CalibrationState.update`, in `go_to_training`, and in `go_to_lobby`. The file is still rewritten completely from `run_start_time`. The in-memory log is still capped at 60000 entries per model.
- **`--start_from subject` visibility**: `setup_args` prints the source folder of the A and B start checkpoints and a WARNING when they differ; argparse help and README section 4 document it. Behaviour unchanged (A and B resolved independently).
- **`create_MInp.py`**: `--success_cut_count` (default 1; use 5 for old logs) replaces the hard-coded constant (`DEFAULT_SUCCESS_CUT_COUNT`); threaded through `process_data_dir`, `EEGSelfDataLoader`, `EEGDataLoader`. `python/else/pipeline.py` got the same option and passes it on; existing callers keep the default.

## 2026-10-14: Unity-based scoring, per-model finetune gate, WRONG_CUT, per-subject checkpoints

Plan: `docs/plan_ab_online_scoring_gating.md`. Branch `ab-online-scoring-gating`. Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_parallel_finetune.py` gives 24/24 passed. Unity changes are not compiled or run.

- **WRONG_CUT log line (Unity, `unity_noVR` only)**: `Assets/Script/FileProcess/TimeLogger.cs` (`LogType.WrongCut`, writes `Trial N WRONG_CUT: <ts>`), `Assets/Script/BeatSaber/Effect/AutoSaber.cs` (log call before both `wrong_hit += 1; break;`).
- **Log parsing accepts WRONG_CUT**: `python/main/Utils/UnityMarkerReader.py`, `python/main/Utils/file_pointer_reader.py`, `python/main/EEG/data_process_np.py`, `python/else/preprocessing/create_MInp.py`. Without this the line was dropped from the run log.
- **Unity-based scoring**: `python/main/Utils/trial_scoring.py` `score_block` now returns `(scores, per_trial)`. Vote time is the CUT / WRONG_CUT timestamp (fallback END minus 0.70 s); the broadcasting model gets Unity's result, the other model gets the replica vote at that time. `AT` on END lines is the vote time. `prediction_log_offset_s` 0.47 to 0.70 (`python/main/Utils/config.py`, `python/config.json`). Whole-trial vote no longer used online (`window_vote` kept).
- **Broadcasting model tracking**: `python/main/Utils/global_value.py` (`broadcast_model`, `trial_live`, `reset_run_state`), set in `Game.reload_predictors` (`python/main/game_state.py`).
- **Python-side trigger**: `UnityMarkerReader.should_train_after`; every `trial_train_interval`-th END when `MODE` is known and (Adaptive or Calibration song); Unity's own calibration_start is ignored then; legacy behaviour when no `MODE`.
- **Per-model finetune gate**: `python/main/EEG/EEG_Train.py` `_gates` (at least one wrong trial in the block and run accuracy below `finetune_acc_threshold` 0.75; counters reset when `runCount` changes). Both models always add the block to their own buffer.
- **ReplayBuffer split from training**: `python/main/EEG/MI_train.py` new `ReplayBuffer`; `OnlineCalibrationTrainer.train(train_set, val_set)` trains only. Removed `global_value.replay_buffer` / `replay_buffer_val`; deleted `python/else/pretraining/phase2_calibration_sim.py`.
- **Failure weighting**: `success_cut_count` (new key, 1) and WRONG_CUT in `data_process_np.py` / `create_MInp.py`; `trial_ids` stored in `data_*.pt` (`python/main/game_state.py`, `EEGDataLoader.get_trial_ids_np`) and kept aligned through `arrange_by_label`; the non-broadcasting model's failure flag is "its replica vote was wrong" (`EEG_Train._failures_per_model`).
- **Vote flag and swap**: `trial_scoring` (`on_trial_start`, `on_trial_vote`, `on_trial_end`, `vote_flag_on`, `wait_vote_flag_off`), new keys `vote_offset_s` (4.25), `swap_guard_s` (1.5); `Game.swap_in_new_models` waits for the flag (3 s timeout) before `reload_predictors`.
- **ab_blocks.csv**: columns `ft_A, ft_B, ft_seconds, swap_time` appended (existing positions unchanged); `EEGFineTunePipeline.record_swap` fills `swap_time`.
- **predictions.csv**: `trial_scoring.dump_predictions`, written when a run ends (`go_to_lobby`).
- **Checkpoints**: finetuned `cA_NNN` / `cB_NNN` go to `real_time_data/sub{S}/ses{N}/checkpoints/` (`config.getSessionCheckpointDir`); `get_next_version_path` is highest + 1, first file 001 (`python/main/Utils/some_functions.py`). New `--start_from session|base|subject` in `setup_args()` (`python/main_start.py`) through `resolve_start_checkpoint`.
- **Docs and tests**: README section 4 rewritten; `python/tests/test_parallel_finetune.py` now 24 tests (was 10), covering scoring, gate matrix, streak, vote flag, swap wait, `--start_from`, numbering, `predictions.csv`, legacy path, failure rule, `trial_ids`, per-model weights.
- **Replay check** on `real_time_data/sub01/ses1/run1` and `run2` logs: CUT counts 23 / 16 equal the live results from `score_block`.

## 2026-10-14 (first commit of this branch): earlier changes in this work

- **`torch.load(..., weights_only=False)`** in the 6 calls in `python/main` that read `.pt` / checkpoint files with numpy arrays (needed with PyTorch 2.6 and later).
- **`MODE` on START lines**: Unity writes `MODE: Adaptive|Static` on `Trial N START` (`unity_noVR/Assets/Script/FileProcess/TimeLogger.cs`); Python keeps it in `global_value.run_mode` and writes a `mode` column in `run{N}/ab_blocks.csv`.
- **`--subject` / `--session`**: run folders are `real_time_data/sub{S}/ses{N}/run{k}`; run numbering continues in the same session after a Python restart.
- **`--start_model`**: which model controls the game first when `--live_model auto`.
- **`setup_args()`** in `python/main_start.py` holds all command line arguments.
- **README replay buffer numbers**: 384 windows per class, validation cap 153 per class (40%).
