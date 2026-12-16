# Changelog

Dated change log for the A/B online system. Newest first. Links point to the changed file or function; line numbers are as of 2026-10-18 and may drift with later edits.

## 2026-12-15 (biased-feedback experiment, branch `biased-feedback`)

- [main_start.py](../python/main_start.py) now takes `--subject --session --group adaptive|static --bias left|right [--redo_last]`. `--live_model`, `--start_model` and `--start_from` are gone: A is always live and the daily schedule picks the checkpoints.
- [experiment.py](../python/main/experiment.py) runs the day: assisted calibration (BeatSaber, sham feedback) -> standard calibration (MI_Task, M0) -> bias (MI_Task, label flip) -> washout (MI_Task, frozen M1). Progress is read from `run{N}/run_info.json`, so a crash or a wrong scene repeats the phase. Each run also writes `trials.csv`.
- [session_plan.py](../python/main/Utils/session_plan.py): schedule, model assignment per phase and group, the fixed update schedule (bias runs only, every `experiment.update_interval` = 8 trials, no accuracy gate) and `--redo_last`.
- [feedback_policy.py](../python/main/Utils/feedback_policy.py): what the live model sends to Unity. The label flip uses an integer counter (3 of every 10 suppressed-hand predictions, reset each bias run). Sham feedback uses a seeded 18-of-24 plan per hand and sends the planned hand 8 of every 10 predictions.
- [offline_calibration.py](../python/main/EEG/offline_calibration.py): M0 (from cA_000, assisted runs, first 4 trials skipped) and M1 (from M0, standard runs; `--include_assisted` for the pilot comparison) are trained at the end of their phase.
- [trial_scoring.py](../python/main/Utils/trial_scoring.py) `unity_vote` now uses float32 arithmetic like Unity. It matches `BrainVote.cs` on 1,500 test histories ([unity_vote_cases.txt](../python/tests/data/unity_vote_cases.txt)); the old float64 version differed in about 0.5% of borderline histories. [cut_compare/common.py](../python/analysis/cut_compare/common.py) now calls it instead of keeping its own copy.
- Prediction logs and `predictions.csv` gain `sent` (the 0/1 sent to Unity) and `changed`. `pred` is always the model's raw prediction. Failures for training come from the raw-prediction vote, not from Unity's (flipped) result.
- [config.json](../python/config.json): `trial_train_interval` 8, `finetune_gate` "fixed", new `experiment` section. The env vars `BCI_CONFIG` / `BCI_REALTIME_DIR` point to another config / data folder (used by the rehearsal).
- Unity: [MITaskController.cs](../unity_noVR/Assets/Script/Task/MITaskController.cs) (MI_Task scene: bar + triangles, blue charging fill, green / red result, CUE / RESULT / TASK_ORDER markers), [BrainVote.cs](../unity_noVR/Assets/Script/Static/BrainVote.cs) (vote shared with AutoSaber), lobby `StartTask()`. Editor steps: [biased_feedback_unity_setup.md](biased_feedback_unity_setup.md).
- MI_Task screen objects are ordinary scene objects made once with "建立畫面物件" in the MITaskController component menu ([MITaskScreenBuilder.cs](../unity_noVR/Assets/Script/Task/Editor/MITaskScreenBuilder.cs)), so they can be moved and resized in the Scene view. Position and size come from the objects; colours, glow and timing from MITaskController. The halos are generated, follow their shapes and are not saved.
- If Unity disconnects while a run is open (Play stopped, crash), the "Connection to unity lost" warning now names the run and says it will not count and its phase will be repeated ([experiment.py](../python/main/experiment.py) `lost_note`, [TCPServer.py](../python/main/Utils/TCPServer.py) `lost_note`). The watchdog also starts in simulated-EEG mode, so the warning shows without a headset.
- [config.json](../python/config.json) pilot settings (Aden, 2026-12-16): `online_adaptation.learning_rate` 0.002 -> 0.001, `experiment.m0_skip_trials` 4 -> 0 (M0 uses every assisted trial).
- Tests: [test_biased_feedback.py](../python/tests/test_biased_feedback.py). Full-day rehearsal with a fake Unity and a simulated LSL participant: [rehearsal_fake_unity.py](../python/tools/rehearsal_fake_unity.py).
- Models follow the counted runs, so a redone or crashed run leaves no trace in them:
  - M0 / M1 are trained again when the runs listed in their `.json` (`data_runs`) are no longer the counted ones, e.g. after `--redo_last` of the last assisted or standard run. A new M0 also retrains M1. The old files are kept as `m0_stale_{time}.pth` / `.json` ([experiment.py](../python/main/experiment.py) `ensure_models`, [offline_calibration.py](../python/main/EEG/offline_calibration.py) `is_up_to_date`, `archive_model`).
  - `run_info.json` gains `end_checkpoint_A` / `end_checkpoint_B`. A bias run starts the updated model from the end checkpoint of the last counted bias run (`Experiment.bias_start`), not from the newest `cA_` / `cB_` file. Updates made in a redone or crashed bias run are dropped; their checkpoint files stay on disk.

## 2026-12-01 (analysis: SPRT accuracy figure; explainer on SPRT-era sessions)

- [online_performance.py](../python/analysis/online_performance.py) `p3_sprt_accuracy.png` (`fig_sprt_accuracy`, `run_accuracy`, `sprt_scores`, `score_segments`, `sprt_steps`, `sprt_stretches`, `fire_points`). Each run has two panels.
  - **Top panel:**
    - Both models' run accuracy, meaning all scored trials since the run start. The live model is solid and the background model dashed.
    - A fixed grey area below `finetune_acc_threshold`, where the block rule can finetune.
    - ■ at the block model's 4-trial block ends.
    - × for the SPRT model's finetunes and ● for "good". They are placed at the decision, not at the save, because a save can include trials that ended after the decision.
  - **Strip below:**
    - The SPRT model's score, read from the online score column of `sprt_trials.csv`.
    - Fixed regions for finetune (≤ −1.56) and good (≥ +2.77).
    - Online, the score also goes back to 0 when a finetune is applied. That can be a trial or two after the decision when trials are scored in a batch. The logged score is therefore read rather than recomputed.
    - Only counted trials are drawn. The line is split wherever the score was reset (`score_segments`), and each segment starts from 0. Stale trials (voted by the old weights while the new ones loaded, not counted online) and unscored trials are left as gaps.
    - Trials scored in the same batch right after a finetune decision are also drawn as gaps. Online they are logged as counted, but the reset when the new weights load discards them, so they are effectively stale. In sub06 these are ses2 run3 trial 9 and ses3 run2 trials 5 and 41.
  - One figure per session: `p3_sprt_accuracy_ses{N}.png`.
  - No subtitle and no per-run text. Each accuracy line has its final value labelled at its last point (`end_label_y` pushes close labels apart).
- [wald_sprt_explainer.py](../python/analysis/wald_sprt_explainer.py) now works on SPRT-era sessions:
  - Only `run<N>` folders are read.
  - The replay starts with the first trial's live model.
  - Trials are regrouped into fixed 4-trial blocks when `ab_blocks.csv` has a `trigger` column.

## 2026-12-01 (online: model B shuffle seed 43 -> 42)

- [EEG_Train.py](../python/main/EEG/EEG_Train.py) `_ModelSlot("B", "cB_", 42)`: A and B now use the same finetune DataLoader shuffle seed, so the only designed difference between them is the finetune gate. The training is still not identical, because dropout draws from the shared global RNG while A and B train in parallel threads.
- Sessions recorded before this used B = 43. [retrain_common.py](../python/analysis/finetune_eval/retrain_common.py) `GEN_SEED` keeps 43 so it can reproduce those sessions.

## 2026-11-30 (analysis: `online_performance.py`)

Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_online_performance.py` 9/9.

- **New** [`online_performance.py`](../python/analysis/online_performance.py) `--subject 06 --sessions 2,3`. For each session it reports:
  1. accuracy per run and model, with a paired exact McNemar test on the same trials;
  2. firing times, plus where the other gate would have fired on the same trials. For the block model this is the SPRT replayed; the online shadow SPRT is also listed, but it resets at every real finetune and so undercounts. For the SPRT model it is the block rule replayed.
  3. accuracy in the 8 trials before each finetune vs the first 8 on the new weights;
  4. cost: finetune count, finetune seconds and stale trials;
  5. accuracy per run across the sessions;
  6. ERD, mu and beta, per class: channel × time maps and topomaps, a bad-channel flag and the most extreme channels.
- Scoring follows the online rule: Unity's CUT / WRONG_CUT for the live model, the replayed vote for the background model. Label 1 = left hand, 0 = right hand (`NoteLogTrigger.cs`).
- Results are saved to `python/analysis/results/online_performance/` (gitignored).
- **Saliency (section 7, `--no_saliency` to skip):** SmoothGrad for the true class, on the starting checkpoint and each model's last checkpoint of the session.
  - Input: the same 1 s windows for every model, every 100 ms from START + 1 s to the vote, preprocessed as online (`cut_compare/common.py`).
  - Output: topomaps (both hands / left / right, change vs the start), the saliency spectrum, region and band shares, and the top channels.
  - Each model's window accuracy is also reported. For the final checkpoints it is in-sample, because they were trained on these trials.
  - Tests: `test_online_performance.py` 12/12.
- **ERD baseline now `median` by default** (`--erd_baseline median|prestart`). This is the method from `else/neuro_analysis/erd_topomap_analysis.py`.
  - Baseline: per run and channel, the median over trials of the whole-trial power, 0–4 s after START, task included. Task window: 1.0–3.5 s.
  - The baseline contains the task, so ERD is compressed (a real 50% drop shows as about −27%). It's also biased upwards. The left − right difference is the reliable part.
- **Saliency topomap:** the final − start columns are removed.
- **Firing timeline:** one square per trial, as scored online, instead of rolling accuracy. One row per model; finetunes above the row, the other gate's would-be fires below. Tests 13/13.
- **Time-frequency figure** `tfr_ses{N}.png`, one per session:
  - C3 / Cz / C4, 4–40 Hz; Morlet wavelets (cycles = f/2, at least 3), CAR;
  - rows: left hand / right hand / left − right;
  - same baseline method and trial rejection as the ERD.
- **Captions:** the baseline description is removed from the channel × time and topomap figures; it stays in `summary.txt`.
- **Time-frequency figure is now Welch PSD, with no ERD / baseline.**
  - 1 s windows every 100 ms; Welch with 0.5 s segments (2 Hz bins); CAR; trials averaged.
  - Shown in dB for each hand, plus a left − right row in dB.
- **ERD channel × time:** the smoothing / colour caption is removed.
- **Saliency topomap:** white→red (`Reds`), values in % (each channel's share of the model's total |gradient|; each map sums to 100%). Tests 14/14.
- **Whole-session spectrogram** `spectrogram_ses{N}.png`:
  - C3 / Cz / C4 over each session's full recording, run after run;
  - Welch PSD, 2 s windows every 1 s, 1 s segments (1 Hz bins), CAR, in dB;
  - lobby / setup time removed: each run is cropped to its first START .. last END, runs side by side, white lines at run boundaries.
  - Tests 15/15.
- **Trial-locked PSD:** the left − right row also uses viridis.
- **Firing timeline:** the hollow "other gate would fire" triangles are removed; they're still in `summary.txt` and `fires.csv`.

## 2026-11-30 (online: a separate finetune gate for each model)

Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_parallel_finetune.py` 44/44, `test_sprt_gate.py` 8/8, `test_run_config.py` 8/8, `test_session_log.py` 2/2. `test_f2.py` 9/10: `test_real_buffer_walk_matches_the_f1b_stream_at_fired_blocks` fails the same way without this change (offline F2 analysis, `cut_compare/common.py` `start_index`); not investigated yet.

- **Why:** to compare the gates within one session, on the same trials. A and B start from the same weights (`cB_000.pth` = `cA_000.pth` since 2026-11-30; the old 32-channel random B is kept as `checkpoint_main/SCCNet_32_random.pth`) and differ only in their gate.
- **Config:** `online_adaptation.finetune_gate` accepts `{"A": "sprt", "B": "block"}` as well as `"sprt"` / `"block"` ([`config.py`](../python/main/Utils/config.py) `parse_finetune_gates`, `gate_of`). An invalid value stops startup with an error. `FINETUNE_GATE` is `"sprt"` if any model uses SPRT, so the hooks in `game_state.py` and `UnityMarkerReader.py` are unchanged; both `"block"` = the old path.
- **Block model under the trial-by-trial path** ([`sprt_finetune.py`](../python/main/EEG/sprt_finetune.py) `_block_gates`): decided at each 4-trial block end with the old rule, on the full block (mid-block saves for the other model don't shorten it). Run counts reset per run.
- **Shadow SPRT:** the block model's SPRT still runs; decisions are logged as `shadow_finetune` / `shadow_good` and not acted on.
- **Block snapshots:** each 4-trial block's scores are now taken at its own last trial. Before, a tick that covered trials of the next block (loop blocked by a finetune) added them to the closing block's switching scores.
- **Logs:** `sprt_trials.csv` gains `gate`; `ab_blocks.csv` gains `gate_A`, `gate_B` (both appended, readers use column names).
- **Git:** `checkpoint_main/cB_000.pth` is tracked, so a clone gets the same B.

## 2026-11-30 (online: per-session settings record `run_config.json`)

Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_run_config.py` 8/8, `test_session_log.py` 2/2, `test_sprt_gate.py` 8/8, `test_parallel_finetune.py` 39/39.

- **Why:** before this, the command-line options and `config.json` were not saved with the data. `--live_model A` vs `auto`, `--start_from`, the git commit and every non-SPRT setting could not be recovered from a session folder.
- **New** [`run_config.py`](../python/main/Utils/run_config.py), called once at startup by `record_run_config` in [`main_start.py`](../python/main_start.py) (inside the session log, so its lines are logged). Writes `sub{S}/ses{N}/run_config.json`:
  - the command-line options and the loaded `config.json`;
  - the git commit and `dirty` (tracked files only);
  - the start time, the first run number and the A/B start checkpoints.
- **Restart in the same session folder:**
  - same options, config and commit: the file is overwritten;
  - otherwise the old file is kept as `run_config_<old start time>.json` and a WARNING lists the changed keys and the run the new settings start from.
- **sub06/ses1** (recorded 2026-11-29, before this change): a reconstructed `run_config.json`, marked `"reconstructed": true`, with an `unknown` list:
  - `live_model` A or auto;
  - `start_from` base or session;
  - `dirty`;
  - non-SPRT config values assumed from the current file.

## 2026-11-17 (online: SPRT parameters 0.65 / 0.85)

Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_parallel_finetune.py` 39/39, `test_sprt_gate.py` 8/8.

- **`sprt_p0` / `sprt_p1`** 0.5 / 0.75 → 0.65 / 0.85 in `python/config.json` (α, β unchanged).
  - Steps: +0.268 / −0.847 (were +0.405 / −0.693).
  - Break-even accuracy: 76% (was 63%).
  - From a score of 0: 2 wrong trials in a row finetune (was 3); 11 correct in a row call "good" (was 7).
- **Why:** F2 counterfactuals, sub01–05 pooled, 328 normal blocks. A finetune improves the next 48 trials by +2.6 pp on average when the run accuracy is below 0.75, and by +0.3 pp at 0.80 or above. Set B's break-even (63%) left most models in the 0.65–0.75 range alone.
- **Replay** ([`sprt_gate_replay.py`](../python/analysis/sprt_gate_replay.py), sub01–05 ses1): 80 finetunes (A 39, B 41), up from 40 (A 20, B 20); the block gate fired 166.
- **Simulation** (48-trial runs at fixed accuracy): 4.4 finetunes per run at 0.6 accuracy and 0.11 at 0.9; the block gate fires 9.3 and 0.14.
- **Defaults:** the `config.py` fallbacks now match these values. The replay's `--p0` / `--p1` / `--alpha` / `--beta` defaults are read from `config.json`.

## 2026-11-16 (online: Wald SPRT finetune gate)

Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_parallel_finetune.py` 39/39, `test_sprt_gate.py` 8/8, `test_f2.py` 10/10, `test_session_log.py` 2/2.

- **New gate** `online_adaptation.finetune_gate = "sprt"` (default in `python/config.json`; `"block"` restores the old gate with no code change). Each model (A, B) runs a Wald SPRT on its per-trial correctness; a model is finetuned as soon as its score crosses the lower line, mid-block included. Parameters `sprt_p0` / `sprt_p1` / `sprt_alpha` / `sprt_beta` = 0.5 / 0.75 / 0.05 / 0.2, to be reviewed after the data collection (M5 in `known_issues.md`).
- **New files**: [`sprt_gate.py`](../python/main/Utils/sprt_gate.py) (the test), [`sprt_finetune.py`](../python/main/EEG/sprt_finetune.py) (per-trial tick: own log pointer, scoring, `run{N}/sprt_trials.csv`, save + finetune decisions; trials voted before a model's new weights were loaded are `stale`).
- **Hooks in existing files** (all behind `finetune_gate == "sprt"` and a known `MODE:`; old Unity / the VR project keeps the block path, since its `Calibration2.cs` waits for "calibration done"): `should_train_after` fires every trial; `MIState` / `CalibrationState` call the tick; `saveDataAsPtFromPointer` accepts a single complete trial instead of ≥ 7 log lines; `run_calibration(sprt=...)` takes the gates from the tick and decides the live model only at 4-trial block ends.
- **`ab_blocks.csv`**: new columns `trigger` (`block` / `sprt`), `sprt_A`, `sprt_B`; `record_swap` finds `swap_time` by name.
- **Offline replay** [`sprt_gate_replay.py`](../python/analysis/sprt_gate_replay.py) on sub01–05 ses1: the replayed block gate matches every logged finetune (A 88, B 78); the SPRT gate would fire A 20, B 20.

## 2026-11-10 (offline analysis: F2 on sub02–05, online line, in-use windows)

Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_f2.py` 10/10. No online code changed.

- **Other sessions**: `--name` suffix for the F2 analysis and figures; run on sub02–05 (162 decisions, gate matches the logged decision on all 338 blocks of the 5 sessions). Next-48 result, A+B: fired +2.7 pp (+1.1 to +4.2), skipped −0.3 pp (−2.8 to +2.5).
- **Figures**: paired figure (accuracy if skipped vs if finetuned per block) and accuracy timeline with an online line (the checkpoint actually in use at each trial, from `trial_checkpoint_all.csv.gz`).
- **In-use windows**: [`f2_inuse.py`](../python/analysis/finetune_eval/f2_inuse.py) judges each block only on the trials its choice would be in use: from the next block through the next block the gate fired on (or the session end), capped at 48. Fired blocks → wrong fires (keeping the old model clearly better); skipped blocks → missed fires (a finetune clearly better). Clear = ≥ 1 trial and ≥ 4 of 5 seeds agree. Figures `f2_inuse_paired.png`, `f2_inuse_gained.png`. [`f2_analyze.py`](../python/analysis/finetune_eval/f2_analyze.py): vote loading split into `decision_votes()` (outputs byte-identical).
- **Selection caveat**: a window that ends at the next fire ends on a block chosen for the live model's errors, which favours the finetune at skipped blocks (last block +19.3 pp vs rest +1.8 pp, sub01+05). Every number is also given without that block, which is biased the other way (the blocks kept are ones where the live model did well). The two versions bracket the truth; trust only what both show.
- **Result** (finetuned − kept, A+B; full window / without the last block):

  | | sub01+05 | sub02–05 |
  |---|---|---|
  | Fired | +1.8 / −0.4 pp; wrong fires 11% / 24% | +3.0 / −2.5 pp; wrong fires 11% / 17% |
  | Skipped | −0.1 / −1.8 pp; missed fires 39% / 24% | −4.6 / −6.1 pp; missed fires 12% / 6% |

  Both versions agree: sub05 A skipped correctly (−8.1 pp, all 12 skips); missed fires are rare in sub02–05 (mostly sub05 A); sub01 A misses some useful fires (+3.2 / +1.3 pp). Not settled: whether the gate's fires help beyond the block right after them (most fired windows are one block, so only 21–23 fired blocks remain without it).

## 2026-11-03 (offline analysis: F2, how good is the current finetune gate)

Plan: [`plan_finetune_evaluation.md`](plan_finetune_evaluation.md) (F2). Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_f2.py` 7/7. No online code changed.

- **Counterfactuals**: [`f2_counterfactual.py`](../python/analysis/finetune_eval/f2_counterfactual.py) retrains a V0 finetune (H4-correct trials, 5 seeds) at every block of every model, fired or not, from the checkpoint the model had then; 192 decisions on sub01 + sub05. The gate recomputed from `ab_blocks.csv` matches the logged decision on all 194 blocks; fired-block children equal F1b V0 (1 differing vote of 14,095).
- **Analysis and figures**: [`f2_analyze.py`](../python/analysis/finetune_eval/f2_analyze.py), [`f2_figures.py`](../python/analysis/finetune_eval/f2_figures.py); output `python/analysis/results/finetune_eval/f2/`.
- **Result** (child − parent on the next 48 trials, A+B): fired blocks +2.8 pp (95% CI +1.4 to +4.2), skipped blocks +0.9 pp (−0.3 to +2.0), difference +1.9 pp (−0.0 to +3.8). The gate's direction is right but it separates weakly: it fires on 42 of the 112 blocks where a finetune would have helped. The parent's accuracy on the previous 24 trials predicts the effect better than the gate's inputs (Spearman −0.24, p 0.001).

## 2026-10-28 (offline analysis: step 0b and F1b; docs)

Plan: [`plan_finetune_evaluation.md`](plan_finetune_evaluation.md) ("Later: F1b and F2"). Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_f1b.py` 15/15. No online code changed. Main set sub01 + sub05 (61 finetunes, 5 seeds each); the sub02–sub04 extension is partial and not reported.

- **Step 0b, retraining check**: [`step0b_reproduce.py`](../python/analysis/finetune_eval/step0b_reproduce.py) rebuilds each model's replay buffer block by block from the original `data_*.pt` and retrains every saved finetune from its parent with the online settings ([`retrain_common.py`](../python/analysis/finetune_eval/retrain_common.py)). Pass: median vote agreement with the saved child 0.892 vs 0.879 between seeds (next 48 trials). Output `python/analysis/results/finetune_eval/f1b/step0b/`.
- **F1b, finetunes on the H4-correct cut**: [`f1b_variants.py`](../python/analysis/finetune_eval/f1b_variants.py) retrains each finetune on trials re-cut with the run's measured lag, in three variants: V0 (online training as is), V1 (whole held-out trials, parent kept if no epoch beats it), V2 (validate on the next block, accept only if not worse). [`f1b_analyze.py`](../python/analysis/finetune_eval/f1b_analyze.py) and [`f1b_figures.py`](../python/analysis/finetune_eval/f1b_figures.py) write `python/analysis/results/finetune_eval/f1b/` (`summary.txt`, figures).
- **Results** (child − parent on the next 48 trials, A+B): saved finetunes +1.4 pp (95% CI −0.1 to +3.1), V0 +2.9 pp (+1.6 to +4.3), V1 +1.0 pp, V2 +1.9 pp. H4 cost per update (V0 − saved) +1.5 pp (+0.2 to +2.8). V1 −1.9 pp and V2 −1.0 pp vs V0. Decision: keep the current training with the H4 fix; no validation change.
- **Docs**: [`known_issues.md`](known_issues.md) gets a "Fixed issues" section; H4 moved there with the measured cost; H3 gets the F1b test result (stays open).

## 2026-10-27 (later: learning rate, ab_blocks names, offline analyses F1 and cut comparison)

Tests: `test_cut_compare.py` 9/9, `test_finetune_eval.py` 11/11 (VRBCIenv interpreter).

- **Learning rate without the hidden ×2**: `online_adaptation.learning_rate` in [`config.json`](../python/config.json) 0.001 → 0.002, and [`OnlineCalibrationTrainer.train`](../python/main/EEG/MI_train.py) uses it as is (was `online_lr * 2.0`). Same effective rate as before. Fallback in [`config.py`](../python/main/Utils/config.py) 1e-3 → 2e-3.
- **ab_blocks.csv checkpoint names**: [`EEGFineTunePipeline._log_block`](../python/main/EEG/EEG_Train.py) writes the checkpoint file name instead of the full path; [`cut_compare/common.py`](../python/analysis/cut_compare/common.py) `Run` resolves names in the session's `checkpoints/` folder.
- **Three-cut comparison** ([`cut_compare/`](../python/analysis/cut_compare/)): online cut as recorded (~1–5 s, H4), intended 0–4 s, and 4 s ending at the vote, leave-one-run-out on sub01 ses1. Ending at the vote is −1.2 pp vs 0–4 s (CI −2.7 to +0.3): keep 0–4 s (M2 note in `known_issues.md`).
- **F1 chain experiment and checkpoint × trial overview** ([`finetune_eval/`](../python/analysis/finetune_eval/)): `step0a_sessions.py` (lag search per run), `trial_table.py` (offline Unity vote of every checkpoint on every trial), `f1_analyze.py`, `f1_figures.py`. Each saved finetune vs its parent on later trials (next 48): sub01 A +0.1 pp, sub01 B +3.0 pp, sub05 B +2.3 pp. sub02–sub04 failed the 95% prediction-reproduction gate and are reported separately. Output `python/analysis/results/finetune_eval/`.
- **Docs**: [`plan_finetune_evaluation.md`](plan_finetune_evaluation.md) rewritten (5 sessions, F1 + overview, F1b / F2 design); handoff note updated for the learning rate.

## 2026-10-27 (H4 fix: EEG file start time = first sample)

Check: `python python/tests/test_eeg_reader_timing.py` 5/5. The end-to-end test runs the real reader against a local LSL stream (32 ch, 500 Hz, 50-sample chunks stamped 0.1 s before push): `Record datetime + Timestamp` matches each sample's true Unix time within 0.57 ms max over 1250 rows. The same test on the old code is off by 961 ms. All other test files pass (`test_parallel_finetune` 31/31, `test_session_log` 2/2, `test_cut_compare` 8/8, `test_errp_analysis` 11/11). Not yet checked with the real amplifier.

- **Connect first**: [`CygnusEEGReader.read_eeg`](../python/main/EEG/CygnusEEGReader.py) connects to LSL (`setup_lsl_inlet`, then `inlet.open_stream`) before creating the CSV, and reads `inlet.time_correction()` (0.0 with a WARNING if it fails).
- **Start time from the first sample**: the CSV is created when the first sample arrives, with `Record datetime = fsample_ts = first_ts_lsl + time_correction + (time.time() − local_clock())`. Row `Timestamp` is unchanged (`ts − first_ts_lsl`), so Unix time of a row = `Record datetime + Timestamp`, and trial cuts `START − Record datetime` land on the right samples. One INFO line per run prints `fsample_ts`, the time correction and the arrival delay.
- **Header format**: `Record datetime` is always written with 6 microsecond digits (`str(datetime)` dropped them at exactly 0, which the readers can't parse). Other header lines and the row format are unchanged; readers unchanged.
- **Simulated mode** (configured or fallback): unchanged; the file is created at the start with the current time.
- **No sample in a run**: the CSV is never created; [`readCsvFromPointer`](../python/main/Utils/file_pointer_reader.py) returns "no data" for a missing file instead of raising.
- **Existing recordings** are not changed and still need the per-run lag correction (H4 in [`known_issues.md`](known_issues.md)).

## 2026-10-20 (48 trials per song, `unity_noVR` only)

Plan: [`plan_48_trial_songs.md`](plan_48_trial_songs.md). Check: `python python/else/music_tools/extend_maps_to_48.py` gives OK for all 5 maps (240 notes, 48 groups of 5 by a Python port of `GroupNotesByRules`, median start-to-start 6.8-7.0 s, last note 339-354 s). Unity not compiled or run.

- **Songs**: calibration `ShriekAndOri`, run1 `ClimbingTheGinsoTree`, run2 `NowUseTheLight`, run3 `LumaPools`, run4 `OriAndTheBlindForest` go from 40 to 48 trials with the same trial timing (5 notes over ~3.0 s, ~3.7 s gap).
- **Map script**: new [`extend_maps_to_48.py`](../python/else/music_tools/extend_maps_to_48.py) writes `<map>_48.dat` beside each 40-trial map in `StreamingAssets/{Calibration,run1..run4}` (originals unchanged).
- **Song assets**: `file_names[0]` in the 5 assets under `Assets/SO/Songs/` now points at the `_48.dat` maps.
- **Audio loop**: 48 trials end after the ~300 s audio, so [`BeatSaberInfoLoader.cs`](../unity_noVR/Assets/Script/BeatSaber/SongMapProcess/BeatSaberInfoLoader.cs#L22) gets `loop_audio` (default true), applied at [line 90](../unity_noVR/Assets/Script/BeatSaber/SongMapProcess/BeatSaberInfoLoader.cs#L90) before playback.
- **Not done here**: the "MI trial: 48" label in `SongSelectMenu.cs` was already edited in the working tree (that file also shows line-ending/encoding noise in git).

## 2026-10-19 (Unity: static sabers, charging feedback on the fixation bars, `unity_noVR` only)

Built in the Editor in the new scene `MI_v2.unity`; this entry was written on 2026-10-20 from the saved files. Unity not compiled or run from here, and no tests apply.

- **Static sabers**: new [`Static_Left_saber.mat` / `Static_Right_saber.mat`](../unity_noVR/Assets/Material/Saber/) (`_ColorUp` ≈ `_ColorDown`, so `_scale_range` no longer changes the look). In `MI_v2` the saber mesh `Cylinder.005` of each saber uses them; the originals `Left_saber.mat` / `Right_saber.mat` are untouched by design (`MI`, `MI_Cross`, `Lobby` still reference them).
- **Fixation charging**: the charging fill moved from the sabers to the two side bars of `env/fixation` in `MI_v2`. Cube (1) (left, x = -2) uses new [`Fixation_Left.mat`](../unity_noVR/Assets/Material/env/Fixation_Left.mat) (`_Direction` 1), Cube (3) (right, x = +2) uses new [`Fixation_Right.mat`](../unity_noVR/Assets/Material/env/Fixation_Right.mat) (`_Direction` -1), Cube (2) keeps `Line 2.mat`. Bar scale X is 4.
- **Shader**: new [`Fixation_Shader.shadergraph`](../unity_noVR/Assets/Material/Saber/Fixation_Shader.shadergraph), a copy of `GradientShader` that fills along local X: edge = `_scale_range / 0.5 - 0.5`, `Step(edge, X * _Direction)`, `Lerp(ColorUp, ColorDown, step)` to BaseColor; emission stays `_EmissionHDR`. Since a cube's local X runs from -0.5 to 0.5, the fill is 0-100% of the bar's length at `_scale_range` 0-0.5, whatever the scale. The original `GradientShader` is unchanged.
- **Controller**: `ScaleRangeController` on the TCP object in `MI_v2` is enabled and now points at `Fixation_Left` / `Fixation_Right` (no code change); `speedUp` / `speedDown` 0.2 / 0.2.
- **Side effects seen in git**: `Right_saber.mat` `_scale_range` 0.5 to 0.46951 and `Fixation_Right.mat` saved with `_scale_range` 0.5 (play-mode writes by the controller); reset to 0 before committing if a clean default is wanted. `BeatmapSpawner.cs` and `Lobby.unity` also show many changed lines; for `BeatmapSpawner.cs` the diff is only Chinese comments re-saved as UTF-8 (not checked for the other files).
- **Docs**: [`plan_finetune_evaluation.md`](plan_finetune_evaluation.md) (draft, whether online finetuning helps and whether the gate is right); not an implemented change.

## 2026-10-19 (ErrP analysis, offline)

Plan: [`plan_errp_analysis.md`](plan_errp_analysis.md). Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_errp_analysis.py` gives 11/11 passed (synthetic 32-ch CSV + log with an injected FCz negativity; VRBCIenv has no pytest). No online code changed.

- **Script**: [`errp_analysis.py`](../python/analysis/errp_analysis.py) tests whether wrong votes (`WRONG_CUT`) show an ErrP vs correct ones (`CUT`) on `sub01/ses1` runs 1-7 (alignment check, ERP + cluster/window tests, confound controls, leave-one-run-out decoding). Results in `python/analysis/results/errp/` (`summary.txt`, figures e1-e7).
- **Log parsing**: trial numbers restart inside a log (run1 has trials 0-47 twice), so a new trial opens at every `START`.
- **Tests**: [`test_errp_analysis.py`](../python/tests/test_errp_analysis.py).

## 2026-10-18 (docs only)

- **Known issues** moved from [`plan_ab_online_scoring_gating.md`](plan_ab_online_scoring_gating.md) to the new [`known_issues.md`](known_issues.md) (content unchanged); the plan links to it.

## 2026-10-16 (2026-10-15 recording bug fixes)

Plan: [`plan_ab_online_scoring_gating.md`](plan_ab_online_scoring_gating.md) ("Recording findings and fixes"). Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_parallel_finetune.py` gives 31/31 passed (27 before, 4 new). Replay of a copy of `run1/log_20261015_151841.txt` (start at line 144, read the first 157 lines, then the full file): the first read returns trials 0-3 complete with the pointer on the `Trial 4 START` line (156); the second returns trial 4 complete plus trials 5-47, none repeated. Unity not compiled or run.

- **Log pointer**: [`file_pointer_reader.py` `readLogFromPointer`](../python/main/Utils/file_pointer_reader.py#L64) holds the pointer on the START line of the last trial when it has no END yet.
- **Trials received in Lobby**: [`game_state.py` `LobbyState.update`](../python/main/game_state.py#L87) (clear flag + WARNING), new [`Game.skipLogToEnd`](../python/main/game_state.py#L306), called from [`MIState.start`](../python/main/game_state.py#L185) and [`CalibrationState.start`](../python/main/game_state.py#L134).
- **Connection WARNING**: [`TCPServer.py`](../python/main/Utils/TCPServer.py) ([`start_watchdog`](../python/main/Utils/TCPServer.py#L42), [`on_lsl_connected`](../python/main/Utils/TCPServer.py#L9), [`ever_connected`](../python/main/Utils/TCPServer.py#L29)), [`LSL.py`](../python/main/Utils/LSL.py#L19) (hook after `Connected to LSL stream`).
- **Unity connection handling (`unity_noVR` only)**: [`TCP_Client.cs`](../unity_noVR/Assets/Script/TCP/TCP_Client.cs) (retry loop, pending messages, disconnect detection and reconnect, close on [`OnDestroy`](../unity_noVR/Assets/Script/TCP/TCP_Client.cs#L263)).
- **Status label**: [`TCP_Client.cs` `CreateStatusLabel`](../unity_noVR/Assets/Script/TCP/TCP_Client.cs#L347) (code-created top-right canvas, circle icon, TMP text).
- **AutoSaber lock**: [`TCP_Client.update_history`](../unity_noVR/Assets/Script/TCP/TCP_Client.cs#L252) and [`AutoSaber.cs`](../unity_noVR/Assets/Script/BeatSaber/Effect/AutoSaber.cs) (copy under lock, count outside).
- **Stage message crash**: [`GameManager.cs` `Start`](../unity_noVR/Assets/Script/Manager/GameManager.cs#L82) sends only if `(int)now_stage < Config.Stage.Length`.
- **Tests added** ([`test_parallel_finetune.py`](../python/tests/test_parallel_finetune.py)): [pointer late read](../python/tests/test_parallel_finetune.py#L778), [pointer abandoned trial](../python/tests/test_parallel_finetune.py#L796), [Lobby flag and log skip](../python/tests/test_parallel_finetune.py#L808), [TCP watchdog](../python/tests/test_parallel_finetune.py#L845).
- **Docs**: [plan](plan_ab_online_scoring_gating.md) (known issues, findings section), this entry, [README](../README.md) section 4 (start order, WARNINGs).

## 2026-10-15 (log verification, docs only)

Checked `real_time_data/sub01/ses1` runs 1 to 6 against the plan; no code changes. Everything matched (details in the plan's "Log verification" section). Finetune time growth (2.5 s to 9-14 s) recorded in known issues. Unity asset changes left uncommitted.

## 2026-10-14 (review fixes)

Tests: with the VRBCIenv interpreter, `python python/tests/test_parallel_finetune.py` gives 27/27 passed (24 before, 3 new, 2 existing adjusted). Unity not compiled or run.

- **Calibration song trigger (High)**: Unity sends `Calibration` and then `MI` right away, so the stage string was already `MI` during the calibration song and `MODE: Static` never triggered finetuning. New [`global_value.is_calibration_run`](../python/main/Utils/global_value.py#L48) is set when the `Calibration` stage message arrives ([`UnityMarkerReader.process_message`](../python/main/Utils/UnityMarkerReader.py#L69)), reset in `reset_run_state()`, used by [`should_train_after`](../python/main/Utils/UnityMarkerReader.py#L147). Test replays Calibration, MI, START with `MODE: Static` and ENDs 0-3; and checks no trigger without the Calibration message.
- **No swap when nothing changed**: [`EEGFineTunePipeline.models_changed`](../python/main/EEG/EEG_Train.py#L320) (any model trained or live model changed by [`_decide_live`](../python/main/EEG/EEG_Train.py#L412)); [`Game.swap_in_new_models`](../python/main/game_state.py#L243) returns early otherwise (no vote flag wait, no reload, `swap_time` stays empty in `ab_blocks.csv`).
- **Duplicate import** of `trial_scoring` removed from [`game_state.py`](../python/main/game_state.py).
- **predictions.csv robustness**: new [`Game.dump_predictions()`](../python/main/game_state.py#L256) called after `run_calibration` in `MIState.update` and `CalibrationState.update`, in [`go_to_training`](../python/main/game_state.py#L40), and in [`go_to_lobby`](../python/main/game_state.py#L53). The file is still rewritten completely from `run_start_time`. The in-memory log is still capped at 60000 entries per model.
- **`--start_from subject` visibility**: [`setup_args`](../python/main_start.py#L61) prints the source folder of the A and B start checkpoints and a WARNING when they differ; argparse help and README section 4 document it. Behaviour unchanged (A and B resolved independently).
- **[`create_MInp.py`](../python/else/preprocessing/create_MInp.py)**: `--success_cut_count` (default 1; use 5 for old logs) replaces the hard-coded constant ([`DEFAULT_SUCCESS_CUT_COUNT`](../python/else/preprocessing/create_MInp.py#L25)); threaded through `process_data_dir`, `EEGSelfDataLoader`, `EEGDataLoader`. [`pipeline.py`](../python/else/pipeline.py#L59) got the same option and passes it on; existing callers keep the default.

## 2026-10-14: Unity-based scoring, per-model finetune gate, WRONG_CUT, per-subject checkpoints

Plan: `docs/plan_ab_online_scoring_gating.md`. Branch `ab-online-scoring-gating`. Tests: `C:\Users\aiden\anaconda3\envs\VRBCIenv\python.exe python/tests/test_parallel_finetune.py` gives 24/24 passed. Unity changes are not compiled or run.

- **WRONG_CUT log line (Unity, `unity_noVR` only)**: [`TimeLogger.cs`](../unity_noVR/Assets/Script/FileProcess/TimeLogger.cs#L82) ([`LogType.WrongCut`](../unity_noVR/Assets/Script/FileProcess/TimeLogger.cs#L10), writes `Trial N WRONG_CUT: <ts>`), [`AutoSaber.cs`](../unity_noVR/Assets/Script/BeatSaber/Effect/AutoSaber.cs#L105) (log call before both `wrong_hit += 1; break;`, second at [line 115](../unity_noVR/Assets/Script/BeatSaber/Effect/AutoSaber.cs#L115)).
- **Log parsing accepts WRONG_CUT**: [`UnityMarkerReader.py`](../python/main/Utils/UnityMarkerReader.py#L97), [`file_pointer_reader.py`](../python/main/Utils/file_pointer_reader.py#L78), [`data_process_np.py`](../python/main/EEG/data_process_np.py#L48), [`create_MInp.py`](../python/else/preprocessing/create_MInp.py#L65). Without this the line was dropped from the run log.
- **Unity-based scoring**: [`trial_scoring.py` `score_block`](../python/main/Utils/trial_scoring.py#L83) now returns `(scores, per_trial)`. Vote time is the CUT / WRONG_CUT timestamp (fallback END minus 0.70 s); the broadcasting model gets Unity's result, the other model gets the replica vote at that time. `AT` on END lines is the vote time. `prediction_log_offset_s` 0.47 to 0.70 ([`config.py`](../python/main/Utils/config.py#L88), [`config.json`](../python/config.json)). Whole-trial vote no longer used online ([`window_vote`](../python/main/Utils/trial_scoring.py#L40) kept).
- **Broadcasting model tracking**: [`global_value.py`](../python/main/Utils/global_value.py#L56) (`broadcast_model`, `trial_live`, [`reset_run_state`](../python/main/Utils/global_value.py#L65)), set in [`Game.reload_predictors`](../python/main/game_state.py#L234).
- **Python-side trigger**: [`UnityMarkerReader.should_train_after`](../python/main/Utils/UnityMarkerReader.py#L147); every `trial_train_interval`-th END when `MODE` is known and (Adaptive or Calibration song); Unity's own calibration_start is ignored then; legacy behaviour when no `MODE`.
- **Per-model finetune gate**: [`EEG_Train.py` `_gates`](../python/main/EEG/EEG_Train.py#L382) (at least one wrong trial in the block and run accuracy below `finetune_acc_threshold` 0.75; counters reset when `runCount` changes). Both models always add the block to their own buffer.
- **ReplayBuffer split from training**: [`MI_train.py`](../python/main/EEG/MI_train.py) new [`ReplayBuffer`](../python/main/EEG/MI_train.py#L219); [`OnlineCalibrationTrainer.train(train_set, val_set)`](../python/main/EEG/MI_train.py#L298) trains only. Removed `global_value.replay_buffer` / `replay_buffer_val`; deleted `python/else/pretraining/phase2_calibration_sim.py`.
- **Failure weighting**: `success_cut_count` (new key, 1; [`config.py`](../python/main/Utils/config.py#L101)) and WRONG_CUT in `data_process_np.py` / `create_MInp.py`; `trial_ids` stored in `data_*.pt` ([`game_state.py`](../python/main/game_state.py), [`EEGDataLoader.get_trial_ids_np`](../python/main/EEG/data_process_np.py#L155)) and kept aligned through `arrange_by_label`; the non-broadcasting model's failure flag is "its replica vote was wrong" ([`EEG_Train._failures_per_model`](../python/main/EEG/EEG_Train.py#L396)).
- **Vote flag and swap**: [`trial_scoring`](../python/main/Utils/trial_scoring.py#L120) (`on_trial_start`, `on_trial_vote`, `on_trial_end`, [`vote_flag_on`](../python/main/Utils/trial_scoring.py#L139), [`wait_vote_flag_off`](../python/main/Utils/trial_scoring.py#L144)), new keys [`vote_offset_s`](../python/main/Utils/config.py#L110) (4.25), [`swap_guard_s`](../python/main/Utils/config.py#L111) (1.5); [`Game.swap_in_new_models`](../python/main/game_state.py#L243) waits for the flag (3 s timeout) before `reload_predictors`.
- **ab_blocks.csv**: columns `ft_A, ft_B, ft_seconds, swap_time` appended (existing positions unchanged); [`EEGFineTunePipeline.record_swap`](../python/main/EEG/EEG_Train.py#L445) fills `swap_time`.
- **predictions.csv**: [`trial_scoring.dump_predictions`](../python/main/Utils/trial_scoring.py#L154), written when a run ends (`go_to_lobby`).
- **Checkpoints**: finetuned `cA_NNN` / `cB_NNN` go to `real_time_data/sub{S}/ses{N}/checkpoints/` ([`config.getSessionCheckpointDir`](../python/main/Utils/config.py#L152)); [`get_next_version_path`](../python/main/Utils/some_functions.py#L27) is highest + 1, first file 001. New [`--start_from session|base|subject`](../python/main_start.py#L68) in [`setup_args()`](../python/main_start.py#L61) through [`resolve_start_checkpoint`](../python/main/Utils/some_functions.py#L38).
- **Docs and tests**: [README](../README.md) section 4 rewritten; [`test_parallel_finetune.py`](../python/tests/test_parallel_finetune.py) now 24 tests (was 10), covering scoring, gate matrix, streak, vote flag, swap wait, `--start_from`, numbering, `predictions.csv`, legacy path, failure rule, `trial_ids`, per-model weights.
- **Replay check** on `real_time_data/sub01/ses1/run1` and `run2` logs: CUT counts 23 / 16 equal the live results from `score_block`.

## 2026-10-14 (first commit of this branch): earlier changes in this work

- **`torch.load(..., weights_only=False)`** in the 6 calls in [`python/main`](../python/main) that read `.pt` / checkpoint files with numpy arrays (needed with PyTorch 2.6 and later).
- **`MODE` on START lines**: Unity writes `MODE: Adaptive|Static` on `Trial N START` ([`TimeLogger.cs`](../unity_noVR/Assets/Script/FileProcess/TimeLogger.cs#L80)); Python keeps it in [`global_value.run_mode`](../python/main/Utils/global_value.py#L49) and writes a `mode` column in `run{N}/ab_blocks.csv`.
- **`--subject` / `--session`**: run folders are `real_time_data/sub{S}/ses{N}/run{k}`; run numbering continues in the same session after a Python restart.
- **`--start_model`**: which model controls the game first when `--live_model auto`.
- **`setup_args()`** in [`main_start.py`](../python/main_start.py#L61) holds all command line arguments.
- **README replay buffer numbers**: 384 windows per class, validation cap 153 per class (40%).
