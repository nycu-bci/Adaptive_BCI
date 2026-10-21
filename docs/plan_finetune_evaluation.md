# Plan: does online finetuning help, and is the gate right?

Status: draft for approval, 2026-10-19. Comes before the H1 switching work (`docs/known_issues.md`), because switching compares two models that finetuning keeps changing.

## Why first
- In sub01 ses1 (2026-10-15), A finetuned in 31 of 85 blocks and B in 20 (`ab_blocks.csv`, `ft_A` / `ft_B`). In runs 3, 4 and 6, A changed in 7, 6 and 8 of 12 blocks.
- A finetuned more and scored lower, but that proves nothing: the gate only fires after bad blocks, so finetuned blocks are bad by selection (regression to the mean).
- If finetuning doesn't help, "which model is better" mostly reflects finetune history, and the switching question changes.

## Questions
| ID | Question | Needs |
|---|---|---|
| F1 | Does one finetune make the model better on the trials that come after it? | Saved checkpoints only |
| F2 | Does the gate fire when a finetune would help, and stay off when it wouldn't? | F1 + offline retraining |

Not in this plan:
- Whether gated finetuning beats finetuning every block or never: that is the system's research question, answered by the subject study, not offline on one session.
- Validation-based epoch choice (H3), finetune time (M1), the 4 s cut (M2): later.

## What exists (checked 2026-10-19)
- Checkpoints: `checkpoints/cA_001…cA_031`, `cB_001…cB_020`; bases `python/main/EEG/checkpoint_main/cA_000`, `cB_000`.
- Per block: `run{N}/data_*.pt` (`x_data` trial × channel × sample, `y_data`, `failures`, `trial_ids`); 13 files in run 1, 12 in runs 2–7.
- Per run: the continuous EEG (`eeg_record_*.csv`, 500 Hz, 32 channels), the log (START / CUT / WRONG_CUT / END with `AT:` vote time), `predictions.csv`, `ab_blocks.csv` (checkpoint per block and `swap_time` when new weights went live).
- Run 8 has only a log and an EEG file (no blocks); not used.
- The EEG file header says "Simulating Cygnus / Simulating Device ID", but the signal is real EEG (confirmed by the experimenter, 2026-10-19); the header is the recorder's.

## Measure
Primary: **Unity's vote, recomputed offline** for any checkpoint. For each trial and checkpoint, predict the 100 one-second windows that end at the logged prediction times before the vote (`AT`), with the online preprocessing (bandpass + common average, `EEGPrediction.predict_loop`). Then apply Unity's weighted vote. This gives right/wrong per trial, the thing the subject experiences.
Secondary:
- **Window accuracy** (the training view): each trial's first 4 s (`data_*.pt`) cut into 16 windows of 1 s, stride 0.2 s, exactly as for training. Each window is scored on its own, with no voting; the trial's score is the share of its 16 windows that are correct. Tests use one score per trial, because the 16 windows overlap.
- The vote margin (graded, `graded_scores.py`).

## Step 0: reproduction checks (gate the rest)
| Check | How | Pass |
|---|---|---|
| 0a. Offline prediction matches online | Re-predict every run with the checkpoint that was live at each moment (from `ab_blocks.csv` + `swap_time`); compare with `predictions.csv` | ≥ 95% of predictions and ≥ 98% of votes identical |
| 0b. Offline retraining matches the saved chain | Rebuild each model's replay buffer from the `data_*.pt` files in order (every block is added, trained or not), retrain each saved finetune from its parent checkpoint, compare with the saved child on later trials | Vote agreement with the saved child ≥ the agreement between two seeds of the retrain |
| 0c. Training noise | Retrain the same finetune with 5 seeds | Reported, not pass/fail: the spread is the noise floor any finetune effect must beat |

If 0a fails, fix the alignment first (EEG ↔ log clock, channel order). If 0b fails, F1 still stands (it only uses saved checkpoints) but F2 becomes approximate, and the report says so.

## F1: effect of one finetune (saved checkpoints)
- For every finetune k of model M (51 in total), compare parent (`c{M}_{k−1}`) and child (`c{M}_k`) on the **same trials after the finetune, which neither trained on**.
- Window W1 (primary): the trials the child actually served, from its `swap_time` to the next swap of M. These windows don't overlap, so pooling them is valid.
- Window W2: the next 48 trials, same for every finetune (overlaps, so use a bootstrap clustered by run).
- Analysis, per model and pooled:
  - McNemar / exact sign test on trials where parent and child votes disagree;
  - accuracy change (child − parent) with 95% CI;
  - share of finetunes that made the model worse on W2, compared with the 0c seed spread.
- This is the "skip this one update?" question. Because both are judged on the same future trials, the selection bias above does not apply.

## F2: is the gate firing at the right time?
- For every block (fired or not), retrain a counterfactual finetune at that block, starting from the checkpoint the model actually had then and the replay buffer as it was. Same training code and settings as online (4 epochs, Adam lr × 2, batch 8, failed-trial weight 2, replay buffer FIFO), 5 seeds.
- Measure its F1 effect on W2 (the next 48 trials), against the model without that finetune.
- Then ask:
  - When the gate fired, how often did the finetune help?
  - When it didn't fire, how often would one have helped?
  - Do the gate's inputs (block errors, run accuracy, buffer size, model) predict the effect?
- Output: a 2 × 2 table (fired / not × helped / not) and the effect as a function of run accuracy.

## Limits to state in the report
- **One subject, one session.** Results are exploratory. ses1 was already used to explore switching. Any rule or threshold chosen here needs a new session to confirm.
- **Closed loop.** The subject saw A's output (A was live all session). Offline finetunes can't show how the subject would have reacted to other feedback.
- **Few trials.** About 384 trials and 51 finetunes. Expect wide confidence intervals; report them, not just p-values.

## Deliverables
- `python/analysis/finetune_eval/`: shared loading and offline prediction, `step0_reproduce.py`, `f1_single_update.py`, `f2_gate.py`. Each has a run command at the top.
- Tests in `python/tests/` for the offline vote, the swap timeline and the buffer rebuild.
- Results in `python/results/finetune_eval/` (figures, `summary.txt`, per-trial CSV).
- Write-up in `docs/` with the answer to F1–F2 and what it means for the gate and for H1.

## Order and stop points
1. Step 0. **Stop and report** if 0a or 0b fail.
2. F1. **Stop and report**: if a finetune doesn't help on average, F2 is about how to fix finetuning, and we re-plan.
3. F2.
