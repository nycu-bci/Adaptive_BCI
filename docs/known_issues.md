# Known issues

Open issues of the A/B online system, not fixed yet. Moved here from `docs/plan_ab_online_scoring_gating.md` on 2026-10-18; add new issues here and remove them when fixed (note the fix in `docs/CHANGELOG.md`).

- Switching is noisy: on 4-trial blocks, two chance-level models trigger a streak switch in about 13% of block pairs. A rolling window was considered and dropped because its window and margin are subjective choices.
- Training uses only the first 4 s of each trial (`data_process_np.py:98-99`), so the 0.25 s just before the vote is never trained on.
- Replay buffers start empty after a Python restart, so the first finetune of a resumed model trains on one block only.
- Validation data is mostly training data; each block trains 4 epochs over the whole buffer at lr 0.002.
- Both models were at or below chance in this test and agree on about 75% of votes, so no switching rule can be judged on it. The 2026-10-14 `sub01/ses1` runs did not use a real brain signal; the switching rule needs a real-signal run.
- Finetune time is only measured (`ft_seconds`), not reduced. In the 2026-10-14 test (`sub01/ses1`, runs 1, 2, 4, 5) it grew from 2.5 s (block 1) to 9–10 s, peak 13.86 s (run 4, block 27), against a 6 s trial cycle, so new weights load 1–2 trials late. Left for later (smaller buffer or fewer epochs).
- The main loop polls once a second, adding up to 1 s before each finetune starts.
- TCP messages have no framing; Unity drops merged prediction reads.
- No scoring in Static runs; the `unity/` (VR) copy is not changed.
- Disconnect panel during a song: Unity only shows the red top-right label (no panel); later.
- Vote with 0 or 1 predictions: Unity's `AutoSaber` picks left (0 predictions) or divides by zero (1 prediction, `n - 1`); Python's replica returns no vote.
- Unlocked reads of `valueHistory` in `LSLVisualizer.cs` and `ScaleRangeController.cs` (display only; an exception skips one frame). `Calibration.cs` is not referenced by any scene.
- TCP message framing (`00` merged reads, already listed above) also applies to the messages Unity sends after (re)connecting; they are spaced by 50 ms.
- With simulated EEG (`is_simulated_eeg`) Python never prints `Connected to LSL stream`, so the connection watchdog does not start.
