# Handoff: EvalAI submission (submit what we have today)

**Goal:** get an official held-out score for the TCN. It's the only result in the report that wasn't tuned on our own development days, so it's the most important number we have.

**What to submit (two rounds):**

1. **First: TCN with channel normalization + anchored refit**, for M1, M2, and H1. Simplest and nearly instant to calibrate, so it's the safe way to get the pipeline working. If time is short, M1 first.
2. **Then, if time allows: TCN with channel normalization + full fine-tuning.** Our final runs show it's best on M1 and H1 and about 0.04 better than round 1 on M2 and H1. The held-out calibration files are public, so prepare one fine-tuned model per held-out day ahead of time and ship them in the container; nothing trains during evaluation.

Final results behind this choice: README, "12/02/2026 Final findings."

**What to record for the report** (TCN, and ridge if possible):

| Metric | What it is | Where it comes from |
| --- | --- | --- |
| Held-in R² | Score on days like the training days | FALCON evaluator |
| Held-out R² | Score on new days | FALCON evaluator / EvalAI |
| Stability gap | Held-in R² minus held-out R² (smaller = holds up better across days) | Subtract the two |
| Normalized latency | Processing time ÷ data duration (1 or less = real-time) | FALCON local evaluator reports it |

The ridge team's `Ridge regression/results.md` already has ridge's held-in R² and normalized latency from the local evaluator, so the same columns for the TCN make a direct comparison.

---

## Where to look

1. **Setup and data:** README, "How to run final results."
2. **Model settings:** `TCN/configs.py` (hidden 32, dropout 0.3, weight decay 1e-3, EMA smoothing). Use **2 epochs**: the epoch-selection runs chose 2 for most test days.
3. **Training code:** `training_checkpoints` in `TCN/nested_duration.py` trains for a fixed number of epochs and returns the model and its normalization stats.
4. **Calibration code:** `TCN/adaptations.py`.
5. **Submission format:** the official FALCON repo (https://github.com/snel-repo/falcon-challenge), which has the decoder template, Docker instructions, and the local evaluator.

## How it fits together

1. **Train** one TCN per task on all held-in days (calibration and minival files) for 2 epochs. Save the model and its stats.
2. **Calibrate for each held-out day**, using that day's calibration file:
   - **Normalization:** `channel_normalization_stats` gives new per-channel stats from the calibration data. Use them in place of the training stats for that day's inputs.
   - **Anchored refit:** with normalization on, run the model on the calibration data, then `choose_lambda` + `anchored_refit` give a new output layer for that day.
   - **Round 2 instead of the refit:** `finetune` in `TCN/tcn_adaptations.py` retrains the whole network on that day's calibration data (with the new stats) and returns a model for that day.
3. **Package** the trained model plus each day's stats and output layer (round 2: each day's fine-tuned model) in FALCON's decoder template, so the decoder applies the right ones when the evaluator starts each held-out day. Check FALCON's README for exactly how held-out days are identified to the decoder and how their calibration data may be used.
4. **Test locally** with FALCON's evaluator first. It reports held-in R², held-out R² (on the public split), and normalized latency, and catches packaging errors before EvalAI.
5. **Submit** to EvalAI and record the scores above.

If calibration in the container gets complicated, a first submission without it (plain trained TCN) is still useful: it confirms the pipeline works, and calibration can follow in a second submission.
