# Handoff: ridge team (ridge comparison + calibration-data efficiency)

Two tasks, both built on the TCN team's shared code so results line up with the TCN:

1. **Ridge comparison:** score ridge with the same calibration methods, days, and data as the TCN.
2. **Calibration-data efficiency:** test how little new-day data each method needs.

All shared code is in `TCN/`. Run commands from the repo root (see the README's "How to run final results" for setup and data).

---

## 1. Ridge comparison

**Goal:** a fair ridge vs. TCN table. Both models must use the same test days, the same first minute for calibration, and the same rest-of-day for scoring.

**Result we need:** ridge scores for each method on M1, M2, and H1, in the same format as the TCN results.

| Method | What it does | Ridge version |
| --- | --- | --- |
| No calibration | Model as trained | `calibrate()` |
| Output correction | Small fix on the outputs | `calibrate()` |
| Anchored refit | Refit the weights, kept close to the originals | `calibrate()` |
| Channel normalization | Rescale each electrode with the new day's stats (no labels) | New stats, then `calibrate()` again |
| Weighted recalibration | Retrain with the new day's minute counted many times | `Ridge.fit(..., sample_weight=...)` |
| Latent-factor alignment | Realign drifted inputs to the training days | New; see below |

Full fine-tuning does not apply: ridge has one layer, so anchored refit already retrains the whole model.

### Steps (for each task and each test day)

1. **Get the days:** `make_rolling_splits` (`TCN/cross_day_tcn.py`) gives train days and the test day, same as the TCN.
2. **Load the data:** `load_sessions` (`TCN/train_refactored.py`), same smoothing as the TCN.
3. **Build inputs:** `Windows` (`TCN/data_long.py`) gives the same rows as the TCN; flatten each window for ridge.
4. **Fit ridge** on the training days and predict the test day.
5. **Score:** `calibration_split` and `calibrate` (`TCN/adaptations.py`) return all three main scores.
6. **Collect:** one dict of scores per test day; `summarize` (`TCN/multiseed_calibration.py`) turns them into the results table.

### Example (one test day)

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from TCN.train_refactored import compute_stats
from TCN.data_long import Windows
from TCN.adaptations import calibration_split, calibrate, channel_normalization_stats
from TCN.cross_day_tcn import CALIBRATION_BINS

HISTORY = 6     # ridge's choice: 5 past bins + current; state it in the report
ALPHA = 1.0     # ridge's choice

def flatten(sessions, x_mean, x_scale):
    """Ridge inputs from the same rows the TCN uses; targets stay in raw units."""
    ds = Windows(sessions, x_mean, x_scale, 0.0, 1.0, HISTORY)
    X = np.stack([ds[i][0].numpy().ravel() for i in range(len(ds))])
    Y = np.stack([ds[i][1].numpy() for i in range(len(ds))])
    return X, Y, ds.index

# train, test = load_sessions(...) for the training days and the test day
x_mean, x_scale, _, _ = compute_stats(train)
X_train, Y_train, _ = flatten(train, x_mean, x_scale)
X_test, Y_test, index = flatten(test, x_mean, x_scale)
cal, scored = calibration_split(index, CALIBRATION_BINS)

# no calibration, output correction, anchored refit
model = Ridge(alpha=ALPHA).fit(X_train, Y_train)
scores = calibrate(model.predict(X_test), Y_test, X_test, cal, scored, model.coef_.T, model.intercept_)

# channel normalization: same model, inputs rescaled with the new day's first minute
new_mean, new_scale = channel_normalization_stats(test[0][0][:CALIBRATION_BINS], x_mean, x_scale)
X_norm, _, _ = flatten(test, new_mean, new_scale)
norm = calibrate(model.predict(X_norm), Y_test, X_norm, cal, scored, model.coef_.T, model.intercept_)
scores.update({f"norm_{k}": v for k, v in norm.items()})

# weighted recalibration: retrain with the calibration minute weighted up (same rule as the TCN)
omega = max(1, round(0.25 * len(X_train) / (0.75 * cal.sum())))
weights = np.r_[np.ones(len(X_train)), np.full(cal.sum(), omega)]
weighted = Ridge(alpha=ALPHA).fit(np.vstack([X_train, X_test[cal]]), np.vstack([Y_train, Y_test[cal]]),
                                  sample_weight=weights)
scores["weighted"] = float(r2_score(Y_test[scored], weighted.predict(X_test)[scored],
                                    multioutput="variance_weighted"))
```

### Latent-factor alignment (last method from the proposal)

Same pattern as normalization: change the test-day inputs, keep the model, then score with `calibrate`.

1. Transform the test-day inputs so they line up with the training days (factor analysis + Procrustes, per the proposal).
2. Predict with the unchanged ridge model.
3. Score with `calibrate(...)` and save the keys with an `align_` prefix.

### Good to know

- Ridge has no randomness, so one run per test day is enough. Pass `{0: [scores_day1, scores_day2, ...]}` to `summarize` (add `calibration_day` to each dict).
- Ridge works in raw units, so its best anchored-refit λ may be large. If `anchored_lambda` is often `1000000` (the top of the grid), widen `LAMBDAS` in `TCN/adaptations.py`.

---

## 2. Calibration-data efficiency

**Goal:** show how little new-day data each method needs, which is FALCON's main question.

**Result we need:**

- **Main:** R² for each method when calibrating with the first **5, 15, 30, and 60 seconds** of a new day, on M1, M2, and H1, for both models. One line per method on an R² vs. seconds plot.
- **Extra (M1 only):** the same with the first **2, 5, and 10 trials**, which is how the proposal phrased it.

**Who:** Bo runs ridge and makes the combined plot; Long runs the TCN side (it needs a small change in the TCN scoring code).

**Why seconds for the main result:** trial length differs a lot by task, so a fixed trial count means very different amounts of data:

| Task | Typical trial | 10 trials ≈ |
| --- | --- | --- |
| M1 | ~2.6 s | ~51 s |
| M2 | ~1.2 s | ~13 s |
| H1 | ~16 s | ~157 s (more than our current minute) |

On M1, 2, 5, and 10 trials (about 8, 24, and 51 s) all fit inside the minute, so the trial version maps cleanly there. Suggested report wording: "We planned 2/5/10 reaches, but trial length varies about 13x across tasks, so we measured calibration data in seconds, and report the reach-based version for M1."

### Measure trial length yourself

The table comes from one file per task. To check other days, measure it from any file:

```python
import numpy as np
from falcon_challenge.config import FalconTask
from falcon_challenge.dataloaders import load_nwb

x, y, trial_change, mask = load_nwb(path, dataset=FalconTask["m1"])   # "m1", "m2", or "h1"
starts = np.flatnonzero(trial_change)               # bin where each trial begins
lengths = np.diff(starts) * 0.02                    # seconds per trial (20 ms bins)
print(f"{len(starts)} trials, typical length {np.median(lengths):.1f} s")
```

### How: windows in seconds

Only the calibration window changes. The scored rows stay fixed (action bins after the first 60 seconds), so every window is graded on the same data. Action bins between the end of a shorter window and 60 seconds are left out of both.

```python
from TCN.adaptations import calibration_split, calibrate

_, scored = calibration_split(index, 3000)                  # fixed test rows (after 60 s)
for bins in (250, 750, 1500, 3000):                         # 5, 15, 30, 60 seconds (20 ms bins)
    cal, _ = calibration_split(index, bins)
    scores = calibrate(pred, target, features, cal, scored, W_old, b_old)
    # norm_* methods: compute normalization stats from x[:bins], not x[:3000]
    # weighted recalibration: use X_test[cal] for the extra calibration rows
```

Seconds to bins: divide by 0.02 (30 s = 1,500 bins).

### How: windows in trials (M1 extra)

FALCON's loader already marks where each trial starts:

```python
x, y, trial_change, mask = load_nwb(path, dataset=FalconTask["m1"])
trial_id = np.cumsum(trial_change)                 # 1 = first trial, 2 = second, ...
in_first_n = (trial_id >= 1) & (trial_id <= N)     # bins inside the first N trials
```

Mark as calibration only the action bins in `in_first_n` in the first test-day file, keep the scored rows as above, and score with `calibrate`. Our shared loader drops `trial_change`, so read it with a small helper of your own rather than changing `load_session`.
