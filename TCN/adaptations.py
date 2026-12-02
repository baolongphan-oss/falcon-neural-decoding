import time
import numpy as np
from sklearn.metrics import r2_score
from sklearn.linear_model import Ridge

LAMBDAS = (0.1, 1, 10, 100, 1000, 10000, 10**5, 10**6)
SPLIT = 0.7
CALIBRATION_BINS = 3000    # first minute (3000 x 20ms)
CORRECTION_ALPHA = 100.0    # ridge penalty for output correction (same as ridge team)


def anchored_refit(H, Y, W_old, b_old, lam):
    """
    H: (n, 64) features, Y: (n, 16) targets in standardized units
    W_old: head weights transposed (64, 16), b_old: (16,)
    """
    # add a column of ones to H, stack b_old under W_old  -> handles the bias
    col_of_ones = np.ones((len(H), 1))
    # add the column of ones at the far right
    H1 = np.hstack([H, col_of_ones]) # gives shape (n, 65)
    # add the bias as a row under W_old
    W1_old = np.vstack([W_old, b_old])

    # W = solve(HᵀH + λI, HᵀY + λW_old)
    # A: how the features relate to each other, 
    # plus λI = stiffness (bigger λ resists change more)
    A = H1.T @ H1 + lam * np.identity(H1.shape[1]) # shape (65, 65)
    # B: the pulls on W. HᵀY pulls toward fitting the new day; 
    # λW_old pulls back to the old head
    B = H1.T @ Y + lam * W1_old # shape (65, 16)
    # find the W that balances both pulls 
    # solve A·W = B
    W1 = np.linalg.solve(A, B)

    # return the new weights and bias
    return W1[:-1], W1[-1]


def choose_lambda(H, Y, W_old, b_old, lams=LAMBDAS):
    """
    Pick λ from LAMBDAS:

    Fit on the first 70% of the calibration rows and score on the last 30%. 
    Split by time, not randomly, because neighboring bins look almost the same after smoothing, 
    so a random split would leak information.
    Keep the λ with the best R², 
    returns the best λ; caller then refits on all calibration rows.
    """
    cut = int(SPLIT * len(H))
    H_fit, Y_fit = H[:cut], Y[:cut]
    H_check, Y_check = H[cut:], Y[cut:]

    best_r2 = -float('inf')
    best_lambda = None
    for lambda_val in lams:
        W, b = anchored_refit(H_fit, Y_fit, W_old, b_old, lambda_val)
        pred = H_check @ W + b 
        r2 = r2_score(Y_check, pred, multioutput="variance_weighted")
        if r2 > best_r2:
            best_r2 = r2 
            best_lambda = lambda_val
    return best_lambda


def channel_normalization_stats(x_calibrated, x_mean_train, x_scale_train, min_ratio=0.1):
    """Channel normalization: rescale each electrode using its mean and spread from the
    new day's calibration minute (neural data only, no movement labels), so channels
    that drifted louder or quieter line up with what the model saw in training.

    Returns per-channel (x_mean, x_scale) to use in place of the training stats.
    """
    x_mean = x_calibrated.mean(axis=0, dtype=np.float64).astype(np.float32)
    x_scale = x_calibrated.std(axis=0, dtype=np.float64).astype(np.float32)
    
    # check for (silent) channels that barely fired in the calibration minute
    silent_channel_mask = x_scale < min_ratio * x_scale_train
    # if channel was silent, fall back to the training stats
    x_mean = np.where(silent_channel_mask, x_mean_train, x_mean)
    x_scale = np.where(silent_channel_mask, x_scale_train, x_scale)
    return x_mean, x_scale


def calibration_split(index, calibration_bins=CALIBRATION_BINS):
    """Split one test day's rows: first minute of the first session = calibration, the rest = scored.
    Only actual movement (masked bins) is included.
    R²: 1 = perfect, 0 = no better than guessing the average, < 0 = worse.
    """
    session_ids = np.array([s for s, _ in index])
    time_bins = np.array([t for _, t in index])
    # first minute of first session
    calibration_rows = (session_ids == 0) & (time_bins < calibration_bins)
    scored = ~calibration_rows
    if calibration_rows.sum() < 2:
        raise ValueError("Too few calibration bins")
    return calibration_rows, scored


def calibrate(pred, target, features, calibration_rows, scored,
              W_old, b_old, y_mean=0.0, y_scale=1.0):
    """Score the three methods on one test day, given the calibration/scored rows.

    Output correction: keep the model as is;
    learn its mistakes from the new day’s first minute
    and add a correction to every prediction afterward.

    Anchored refit: freeze the whole network except the last layer;
    retrain that layer on the new day’s first minute,
    staying close to the old version.

    """
    # 1) no calibration: the trained model as-is
    # how well does the model survive drift without any help
    no_calibration_r2 = r2_score(target[scored], pred[scored], multioutput="variance_weighted")

    # baseline adaptation method
    # 2) output correction: learn a small fix from calibration errors, apply (i.e. add) it to scored rows (predictions)
    base = pred[calibration_rows]
    residual = target[calibration_rows] - base
    correction = Ridge(alpha=CORRECTION_ALPHA).fit(base, residual)
    corr_preds = pred[scored] + correction.predict(pred[scored])
    output_correction_r2 = r2_score(target[scored], corr_preds, multioutput="variance_weighted")

    # proposed calibration methods
    # 3) anchored refit
    Y_cal = (target[calibration_rows] - y_mean) / y_scale
    H_cal = features[calibration_rows]
    start = time.perf_counter()
    lambda_val = choose_lambda(H_cal, Y_cal, W_old, b_old)
    W, b = anchored_refit(H_cal, Y_cal, W_old, b_old, lambda_val)
    anchored_duration = time.perf_counter() - start
    refit_pred = features[scored] @ W + b
    # convert values back to mV (for muscles data) for r^2 calculation
    refit_pred = refit_pred * y_scale + y_mean
    anchored_refit_r2 = r2_score(target[scored], refit_pred, multioutput="variance_weighted")

    return {
        "no_calibration": float(no_calibration_r2),
        "output_correction": float(output_correction_r2),
        "anchored_refit": float(anchored_refit_r2),
        "anchored_lambda": lambda_val,
        "anchored_seconds": anchored_duration,
        "calibration_bins": int(calibration_rows.sum()), # number of movement bins used to calibrate (x 20 ms = seconds of movement)
        "scored_bins": int(scored.sum()) # number of movement bins graded (rest of the day)
    }
