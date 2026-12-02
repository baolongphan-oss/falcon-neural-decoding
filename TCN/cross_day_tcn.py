"""Simulated new-day test for the TCN, mirroring cross_day_ridge.py.

For each test day: train on earlier held-in days, use the first minute of the
test day for calibration, and score the rest (no calibration vs. output correction).
Run from the folder above TCN: python -m TCN.cross_day_tcn
"""

from .configs import TASKS
from .adaptations import calibration_split, calibrate, channel_normalization_stats
from .train_refactored import train_model, load_sessions, BATCH_SIZE
from .data_long import Windows
from .tcn_adaptations import finetune
from pathlib import Path
import argparse
from datetime import datetime
import numpy as np
import os, json, torch, time
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score

# settings
TEST_DAYS = ("20120926", "20120927", "20120928")
CALIBRATION_BINS = 3000         # first minute (3000 x 20ms)
EPOCH_RUNS = int(os.environ.get("EPOCHS", 2))
VALIDATION = os.environ.get("VALIDATION", "minival")   # or "next_day"
# minival: early stopping checks held-out minutes of the training days (default; keeps all training days)
# next_day: early stopping checks a different, unseen earlier day (costs one training day; no gain on M1)
SMOOTHING = os.environ.get("SMOOTHING", "ema")     # or "falcon"
# applied to train, val, and test sessions alike
METHODS = ('no_calibration', 'output_correction', 'anchored_refit', 'finetune', 'weighted',
           'norm_no_calibration', 'norm_output_correction', 'norm_anchored_refit', 'norm_finetune')


def get_data_root(task):
    """Data folder for a task: FALCON_DATA if set, otherwise ~/falcon_data/<dandiset>."""
    dandiset = TASKS[task]["dandiset"]
    root = Path(os.environ.get("FALCON_DATA", f"~/falcon_data/{dandiset}")).expanduser()
    if root.name != dandiset:
        raise ValueError(f"FALCON_DATA points to {root}, but {task} needs a folder named {dandiset}")
    return root


def recording_day(path, task):
    """Return the eight digit recording date from an NWB filename."""
    date = path.stem.split("_ses-", 1)[1]
    return date[:10].replace("-", "") if task == "m2" else date[:8]


def split_files(day, task):
    """Return train/val/test files for one test day; train and val use only earlier days."""
    data_root = get_data_root(task)
    training_files = sorted(data_root.glob("*held-in-calib/*.nwb"))
    validation_files = sorted(data_root.glob("*held-in-minival/*.nwb"))
    test = [f for f in training_files if recording_day(f, task) == day]  # test is always the day itself

    # one entry per day (a day can have several files)
    earlier_days = sorted(set(recording_day(f, task) for f in training_files if recording_day(f, task) < day))
    if VALIDATION == "next_day" and len(earlier_days) >= 2:
        # hold out the latest earlier day (closest to current day) for validation
        # train on the rest
        val_day = earlier_days[-1]
        train = [f for f in training_files if recording_day(f, task) < day and recording_day(f, task) != val_day]
        # validation on the calibration files -- main recordings for the day, instead of minival
        val = [f for f in training_files if recording_day(f, task) == val_day]
    else:
        train = [f for f in training_files if recording_day(f, task) < day]
        val = [f for f in validation_files if recording_day(f, task) < day]

    # every split must have files, otherwise later steps fail
    if not train or not val or not test:
        raise ValueError(f"{day}: train={len(train)}, val={len(val)}, test={len(test)}")

    # cannot have files in both train and val, else validation is meaningless
    train_val_overlaps = list(set(train) & set(val))
    if len(train_val_overlaps) > 0:
        raise ValueError(f"Found overlaps between train and val: {train_val_overlaps}")
    return train, val, test


def make_rolling_splits(files, task="m1", min_train_days=1):
    """Create chronological splits that preserve time order; training data grows on each split while validation
    always performed on a later day. All recordings from a single day are kept together."""
    if min_train_days < 1:
        raise ValueError("min_train_days must be at least 1")

    from collections import defaultdict
    files_by_day = defaultdict(list)

    for path in files:
        day = recording_day(path, task)
        files_by_day[day].append(path)

    days = sorted(files_by_day)
    if len(days) <= min_train_days:
        raise ValueError("Not enough recording days to create a validation split")

    splits = []

    for i in range(min_train_days, len(days)):
        train_days = days[:i]
        val_day = days[i]

        # Collect files from every day in train_days.
        train_files = [
            path
            for day in train_days
            for path in files_by_day[day]
        ]

        # Collect all files from val_day.
        val_files = list(files_by_day[val_day])

        # Append a dictionary describing this fold.
        splits.append({
            "train_days": train_days,
            "val_day": val_day,
            "train_files": train_files,
            "val_files": val_files,
        })

    return splits

def run_rolling_validation(splits, task, **train_kwargs):
    """Train on expanding sets of earlier days and validate on the next day.

    Each fold starts with a fresh model and training-only normalization.
    Collect metrics from the epoch selected by lowest validation MSE.

    Scores reflect both the validation day's difficulty and the amount of
    training data. These are model-selection scores, not independent test scores."""
    if not splits:
        raise ValueError("No rolling-validation splits were provided")

    results = []

    for fold_id, split in enumerate(splits, start=1):
        print(
            f"Fold {fold_id}: "
            f"train {split['train_days']} → validate {split['val_day']}"
        )

        # Train a fresh model for this fold.
        model, stats, records = train_model(
            train_files=split["train_files"],
            val_files=split["val_files"],
            task=task,
            **train_kwargs,
        )

        # Find the metrics for the selected epoch.
        best_record = min(records, key=lambda row: row["val_mse"])

        # Record this fold's result.
        results.append({
            "fold": fold_id,
            "train_days": split["train_days"],
            "val_day": split["val_day"],
            "best_epoch": best_record["epoch"],
            "val_mse": best_record["val_mse"],
            "val_r2_mean": best_record["val_r2_mean"],
            "val_r2_sessions": best_record["val_r2_sessions"],
        })

    return results


def predict(model, sessions, stats, batch_size, device):
    """Run a trained model on sessions; return predictions, targets (mV), (session, t) per row, and features."""
    y_mean, y_scale = stats["y_mean"], stats["y_scale"]
    dataset = Windows(sessions, stats["x_mean"], stats["x_scale"], y_mean, y_scale, stats["history"])
    loader = DataLoader(dataset, batch_size=batch_size)
    # no shuffle: rows stay aligned with dataset.index

    model.eval()
    with torch.no_grad():
        predictions, targets, features = [], [], []
        for X, y in loader:
            # same as model(X), split in two so we can keep the features
            # last time step features: (batch, 64)
            h = model.temporal(X.to(device))[:, :, -1]
            predictions.append(model.head(h).cpu().numpy())
            targets.append(y.numpy())
            # input to the head; used by anchored refit
            features.append(h.cpu().numpy())

    pred, target, features = np.concatenate(predictions), np.concatenate(targets), np.concatenate(features)
    # features stay as is (not muscle values)
    # convert values back to mV (for muscles data) for r^2 to match Ridge regression
    pred = pred * y_scale + y_mean
    target = target * y_scale + y_mean
    # dataset.index: list of (session_id, time_bins)
    return pred, target, dataset.index, features


def score_day(pred, target, index, features, model, stats):
    """Score one test day"""
    calibration_rows, scored = calibration_split(index, CALIBRATION_BINS)
    W_old = model.head.weight.detach().cpu().numpy().T
    b_old = model.head.bias.detach().cpu().numpy()
    return calibrate(pred, target, features, calibration_rows, scored,
                     W_old, b_old, stats["y_mean"], stats["y_scale"])


def finetune_score(model, sessions, stats, calibration_rows, scored, batch_size, device):
    """Full fine-tuning on the calibration minute, scored on the rest of the day.

    Retrains the whole network (not just the last layer) on the calibration rows,
    then scores the tuned copy on the 'scored' rows (action bins after first minute). 
    Pass training stats for plain fine-tuning, 
    or norm_stats for fine-tuning with channel normalization.
    Returns the R², number of fine-tuning epochs chosen, and execution time (in seconds).
    """
    # record execution time
    start = time.perf_counter()
    tuned, epochs = finetune(model, sessions, stats, calibration_rows)
    duration = time.perf_counter() - start
    # predict with tuned copy over the rest of the day and get r2 scoring
    pred, target, _, _ = predict(tuned, sessions, stats, batch_size, device)
    r2 = r2_score(target[scored], pred[scored], multioutput="variance_weighted")
    return dict(finetune=float(r2), finetune_epochs=epochs, finetune_seconds=duration)


def evaluate_day(model, sessions, stats, batch_size, device):
    """Score a test day twice: with the training days' input stats, then with the new day's own.
    Each pass scores no calibration, output correction, anchored refit (head-only), and
    full fine-tuning (whole network). Normalized scores are prefixed "norm_".
    """
    # training day input stats (current behavior)
    pred, target, index, features = predict(model, sessions, stats, batch_size, device)
    scores = score_day(pred, target, index, features, model, stats)

    # new-day stats per channel from the calibration minute
    x_calibrated = sessions[0][0][:CALIBRATION_BINS]
    x_mean, x_scale = channel_normalization_stats(x_calibrated, 
                                                  x_mean_train=stats["x_mean"], 
                                                  x_scale_train=stats["x_scale"])
    # full fine-tuning with training-day input stats
    calibration_rows, scored = calibration_split(index, CALIBRATION_BINS)
    scores.update(finetune_score(model, sessions, stats, calibration_rows, scored, batch_size, device))
    # change only the input stats; rest stays the same
    norm_stats = {**stats, "x_mean": x_mean, "x_scale": x_scale}

    # score again with new-day stats
    pred, target, index, features = predict(model, sessions, norm_stats, batch_size, device)
    norm_scores = score_day(pred, target, index, features, model, norm_stats)
    # full fine-tuning with new-day stats (normalization); keys get the "norm_" prefix on return
    norm_scores.update(finetune_score(model, sessions, norm_stats, calibration_rows, scored, batch_size, device))
    return {**scores, **{f"norm_{k}": v for k, v in norm_scores.items()}}


def run_rolling_calibration(splits, task, **train_kwargs):
    data_root = get_data_root(task)
    results = []

    for fold_id, split in enumerate(splits, start=1):
        early_stop_files = sorted(
            path
            for path in data_root.glob("*held-in-minival/*.nwb")
            if recording_day(path, task) in split["train_days"]
        )

        if not early_stop_files:
            raise ValueError("No earlier-day minival files found")

        model, stats, records = train_model(
            train_files=split["train_files"],
            val_files=early_stop_files,
            task=task,
            **train_kwargs,
        )

        smoothing = train_kwargs.get("smoothing", "ema")
        alpha = train_kwargs.get("alpha", 0.2)

        sessions = load_sessions(
            split["val_files"],
            task,
            smoothing=smoothing,
            alpha=alpha,
        )

        scores = evaluate_day(model, sessions, stats, 
                              batch_size=train_kwargs.get("batch_size", BATCH_SIZE), 
                              device=next(model.parameters()).device)

        results.append({
            "fold": fold_id,
            "train_days": split["train_days"],
            "calibration_day": split["val_day"],
            "best_epoch": min(
                records, key=lambda row: row["val_mse"]
            )["epoch"],
            **scores,
        })

    return results

def run_cross_day(task, **train_kwargs):
    """Original experiment: earlier days train/validate, then calibrate a later day."""
    smoothing = train_kwargs.get("smoothing", SMOOTHING)
    results = {"task": task, "validation": VALIDATION, "smoothing": smoothing,
               "epochs": train_kwargs.get("epochs", EPOCH_RUNS), "days": [],
               **{method: [] for method in METHODS},
               "details": []}
    for day in TEST_DAYS:
        train, val, test = split_files(day, task)
        print(day, "train", [recording_day(f, task) for f in train],
              "validate", [recording_day(f, task) for f in val], flush=True)
        model, stats, _ = train_model(train, val, task, **train_kwargs)
        sessions = load_sessions(test, task, smoothing=smoothing,
                                 alpha=train_kwargs.get("alpha", 0.2))
        scores = evaluate_day(model, sessions, stats, 
                              batch_size=BATCH_SIZE, 
                              device=next(model.parameters()).device)
        results["days"].append(day)
        for method in METHODS:
            results[method].append(scores[method])
        results["details"].append(scores)
    return results


def main(argv=None):
    """Select an experiment without editing the module's __main__ block."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), default="m1")
    parser.add_argument("--mode", choices=("cross-day", "rolling-validation", "rolling-calibration"),
                        default="cross-day")
    parser.add_argument("--epochs", type=int, default=EPOCH_RUNS)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoothing", choices=("ema", "falcon"), default=SMOOTHING)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--out", type=Path, help="New output directory; existing directories are protected")
    args = parser.parse_args(argv)
    
    if args.epochs < 1 or args.patience < 1:
        parser.error("epochs and patience must be positive")

    rolling = args.mode != "cross-day"
    if not rolling and args.task != "m1":
        parser.error("cross-day mode is M1-only; use a rolling mode for m2/h1")

    settings = dict(task=args.task, epochs=args.epochs, patience=args.patience, seed=args.seed,
                    smoothing=args.smoothing,
                    hidden=args.hidden if args.hidden is not None else (32 if rolling else 64),
                    dropout=args.dropout if args.dropout is not None else (0.3 if rolling else 0.1),
                    weight_decay=args.weight_decay if args.weight_decay is not None else (1e-3 if rolling else 1e-4))
    
    task = settings["task"]
    if int(settings["hidden"]) < 1 or not 0 <= float(settings["dropout"]) < 1 or float(settings["weight_decay"]) < 0:
        parser.error("Require hidden > 0, 0 <= dropout < 1, and weight-decay >= 0")

    out = args.out or Path("runs") / (
        f"{task}_{args.mode}_epochs_{args.epochs}_seed_{args.seed}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if out.exists():
        parser.error(f"Output directory already exists: {out}")
    out.mkdir(parents=True, exist_ok=False)
    data_root = get_data_root(task)
    (out / "config.json").write_text(json.dumps(dict(
        mode=args.mode, task=task, data_root=str(data_root.resolve()),
        cross_day_validation=VALIDATION, settings=settings), indent=2))
    print(f"Saving results to: {out}", flush=True)

    results = None
    if args.mode == "cross-day":
        results = run_cross_day(**settings)
    else:
        splits = make_rolling_splits(sorted(data_root.glob("*held-in-calib/*.nwb")), task)
        runner = run_rolling_validation if args.mode == "rolling-validation" else run_rolling_calibration
        results = runner(splits, **settings)

    (out / "results.json").write_text(json.dumps(results, indent=2))
    if args.mode == "rolling-validation":
        print("Mean rolling-validation R²:", np.mean([r["val_r2_mean"] for r in results]))
    else:
        first_fold = results if args.mode == "cross-day" else results[0]
        for method in METHODS:
            if method not in first_fold:
                continue
            values = results[method] if args.mode == "cross-day" else [r[method] for r in results]
            print(f"Mean {method} R²:", np.mean(values))


if __name__ == "__main__":
    main()
