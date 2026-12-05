"""Run from the team repo root: python ridge_matched.py --task h1 --data-root /content/data."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from sklearn.decomposition import FactorAnalysis
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

# Allow the script to live in either the repo root or Ridge regression/Code.
repo = next((p for p in (Path.cwd(), *Path(__file__).resolve().parents)
             if (p / "TCN" / "data_long.py").is_file()), None)

if repo is None:
    raise SystemExit("Run this from the team repository root (the folder containing TCN/).")
sys.path.insert(0, str(repo))

from TCN.adaptations import (CALIBRATION_BINS, CORRECTION_ALPHA, LAMBDAS, SPLIT,
                             calibration_split, channel_normalization_stats)
from TCN.cross_day_tcn import make_rolling_splits
from TCN.data_long import SPECS, Windows
from TCN.multiseed_calibration import summarize
from TCN.train_refactored import compute_stats, load_sessions

DATASETS = {"h1": "000954", "m1": "000941", "m2": "000953"}
EXPECTED_FILES = {"h1": 13, "m1": 4, "m2": 7}
METHODS = ("no_calibration", "output_correction", "anchored_refit",
           "norm_no_calibration", "weighted", "align_no_calibration")
SECONDS = (5, 15, 30, 60)
BATCH_ROWS = 2048


def dataset(sessions, center, scale, history):
    return Windows(sessions, center, scale, np.float32(0), np.float32(1), history)


def batches(ds, rows):
    """Gather channel-major windows from the shared Windows padding and row index."""
    index = np.asarray(ds.index, dtype=np.intp)[rows]
    
    for sid, (x, y) in enumerate(ds.sessions):
        times = index[index[:, 0] == sid, 1]
        windows = np.lib.stride_tricks.sliding_window_view(x, ds.history, axis=0)
        
        for start in range(0, len(times), BATCH_ROWS):
            t = times[start:start + BATCH_ROWS]
            yield windows[t].reshape(len(t), -1).astype(np.float64), y[t].astype(np.float64)


def design(ds, rows):
    blocks = list(batches(ds, rows))
    return tuple(np.concatenate(parts) for parts in zip(*blocks))


def predict(ds, rows, weights, bias):
    blocks = [(x @ weights + bias, y) for x, y in batches(ds, rows)]
    return tuple(np.concatenate(parts) for parts in zip(*blocks))


def fit_statistics(ds, channels, outputs):
    """Accumulate the ridge normal equations in batches with a free intercept."""
    width = channels * ds.history
    gram = np.zeros((width + 1, width + 1), dtype=np.float64)
    rhs = np.zeros((width + 1, outputs), dtype=np.float64)
    
    for x, y in batches(ds, slice(None)):
        z = np.column_stack((x, np.ones(len(x))))
        gram += z.T @ z
        rhs += z.T @ y
    return gram, rhs


def solve_ridge(gram, rhs, alpha, x_cal=None, y_cal=None, omega=0):
    system, response = gram.copy(), rhs.copy()
    diagonal = np.arange(system.shape[0] - 1)
    system[diagonal, diagonal] += alpha
    
    if omega:
        z = np.column_stack((x_cal, np.ones(len(x_cal))))
        system += (z.T @ z) * omega
        response += (z.T @ y_cal) * omega
    coef = cho_solve(cho_factor(system, overwrite_a=True), response)
    return coef[:-1], coef[-1]


def score(target, prediction):
    return float(r2_score(target, prediction, multioutput="variance_weighted"))


def anchor(x, y, weights, bias):
    """Same objective and chronological lambda split as TCN, solved in sample space."""
    z = np.column_stack((x, np.ones(len(x))))
    old = np.vstack((weights, bias))
    residual = y - z @ old
    cut = int(SPLIT * len(z))
    fit, check = z[:cut], z[cut:]
    eig, vec = eigh(fit @ fit.T)
    eig = eig.clip(min=0)
    projected = vec.T @ residual[:cut]
    check_basis = (check @ fit.T) @ vec
    base_check = check @ old
    best = max(LAMBDAS, key=lambda lam: score(y[cut:], base_check +
                                              check_basis @ (projected / (eig[:, None] + lam))))
    kernel = z @ z.T
    kernel.flat[::len(z) + 1] += best
    updated = old + z.T @ cho_solve(cho_factor(kernel, overwrite_a=True), residual)
    return updated[:-1], updated[-1], float(best)


def adaptation_scores(ds, cal, scored, weights, bias, prediction, target):
    results = {"no_calibration": score(target, prediction)}
    cut = int(SPLIT * int(cal.sum()))
    
    if cal.sum() < 2:
        return results
    
    x_cal, y_cal = design(ds, cal)
    base_cal = x_cal @ weights + bias
    correction = Ridge(alpha=CORRECTION_ALPHA).fit(base_cal, y_cal - base_cal)
    results["output_correction"] = score(target, prediction + correction.predict(prediction))
    
    if cut >= 1 and cal.sum() - cut >= 2:
        w_new, b_new, lam = anchor(x_cal, y_cal, weights, bias)
        adapted, _ = predict(ds, scored, w_new, b_new)
        results.update(anchored_refit=score(target, adapted), anchored_lambda=lam)
    return results


def factor_sessions(sessions, transform):
    return [(transform(x).astype(np.float32), y, mask) for x, y, mask in sessions]


def latent_reference(train, split, task, center, scale, history, alpha):
    from TCN.cross_day_tcn import recording_day

    ref = [s for p, s in zip(split["train_files"], train)
           if recording_day(p, task) == split["train_days"][-1]]
    factors = FactorAnalysis(n_components=10, random_state=0)
    factors.fit(np.concatenate([(x - center) / scale for x, _, _ in ref]))
    sessions = factor_sessions(ref, lambda x: factors.transform((x - center) / scale))
    ds = dataset(sessions, np.zeros(10, np.float32), np.ones(10, np.float32), history)
    weights, bias = solve_ridge(*fit_statistics(ds, 10, ref[0][1].shape[1]), alpha)
    return factors, weights, bias


def latent_scores(test, reference, center, scale, history, start, stop, cal, scored, target):
    from scipy.linalg import orthogonal_procrustes

    old_factors, weights, bias = reference
    x_cal = (test[0][0][start:stop] - center) / scale
    
    if len(x_cal) <= old_factors.n_components:
        return {}
    
    new_factors = FactorAnalysis(n_components=old_factors.n_components, random_state=0)
    new_factors.fit(x_cal)
    rotation, _ = orthogonal_procrustes(new_factors.components_.T, old_factors.components_.T)
    sessions = factor_sessions(test, lambda x: new_factors.transform((x - center) / scale) @ rotation)
    aligned = dataset(sessions, np.zeros(10, np.float32), np.ones(10, np.float32), history)
    prediction, _ = predict(aligned, scored, weights, bias)
    scores = adaptation_scores(aligned, cal, scored, weights, bias, prediction, target)
    return {f"align_{key}": value for key, value in scores.items()}


def trial_budgets(path):
    from falcon_challenge.config import FalconTask
    from falcon_challenge.dataloaders import load_nwb

    _, _, trial_change, _ = load_nwb(path, dataset=FalconTask["m1"])
    starts = np.flatnonzero(trial_change)
    budgets, skipped = {}, {}
    
    for n in (2, 5, 10):
        key = f"{n}_trials"
        if len(starts) <= n or starts[n] > CALIBRATION_BINS:
            skipped[key] = "Cannot verify this many complete trials in the first minute."
        else:
            budgets[key] = (int(starts[n]), int(starts[0]))
    return budgets, skipped


def evaluate(split, args):
    channels, outputs, history = SPECS[args.task]
    train = load_sessions(split["train_files"], args.task, smoothing=args.smoothing, alpha=args.ema_alpha)
    test = load_sessions(split["val_files"], args.task, smoothing=args.smoothing, alpha=args.ema_alpha)
    
    if len(test[0][0]) <= CALIBRATION_BINS:
        raise ValueError("First test file must extend past the shared 60-second calibration window.")
    
    center, scale, _, _ = compute_stats(train)
    x_train = dataset(train, center, scale, history)
    x_test = dataset(test, center, scale, history)
    _, scored = calibration_split(x_test.index, CALIBRATION_BINS)
    index = np.asarray(x_test.index)
    first_file = index[:, 0] == 0
    
    print(f"  {len(x_train):,} training rows, {scored.sum():,} scored rows, {channels * history:,} features", flush=True)
    
    gram, rhs = fit_statistics(x_train, channels, outputs)
    base_w, base_b = solve_ridge(gram, rhs, args.ridge_alpha)
    base_pred, target = predict(x_test, scored, base_w, base_b)
    latent = latent_reference(train, split, args.task, center, scale, history, args.ridge_alpha)
    budgets = {f"{s}s": (s * 50, 0) for s in (SECONDS if args.efficiency else (60,))}
    skipped = {}
    
    if args.efficiency and args.task == "m1":
        trials, skipped = trial_budgets(split["val_files"][0])
        budgets.update(trials)

    results = {}
    
    for name, (stop, start) in budgets.items():
        cal = first_file & (index[:, 1] >= start) & (index[:, 1] < stop)
        scores = adaptation_scores(x_test, cal, scored, base_w, base_b, base_pred, target)
        new_center, new_scale = channel_normalization_stats(test[0][0][start:stop], center, scale)
        x_norm = dataset(test, new_center, new_scale, history)
        norm_pred, _ = predict(x_norm, scored, base_w, base_b)
        scores.update({f"norm_{k}": v for k, v in
                       adaptation_scores(x_norm, cal, scored, base_w, base_b, norm_pred, target).items()})
        del x_norm
        if cal.any():
            x_cal, y_cal = design(x_test, cal)
            omega = max(1, round(0.25 * len(x_train) / (0.75 * cal.sum())))
            w, b = solve_ridge(gram, rhs, args.ridge_alpha, x_cal, y_cal, omega)
            weighted, _ = predict(x_test, scored, w, b)
            scores.update(weighted=score(target, weighted), omega=omega)
        
        scores.update(latent_scores(test, latent, center, scale, history, start, stop, cal, scored, target))
        results[name] = dict(scores, calibration_day=split["val_day"],
                             calibration_bins=int(cal.sum()), scored_bins=int(scored.sum()),
                             calibration_start_bin=start, calibration_stop_bin=stop)
        print(f"  {name}: " + ", ".join(f"{m}={scores[m]:.4f}" for m in METHODS if m in scores), flush=True)
    return {"train_days": split["train_days"], "train_files": [p.name for p in split["train_files"]],
            "test_files": [p.name for p in split["val_files"]], "budgets": results, "skipped": skipped}


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_summary(out, records, config):
    folds = [record["budgets"]["60s"] for record in records]
    save(out / "seed_0.json", folds)
    complete_keys = set.intersection(*(set(fold) for fold in folds))
    summary = summarize({0: [{k: v for k, v in fold.items() if k in complete_keys} for fold in folds]})
    methods = (*METHODS, "norm_output_correction", "norm_anchored_refit",
               "align_output_correction", "align_anchored_refit")
    
    for method in methods:
        values = {fold["calibration_day"]: fold[method] for fold in folds if method in fold}
        if not values:
            continue
        row = summary["methods"].setdefault(method, {"mean": float(np.mean(list(values.values()))),
                                                     "std_across_seeds": None})
        row.update(n_days=len(values),
                   std_across_days=float(np.std(list(values.values()), ddof=1)) if len(values) > 1 else None)
        for day, value in values.items():
            summary["per_day"][day].setdefault(method, {"mean": value, "std_across_seeds": None})
    
    summary.update(config=config, std_across_days_definition="sample SD across test dates (ddof=1)")
    save(out / "summary.json", summary)
    budget_keys = dict.fromkeys(key for r in records for key in r["budgets"])
    
    efficiency = {}
    
    for key in budget_keys:
        days = {r["budgets"]["60s"]["calibration_day"]: r["budgets"][key]
                for r in records if key in r["budgets"]}
        efficiency[key] = {"per_day": days, "methods": {}}
        
        for method in methods:
            values = [r[method] for r in days.values() if method in r]
            if values:
                efficiency[key]["methods"][method] = {"mean": float(np.mean(values)),
                                                       "n_days": len(values)}
    save(out / "calibration_efficiency.json", efficiency)
    if config["mode"] == "efficiency":
        plot_efficiency(out, config["task"], efficiency)


def plot_efficiency(out, task, efficiency):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for unit, labels, points in (
        ("seconds", [f"{s}s" for s in SECONDS], SECONDS),
        ("trials", [f"{n}_trials" for n in (2, 5, 10)], (2, 5, 10)),
    ):
        if not all(label in efficiency for label in labels):
            continue
        days = set.intersection(*(set(efficiency[label]["per_day"]) for label in labels))
        if not days:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        
        for method in METHODS:
            common = [day for day in sorted(days)
                      if all(method in efficiency[label]["per_day"][day] for label in labels)]
            if common:
                values = [np.mean([efficiency[label]["per_day"][day][method] for day in common])
                          for label in labels]
                ax.plot(points, values, marker="o", label=f"{method.replace('_', ' ')} (n={len(common)})")
        
        ax.set(xlabel=f"Calibration budget ({unit})", ylabel="Mean cross-day R²",
               title=f"Ridge calibration efficiency · {task.upper()}", xticks=points)
        ax.legend(fontsize=8)
        fig.savefig(out / f"calibration_efficiency_{unit}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=DATASETS, required=True)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Directory containing DANDI ID folders, or this task's DANDI directory.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--day", help="Run only this final test date, formatted YYYYMMDD.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--efficiency", action="store_true", help="Add the shorter calibration budgets.")
    parser.add_argument("--smoothing", choices=("ema", "falcon"), default="ema")
    parser.add_argument("--ema-alpha", type=float, default=0.2)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    
    if args.ridge_alpha <= 0 or args.threads < 1 or not 0 < args.ema_alpha <= 1:
        parser.error("Use positive ridge alpha and thread count, and 0 < EMA alpha <= 1.")
    root = args.data_root.expanduser()
    
    if root.name != DATASETS[args.task]:
        root /= DATASETS[args.task]
    files = sorted(root.glob("*held-in-calib/*.nwb"))
    expected = EXPECTED_FILES[args.task]
    
    if len(files) != expected:
        parser.error(f"Expected {expected} held-in calibration NWB files under {root}; found {len(files)}.")
    splits = make_rolling_splits(files, args.task, min_train_days=2)
    selected = [s for s in splits if args.day is None or s["val_day"] == args.day]
    
    if not selected:
        parser.error(f"Available dates: {', '.join(s['val_day'] for s in splits)}")
    for s in selected:
        print(f"{args.task.upper()} {s['val_day']}: train {', '.join(s['train_days'])} "
              f"({len(s['train_files'])} files), test {len(s['val_files'])} files", flush=True)
    
    if args.dry_run:
        return
    mode = "efficiency" if args.efficiency else "comparison"
    out = args.out or repo / "runs" / f"ridge_matched_{args.task}_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    config = dict(task=args.task, history_total_bins=SPECS[args.task][-1], smoothing=args.smoothing,
                  ema_alpha=args.ema_alpha, ridge_alpha=args.ridge_alpha, mode=mode,
                  data_root=str(root.resolve()), calibration_bins=CALIBRATION_BINS,
                  test_days=[s["val_day"] for s in splits])
    existing = out / "config.json"
    
    if existing.exists() and json.loads(existing.read_text()) != config:
        parser.error("Output folder belongs to a different configuration. Choose a new --out.")
    save(existing, config)
    
    for split in selected:
        path = out / f"{split['val_day']}.json"
        if path.exists():
            print(f"Reusing {path.name}", flush=True)
            continue
        with threadpool_limits(limits=args.threads, user_api="blas"):
            saved = evaluate(split, args)
        save(path, saved)
        print(f"Saved {path}", flush=True)
    
    records = [json.loads(path.read_text()) for s in splits
               if (path := out / f"{s['val_day']}.json").is_file()]
    write_summary(out, records, config)
    print(f"Summaries: {out}", flush=True)


if __name__ == "__main__":
    main()
