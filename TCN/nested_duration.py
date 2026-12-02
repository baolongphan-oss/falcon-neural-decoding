"""Select training duration on earlier folds, then calibrate and score a later day.

This is a retrospective M1 development experiment: these days were already inspected.
Unlike train_model(), fixed-duration fitting never selects an epoch using outer-day labels.
"""
import argparse, json, random, torch, time
from datetime import datetime
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import r2_score

from .configs import TASKS
from . import cross_day_tcn as cdt
from .cross_day_tcn import get_data_root, make_rolling_splits, evaluate_day, predict
from .data_long import SPECS, Windows
from .model import TCN
from .multiseed_calibration import METHODS, summarize
from .train_refactored import compute_stats, load_sessions
from .tcn_adaptations import weighted_calibration
from .adaptations import calibration_split


def make_nested_plan(files, task="m1"):
    """An outer day requires at least two earlier days for inner train/validation."""
    splits = make_rolling_splits(files, task)
    plan = []
    for outer in splits:
        inner = [fold for fold in splits if fold['val_day'] < outer['val_day']]
        if inner:
            plan.append(dict(outer=outer, inner=inner))
    if not plan:
        raise ValueError('Need at least three distinct recording days')
    return plan


def select_duration(inner_results, candidates, seeds, metric):
    """Equal-weight inner days and seeds. Break exact ties toward fewer epochs."""
    means = {}
    for epoch in candidates:
        scores = [day[str(seed)]['scores'][str(epoch)][metric]
                  for day in inner_results for seed in seeds]
        if not scores or not np.isfinite(scores).all():
            raise ValueError('Missing or nonfinite selection scores')
        means[epoch] = float(np.mean(scores))
    chosen = max(candidates, key=lambda epoch: (means[epoch], -epoch))
    return chosen, means


def training_checkpoints(sessions, epochs, seed, settings):
    """Train exactly `epochs` passes, yielding the current model after each pass.

    No validation input or early stopping. A yielded model is live, not a saved copy.
    Keep evaluating it before advancing the iterator to the next epoch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if settings['device'].startswith('cuda'):
        torch.cuda.manual_seed_all(seed)
    x_mean, x_scale, y_mean, y_scale = compute_stats(sessions)
    channels, outputs, history = SPECS[settings['task']]
    stats = dict(x_mean=x_mean, x_scale=x_scale, y_mean=y_mean,
                 y_scale=y_scale, history=history)
    data = Windows(sessions, x_mean, x_scale, y_mean, y_scale, history)
    if not len(data):
        raise ValueError('No eligible training examples')
    loader = DataLoader(data, batch_size=settings['batch_size'], shuffle=True)
    model = TCN(channels, outputs, settings['hidden'], settings['dropout']).to(settings['device'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0., 0
        for x, y in loader:
            x, y = x.to(settings['device']), y.to(settings['device'])
            optimizer.zero_grad()
            loss = (model(x) - y).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
        yield epoch, model, stats, total / count


def evaluate_checkpoint(model, stats, sessions, settings):
    """Use existing first-minute calibration; preserve RNG for the training trajectory."""
    device = next(model.parameters()).device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    # DataLoader creation in predict() consumes RNG even without shuffling.
    with torch.random.fork_rng(devices=devices):
        scores = evaluate_day(model, sessions, stats, settings['batch_size'], device)
    # weighted recalibration is computed only in the final test, so it isn't in scores atp
    if not all(np.isfinite(scores[method]) for method in METHODS if method in scores):
        raise ValueError('Nonfinite evaluation score')
    return scores


# this method is here instead of in cross_day_tcn because:
# this is where the final results are compiled; 
# we have all necessary parameters to run the method and get the scoring;
# weighted recalibration trains the model from scratch, so adding to rolling runs would double the runtime
def weighted_score(model, train, test, stats, batch_size, device, chosen, seed, settings):
    """Weighted recalibration on one test day, scored on the rest of the day.

    Retrains a fresh TCN on the training days plus omega copies of the calibration minute
    (same settings, seed, and epoch count as the base model), then scores it on the
    'scored' rows like every other method. Final test only: it needs the training
    sessions, and retraining from scratch is the slowest method.
    Returns the R², omega (copies of the calibration minute), and the seconds it took to run.
    """
    # find the calibration and scored rows (same split as the other methods);
    # the base model is only used here to get the row index
    _, _, index, _ = predict(model, test, stats, batch_size, device)
    calibration_rows, scored = calibration_split(index, cdt.CALIBRATION_BINS) # look up the exact bins value every time

    # time the retraining step
    start = time.perf_counter()
    weighted_model, omega = weighted_calibration(train, test, stats, calibration_rows, chosen, seed, settings)
    weighted_seconds = time.perf_counter() - start

    # predict with the retrained model; score scored rows only, in mV like the other methods
    pred, target, _, _ = predict(weighted_model, test, stats, batch_size, device)
    weighted_r2 = r2_score(target[scored], pred[scored], multioutput="variance_weighted")
    return dict(weighted=float(weighted_r2), weighted_omega=omega, weighted_seconds=weighted_seconds)


def run_nested(files, candidates, seeds, metric, settings, out):
    """Earlier-day duration selection, fresh refit, and outer-day calibration."""
    task = settings['task']
    batch_size, device = settings['batch_size'], settings['device']
    plan = make_nested_plan(files, task)
    inner_cache = {}
    outer_runs = {seed: [] for seed in seeds}
    selections = []
    for item in plan:
        outer, inner_folds = item['outer'], item['inner']
        day = outer['val_day']
        print(f'\nOuter day {day}; select using {[f["val_day"] for f in inner_folds]}', flush=True)
        # Only earlier validation days enter this cache before duration selection.
        for fold in inner_folds:
            inner_day = fold['val_day']
            if inner_day in inner_cache:
                continue
            train = load_sessions(fold['train_files'], task, settings['smoothing'], settings['alpha'])
            val = load_sessions(fold['val_files'], task, settings['smoothing'], settings['alpha'])
            inner_cache[inner_day] = {}
            for seed in seeds:
                evidence = dict(train_days=fold['train_days'], scores={}, train_mse=[])
                for epoch, model, stats, mse in training_checkpoints(train, max(candidates), seed, settings):
                    evidence['train_mse'].append(dict(epoch=epoch, mse=mse))
                    if epoch in candidates:
                        evidence['scores'][str(epoch)] = evaluate_checkpoint(model, stats, val, settings)
                        print(f'Inner {inner_day} seed {seed} epoch {epoch}: {metric}={evidence["scores"][str(epoch)][metric]:.4f}', flush=True)
                inner_cache[inner_day][str(seed)] = evidence
                (out / 'inner_results.json').write_text(json.dumps(inner_cache, indent=2))
            del train, val
        evidence = [inner_cache[fold['val_day']] for fold in inner_folds]
        chosen, means = select_duration(evidence, candidates, seeds, metric)
        selection = dict(outer_day=day, train_days=outer['train_days'],
                         selection_days=[fold['val_day'] for fold in inner_folds],
                         selection_metric=metric, candidate_mean_scores=means, chosen_epochs=chosen)
        selections.append(selection)
        # Save the decision BEFORE loading or scoring the outer day.
        (out / 'selections.json').write_text(json.dumps(selections, indent=2))
        print(f'Frozen duration for {day}: {chosen} epochs', flush=True)
        train = load_sessions(outer['train_files'], task, settings['smoothing'], settings['alpha'])
        for seed in seeds:
            losses = []
            for epoch, model, stats, mse in training_checkpoints(train, chosen, seed, settings):
                losses.append(dict(epoch=epoch, mse=mse))
            # No outer labels were passed into fitting or duration selection.
            test = load_sessions(outer['val_files'], task, settings['smoothing'], settings['alpha'])
            scores = evaluate_checkpoint(model, stats, test, settings)
            # weighted recalibration (final test only; retrains from scratch)
            scores.update(weighted_score(model, train, test, stats, batch_size, device, chosen, seed, settings))
            outer_runs[seed].append(dict(seed=seed, calibration_day=day,
                train_days=outer['train_days'], selected_epochs=chosen,
                selection_days=selection['selection_days'], train_mse=losses, **scores))
            (out / f'seed_{seed}.json').write_text(json.dumps(outer_runs[seed], indent=2))
            print(f'Outer {day} seed {seed}: {scores}', flush=True)
            del test
        del train
        (out / 'summary.json').write_text(json.dumps(summarize(outer_runs), indent=2))
    return outer_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=sorted(TASKS), default="m1")
    parser.add_argument('--candidate-epochs', nargs='+', type=int, default=[1, 2, 5, 10])
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--selection-metric', choices=[m for m in METHODS if m != 'weighted'], default='no_calibration',
                        help='Compare candidates on post-calibration bins of earlier validation days')
    parser.add_argument('--data-root', type=Path, default=None)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--dry-run', action='store_true', help='Print day separation without loading data or training')
    args = parser.parse_args()
    if not args.candidate_epochs or min(args.candidate_epochs) < 1:
        parser.error('Candidate epochs must be positive')
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error('Seeds must be distinct nonnegative integers')
    if args.threads < 1:
        parser.error('threads must be positive')

    candidates = sorted(set(args.candidate_epochs))
    task = args.task
    data_root = args.data_root.expanduser() if args.data_root else get_data_root(task)
    files = sorted(data_root.glob('*held-in-calib/*.nwb'))
    plan = make_nested_plan(files, task)

    if args.dry_run:
        for item in plan:
            print(json.dumps(dict(outer_day=item['outer']['val_day'],
                  outer_train_days=item['outer']['train_days'],
                  inner_folds=[dict(train_days=f['train_days'], val_day=f['val_day']) for f in item['inner']]), indent=2))
        return
    out = args.out or Path('runs') / ('nested_duration_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if out.exists():
        parser.error(f'Output directory already exists: {out}')
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    settings = dict(task=task, hidden=32, dropout=.3, weight_decay=1e-3, lr=1e-3,
                    smoothing='ema', alpha=.2, batch_size=256, device=args.device)
    config = dict(task=task, candidate_epochs=candidates, seeds=args.seeds,
                  selection_metric=args.selection_metric, settings=settings, threads=args.threads,
                  data_root=str(data_root.resolve()),    # get the string value of the Path object
                  torch=torch.__version__, numpy=np.__version__,
                  tie_break='shorter duration', calibration_bins=3000,
                  note='Retrospective development experiment; all recorded days were previously inspected. Inner scoring uses post-calibration bins for every metric.')
    (out / 'config.json').write_text(json.dumps(config, indent=2))
    print(f'Saving to {out}', flush=True)
    run_nested(files, candidates, args.seeds, args.selection_metric, settings, out)


if __name__ == '__main__':
    main()
