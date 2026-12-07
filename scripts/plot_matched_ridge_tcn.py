"""Compare matched ridge and TCN development results on fixed scored rows."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SECS = (5, 15, 30, 60)
TASKS = ('m1', 'm2', 'h1')
SEEDS = (0, 1, 2)
METHODS = ('no_calibration', 'output_correction', 'norm_no_calibration', 'norm_anchored_refit')
results = {}
for task in TASKS:
    source = ROOT / 'results/ridge_matched' / f'matched_{task}_efficiency'
    config = json.loads((source / 'config.json').read_text())
    ridge = json.loads((source / 'calibration_efficiency.json').read_text())
    days = config['test_days']
    assert config['history_total_bins'] == {'m1': 30, 'm2': 7, 'h1': 30}[task]
    assert config['smoothing'] == 'ema' and config['ema_alpha'] == .2 and config['calibration_bins'] == 3000
    tcn = {}
    for day in days:
        tcn[day] = []
        for seed in SEEDS:
            row = json.loads((ROOT / 'results/ridge_tcn_efficiency' / f'{task}_{day}_seed{seed}.json').read_text())
            assert row['task'] == task and row['day'] == day and row['seed'] == seed and row['fixed_score_after_seconds'] == 60
            tcn[day].append({x['seconds']: x for x in row['results']})
    values = {}
    for sec in SECS:
        per_day = ridge[f'{sec}s']['per_day']
        assert set(per_day) == set(days)
        for day in days:
            for seed_row in tcn[day]:
                assert per_day[day]['calibration_bins'] == seed_row[sec]['calibration_bins_used'], (task, day, sec)
        methods = {}
        for method in METHODS:
            rr = [per_day[day].get(method) for day in days]
            tt = [[row[sec].get(method) for row in tcn[day]] for day in days]
            methods[method] = {
                'ridge': float(np.mean(rr)) if all(x is not None for x in rr) else None,
                'tcn': float(np.mean([np.mean(x) for x in tt])) if all(v is not None for x in tt for v in x) else None,
            }
        values[str(sec)] = methods
    results[task] = {'days': days, 'seeds': list(SEEDS), 'scores': values}

out = ROOT / 'figures'
out.mkdir(exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
for ax, task in zip(axes, TASKS):
    values = results[task]['scores']['60']
    x = np.arange(4)
    ax.bar(x - .19, [values[k]['ridge'] for k in METHODS], .38, label='Ridge', color='#527a91')
    ax.bar(x + .19, [values[k]['tcn'] for k in METHODS], .38, label='TCN', color='#c17b52')
    ax.set_xticks(x, ['None', 'Output\ncorrection', 'Channel\nnormalization', 'Normalization +\nanchored refit'], fontsize=8)
    ax.set_title(f"{task.upper()} · {len(results[task]['days'])} days")
    ax.axhline(0, color='#555', lw=.7); ax.grid(axis='y', alpha=.2); ax.set_axisbelow(True)
axes[0].set_ylabel('Variance-weighted R²'); axes[0].legend(frameon=False)
fig.suptitle('Ridge vs TCN with matched history and calibration · 60 seconds')
fig.text(.5, .02, 'Same days, EMA smoothing, history and scoring period; TCN averages 3 seeds. Local simulated new days, not official EvalAI.', ha='center', fontsize=8)
fig.tight_layout(rect=(0, .09, 1, .92))
for ext in ('png', 'pdf'): fig.savefig(out / f'ridge_tcn_matched_comparison.{ext}', dpi=200)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=False)
lines = [('ridge','output_correction','Ridge: output correction','#527a91','-'), ('tcn','output_correction','TCN: output correction','#c17b52','-'), ('ridge','norm_anchored_refit','Ridge: normalization + anchored','#167c70','--'), ('tcn','norm_anchored_refit','TCN: normalization + anchored','#79559b','--')]
for ax, task in zip(axes, TASKS):
    for model, method, label, color, style in lines:
        vals = [results[task]['scores'][str(sec)][method][model] for sec in SECS]
        ax.plot(SECS, [v if v is not None else np.nan for v in vals], marker='o', label=label, color=color, linestyle=style)
    ax.set_title(f"{task.upper()} · {len(results[task]['days'])} days")
    ax.set_xlabel('Calibration data (seconds)'); ax.set_xticks(SECS); ax.grid(alpha=.2); ax.axhline(0, color='#aaa', lw=.6)
axes[0].set_ylabel('Variance-weighted R²')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .055))
fig.suptitle('Calibration-data efficiency · matched ridge and TCN')
fig.text(.5, .01, 'All scores after first 60 seconds; M1 5s supervised points omitted (no labels). Panel scales differ. TCN averages 3 seeds.', ha='center', fontsize=8)
fig.tight_layout(rect=(0, .18, 1, .92))
for ext in ('png', 'pdf'): fig.savefig(out / f'ridge_tcn_matched_efficiency.{ext}', dpi=200)
plt.close(fig)
(ROOT / 'results/ridge_tcn_efficiency/matched_comparison_summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
