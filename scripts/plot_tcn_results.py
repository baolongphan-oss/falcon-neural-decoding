"""Plot archived TCN development results; error bars are SD across seed means."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/experiments/2026-12-02'
METHODS = ['no_calibration', 'output_correction', 'anchored_refit', 'finetune', 'weighted', 'norm_no_calibration', 'norm_output_correction', 'norm_anchored_refit', 'norm_finetune']
LABELS = ['No adaptation', 'Output correction', 'Anchored refit', 'Fine-tuning', 'Weighted retraining', 'Channel normalization', 'Normalization + correction', 'Normalization + anchored refit', 'Normalization + fine-tuning']
COLORS = ['#8b98a5', '#9a7190', '#5d6c9e', '#bd7656', '#988144', '#287d8e', '#418b9a', '#436d87', '#377f67']
fig, axes = plt.subplots(1, 3, figsize=(14, 6), sharey=True)
for ax, task in zip(axes, ['m1', 'm2', 'h1']):
    data = json.loads((RESULTS / f'{task}_nested_final/summary.json').read_text())
    means = [data['methods'][m]['mean'] for m in METHODS]
    sd = [data['methods'][m]['std_across_seeds'] for m in METHODS]
    ax.barh(range(len(METHODS)), means, xerr=sd, color=COLORS, capsize=3)
    ax.set_title(f'{task.upper()} · {len(data["days"])} days')
    ax.invert_yaxis()
    ax.axvline(0, color='#444', lw=.7)
    ax.set_xlabel('Variance-weighted R²')
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(LABELS)), LABELS)
fig.suptitle('TCN adaptation on simulated new days', fontsize=16)
fig.subplots_adjust(left=.25, right=.98, top=.83, bottom=.23, wspace=.1)
fig.text(.5, .06, 'Public held-in development data · mean across days and 3 seeds; bars: SD of seed averages · Not official EvalAI results', ha='center', fontsize=9)
output = ROOT / 'figures'
output.mkdir(exist_ok=True)
for suffix in ('png', 'pdf'):
    fig.savefig(output / f'tcn_development_methods.{suffix}', dpi=200)
