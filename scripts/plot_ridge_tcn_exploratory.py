"""Plot archived ridge/TCN results on overlapping days; protocols differ."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
fig,axes=plt.subplots(1,3,figsize=(13,5),sharey=True)
for ax,task in zip(axes,['m1','m2','h1']):
 r=json.loads((ROOT/'results'/f'ridge_{task}_efficiency.json').read_text())['results']
 summary=json.loads((ROOT/'results/experiments/2026-12-02'/f'{task}_nested_final'/'summary.json').read_text())
 days=set(summary['days']); matched=[v for v in r if v['day'] in days]
 if set(v['day'] for v in matched)!=days: raise ValueError(f'Missing matched ridge days for {task}')
 ridge=[np.mean([v[k] for v in matched]) for k in ('no_calibration_mean','output_correction_mean')]
 tcn=[summary['methods'][k]['mean'] for k in ('no_calibration','output_correction')]
 x=np.arange(2); ax.bar(x-.18,ridge,.36,label='Ridge',color='#527a91'); ax.bar(x+.18,tcn,.36,label='TCN',color='#c17b52')
 ax.axhline(0,color='#555',lw=.7); ax.set_xticks(x,['No adaptation','Output correction']); ax.set_title(f'{task.upper()} · {len(days)} overlapping days'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
axes[0].set_ylabel('Variance-weighted R²'); axes[0].legend(frameon=False)
fig.suptitle('Exploratory ridge and TCN comparison: overlapping days')
fig.text(.5,.02,'Different preprocessing and history; H1/M2 file aggregation also differs. TCN averaged over 3 seeds. Not a controlled comparison or EvalAI.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.10,1,.93))
for ext in ('png','pdf'): fig.savefig(ROOT/'figures'/f'ridge_tcn_exploratory.{ext}',dpi=200)
