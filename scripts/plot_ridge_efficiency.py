"""Plot archived ridge output-correction efficiency on TCN outer days."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; fig,axes=plt.subplots(1,3,figsize=(11,4),sharey=False)
for ax,task in zip(axes,('m1','m2','h1')):
 days=json.loads((ROOT/'results/experiments/2026-12-02'/f'{task}_nested_final/summary.json').read_text())['days']
 rows=json.loads((ROOT/'results'/f'ridge_{task}_efficiency.json').read_text())['results']; rows=[r for r in rows if r['day'] in days]
 if {r['day'] for r in rows}!=set(days): raise ValueError('Missing days')
 vals=[]
 for sec in (5,15,30,60):
  results=[next(v for v in r['efficiency'] if v['seconds']==sec)['output_correction_mean'] for r in rows]
  vals.append(np.mean(results) if all(x is not None for x in results) else np.nan)
 ax.plot((5,15,30,60),vals,marker='o',label='Output correction',color='#25788a')
 ax.axhline(np.mean([r['no_calibration_mean'] for r in rows]),ls='--',color='#999',label='No adaptation')
 ax.set_title(f'{task.upper()} · {len(days)} days'); ax.set_xticks((5,15,30,60)); ax.set_xlabel('Calibration data (seconds)'); ax.grid(alpha=.2)
axes[0].set_ylabel('Variance-weighted R²'); axes[0].legend(frameon=False)
fig.suptitle('Ridge calibration-data efficiency on simulated new days')
fig.text(.5,.01,'Fixed scoring after 60 seconds; vertical scales differ by task. M1 five-second point omitted: insufficient labels on at least one day. Not EvalAI.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.08,1,.91))
for ext in ('png','pdf'): fig.savefig(ROOT/'figures'/f'ridge_calibration_efficiency.{ext}',dpi=200)
