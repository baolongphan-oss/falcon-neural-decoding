"""Plot available local FALCON minival results; session error bars are evaluator SD."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
items=[]
for task in ('m1','m2','h1'):
    path=ROOT/'results'/f'{task}_tcn_local_minival.json'
    if path.exists():
        row=json.loads(path.read_text())['submission_result'][f'minival_split_{task}']
        items.append((task.upper(),row))
if not items: raise SystemExit('No local minival results found')
fig,ax=plt.subplots(figsize=(6,4))
ax.bar([x[0] for x in items],[x[1]['Held In R2 Mean'] for x in items],yerr=[x[1]['Held In R2 Std.'] for x in items],capsize=5,color='#287d8e')
ax.set_ylabel('Held-in R² (variance-weighted)')
ax.set_title('TCN local FALCON minival')
ax.set_ylim(bottom=0,top=max(1,max(x[1]['Held In R2 Mean']+x[1]['Held In R2 Std.'] for x in items)*1.1))
ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
fig.text(.5,.01,'Error bars: evaluator session SD · Local held-in results, not EvalAI',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.07,1,1))
for ext in ('png','pdf'): fig.savefig(ROOT/'figures'/f'tcn_local_minival.{ext}',dpi=200)
