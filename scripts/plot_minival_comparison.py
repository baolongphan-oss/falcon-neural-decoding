"""Compare two prepared decoders on local held-in minival."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; tasks=['m1','m2','h1']; names=['Anchored head','Full fine-tuning']
fig,ax=plt.subplots(figsize=(7,4.5)); x=np.arange(3); width=.34
for i,(suffix,color) in enumerate([('', '#416d87'),('_finetune','#c17b52')]):
    means=[]; sds=[]
    for task in tasks:
        p=ROOT/'results'/f'{task}_tcn{suffix}_local_minival.json'
        d=json.loads(p.read_text())['submission_result'][f'minival_split_{task}']
        means.append(d['Held In R2 Mean']); sds.append(d['Held In R2 Std.'])
    ax.bar(x+(i-.5)*width,means,width,yerr=sds,capsize=4,label=names[i],color=color)
ax.set_xticks(x,[t.upper() for t in tasks]); ax.set_ylim(0,1); ax.set_ylabel('Held-in variance-weighted R²'); ax.set_title('Prepared decoders: local minival'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True); ax.legend(frameon=False)
fig.text(.5,.01,'Both use channel normalization. Error bars: evaluator session SD. Held-in data; not official held-out results.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.08,1,1))
for ext in ('png','pdf'): fig.savefig(ROOT/'figures'/f'tcn_minival_adaptation.{ext}',dpi=200)
