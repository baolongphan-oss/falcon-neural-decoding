"""Interim figures from completed runs, matched to the same ridge days."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]; out=R/'results/ridge_tcn_efficiency'; secs=(5,15,30,60)
fig,axes=plt.subplots(1,3,figsize=(13,5)); summary={}
for ax,task in zip(axes,('m1','m2','h1')):
    runs=[json.loads(p.read_text()) for p in sorted(out.glob(f'{task}_*_seed*.json'))]
    ridge={x['day']:x for x in json.loads((R/f'results/ridge_{task}_efficiency.json').read_text())['results']}
    days=sorted(set(x['day'] for x in runs)&set(ridge)); runs=[x for x in runs if x['day'] in days]
    values={}
    for sec in secs:
        rr=[next(x for x in ridge[d]['efficiency'] if x['seconds']==sec)['output_correction_mean'] for d in days]
        vals=[next(x for x in row['results'] if x['seconds']==sec) for row in runs]
        values[sec]={'ridge':float(np.mean(rr)) if rr and all(x is not None for x in rr) else None}
        for key in ('output_correction','norm_no_calibration','norm_anchored_refit'):

            per_day=[]
            for day in days:
                entries=[next(x for x in row['results'] if x['seconds']==sec)[key] for row in runs if row['day']==day]
                if not all(x is not None for x in entries): break
                per_day.append(float(np.mean(entries)))
            values[sec][key]=float(np.mean(per_day)) if per_day and len(per_day)==len(days) else None
    for key,label,color,style in [('ridge','Ridge: output correction','#527a91','-'),('output_correction','TCN: output correction','#c17b52','-'),('norm_no_calibration','TCN: normalization','#168479','--'),('norm_anchored_refit','TCN: normalization + anchored','#694b96','--')]:
        ax.plot(secs,[values[s][key] if values[s][key] is not None else np.nan for s in secs],marker='o',label=label,color=color,linestyle=style)
    counts=', '.join(f"{d}: {sum(x['day']==d for x in runs)}" for d in days)
    ax.set_title(f'{task.upper()} · {len(days)} day(s)\nTCN seeds by date: {counts or 'none'}', fontsize=10); ax.set_xlabel('Calibration data (seconds)'); ax.set_xticks(secs); ax.grid(alpha=.2); ax.axhline(0,color='#aaa',lw=.6)
    summary[task]={'days':days,'tcn_seeds_by_day':{d:[x['seed'] for x in runs if x['day']==d] for d in days},'scores':values}
axes[0].set_ylabel('Variance-weighted R²'); handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.07))
fig.suptitle('INTERIM: calibration efficiency on completed simulated days')
fig.text(.5,.015,'Scoring after 60 seconds. Unequal preprocessing/history and M2/H1 score aggregation; missing points lack labels. Panel scales differ.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.24,1,.9))
for ext in ('png','pdf'): fig.savefig(R/f'figures/ridge_tcn_calibration_efficiency_interim.{ext}',dpi=200)
(out/'interim_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
