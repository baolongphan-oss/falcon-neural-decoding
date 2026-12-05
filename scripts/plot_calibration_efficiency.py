"""Plot available matched-day ridge/TCN duration results with explicit limits."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/ridge_tcn_efficiency'; seconds=(5,15,30,60)
fig,axes=plt.subplots(1,3,figsize=(13,4.8),sharey=False); exports={}
for ax,task in zip(axes,['m1','m2','h1']):
 summary=json.loads((ROOT/'results/experiments/2026-12-02'/f'{task}_nested_final/summary.json').read_text()); days=summary['days']
 ridge=json.loads((ROOT/'results'/f'ridge_{task}_efficiency.json').read_text())['results']; ridge={r['day']:r for r in ridge}
 rows=[]
 for day in days:
  for seed in (0,1,2):
   p=OUT/f'{task}_{day}_seed{seed}.json'
   if not p.exists(): raise FileNotFoundError(f'Missing required TCN run: {p}')
   rows.append(json.loads(p.read_text()))
 values={}
 for sec in seconds:
  rv=[next(x for x in ridge[day]['efficiency'] if x['seconds']==sec)['output_correction_mean'] for day in days]
  vals=[next(x for x in row['results'] if x['seconds']==sec) for row in rows]
  values[str(sec)]={}
  values[str(sec)]['ridge_output_correction']=float(np.mean(rv)) if all(v is not None for v in rv) else None
  for key in ('output_correction','norm_no_calibration','norm_anchored_refit'):
   entries=[v[key] for v in vals]
   values[str(sec)]['tcn_'+key]=float(np.mean(entries)) if all(v is not None for v in entries) else None
  values[str(sec)]['ridge_eligible_days']=sum(v is not None for v in rv)
  values[str(sec)]['tcn_eligible_seed_day_pairs']=sum(v['output_correction'] is not None for v in vals)
 exports[task]=dict(days=days,seeds=[0,1,2],scores=values)
 for key,label,color,style in [('ridge_output_correction','Ridge: output correction','#527a91','-'),('tcn_output_correction','TCN: output correction','#c17b52','-'),('tcn_norm_no_calibration','TCN: normalization','#168479','--'),('tcn_norm_anchored_refit','TCN: normalization + anchored','#694b96','--')]:
  y=[values[str(sec)][key] if values[str(sec)][key] is not None else np.nan for sec in seconds]
  ax.plot(seconds,y,marker='o',color=color,linestyle=style,label=label)
 ax.set_title(f'{task.upper()} · {len(days)} days'); ax.set_xlabel('Calibration data (seconds)'); ax.set_xticks(seconds); ax.grid(alpha=.2); ax.axhline(0,color='#aaa',lw=.6)
axes[0].set_ylabel('Variance-weighted R²'); handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.06))
fig.suptitle('Calibration-data efficiency on overlapping simulated new days')
fig.text(.5,.01,'Fixed scoring after 60 seconds. Missing points: insufficient labels for at least one day. Ridge and TCN use different preprocessing/history and H1/M2 aggregation.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.18,1,.92))
for ext in ('png','pdf'): fig.savefig(ROOT/'figures'/f'ridge_tcn_calibration_efficiency.{ext}',dpi=200)
(OUT/'combined_summary.json').write_text(json.dumps(exports,indent=2,allow_nan=False)+'\n')
