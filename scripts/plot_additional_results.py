"""Plot paired development results and measured calibration-time tradeoffs."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'results/experiments/2026-12-02'
OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
tasks=('m1','m2','h1')
records={task:[r for seed in range(3) for r in json.loads((SRC/f'{task}_nested_final'/f'seed_{seed}.json').read_text())] for task in tasks}

fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
for ax,task in zip(axes,tasks):
    rows=records[task]
    for r in rows:
        ax.plot([0,1],[r['no_calibration'],r['norm_no_calibration']],color='#9bb8ba',alpha=.75,marker='o',markersize=4,lw=1)
    means=[np.mean([r[k] for r in rows]) for k in ('no_calibration','norm_no_calibration')]
    ax.plot([0,1],means,color='#12616c',marker='o',lw=3,markersize=6,zorder=3)
    ax.set_xticks([0,1],['No adaptation','Channel\nnormalization'])
    ax.set_title(f'{task.upper()} · {len(rows)//3} days × 3 seeds')
    ax.grid(axis='y',alpha=.22); ax.axhline(0,color='#888',lw=.6)
axes[0].set_ylabel('Variance-weighted R²')
fig.suptitle('Channel normalization improves simulated new-day decoding')
fig.text(.5,.01,'Each thin line is one matched day/seed run; thick line connects overall means. Development data, not official held-out results.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.07,1,.92))
for ext in ('png','pdf'): fig.savefig(OUT/f'tcn_normalization_paired.{ext}',dpi=200)

methods=[('anchored_refit','anchored_seconds','Anchored refit','#5d6c9e'),('finetune','finetune_seconds','Full fine-tuning','#bd7656'),('weighted','weighted_seconds','Weighted retraining','#988144')]
fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
for ax,task in zip(axes,tasks):
    rows=records[task]
    for score,time,label,color in methods:
        times=np.array([r[time] for r in rows]); scores=np.array([r[score] for r in rows])
        ax.scatter(times,scores,alpha=.45,s=20,color=color)
        ax.scatter(np.median(times),np.mean(scores),marker='D',s=72,color=color,edgecolor='white',label=label,zorder=3)
    ax.set_xscale('log'); ax.set_title(task.upper()); ax.set_xlabel('Calibration time (seconds, log scale)'); ax.grid(alpha=.2)
axes[0].set_ylabel('Variance-weighted R²')
handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,.05),frameon=False)
fig.suptitle('Development accuracy and calibration cost')
fig.text(.5,.005,'Dots: matched day/seed runs; diamonds: median time and mean R². Archived CPU timings; no inference latency included.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.16,1,.92))
for ext in ('png','pdf'): fig.savefig(OUT/f'tcn_calibration_tradeoff.{ext}',dpi=200)
