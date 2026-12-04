"""Recreate nested TCN outer models and measure first-5/15/30/60s adaptation.

Scores only post-60s eligible rows for every duration. Uses previously frozen
per-day epoch selections; excludes fine-tuning and weighted retraining.
"""
import argparse,json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from TCN.cross_day_tcn import make_rolling_splits,predict
from TCN.train_refactored import load_sessions
from TCN.nested_duration import training_checkpoints
from TCN.adaptations import calibrate,calibration_split,channel_normalization_stats
from sklearn.metrics import r2_score

ROOT=Path(__file__).resolve().parents[1]
IDS={'m1':'000941','m2':'000953','h1':'000954'}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--task',choices=IDS,required=True); p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]); p.add_argument('--out',type=Path,required=True)
 p.add_argument('--data-root',type=Path,default=ROOT/'data'); a=p.parse_args()
 torch.set_num_threads(1)
 src=ROOT/'results/experiments/2026-12-02'/f'{a.task}_nested_final'
 selections=json.loads((src/'selections.json').read_text()); files=sorted((a.data_root/IDS[a.task]).glob('*held-in-calib/*.nwb'))
 splits={s['val_day']:s for s in make_rolling_splits(files,a.task)}
 cfg=dict(task=a.task,hidden=32,dropout=.3,weight_decay=.001,lr=.001,smoothing='ema',alpha=.2,batch_size=256,device='cpu')
 a.out.mkdir(parents=True,exist_ok=True)
 for selection in selections:
  day=selection['outer_day']; split=splits[day]
  if split['train_days']!=selection['train_days']: raise ValueError('Training days disagree with archived selection')
  train=load_sessions(split['train_files'],a.task,'ema',.2); test=load_sessions(split['val_files'],a.task,'ema',.2)
  for seed in a.seeds:
   out=a.out/f'{a.task}_{day}_seed{seed}.json'
   if out.exists(): print(f'Skipping existing {out}',flush=True); continue
   for epoch,model,stats,mse in training_checkpoints(train,selection['chosen_epochs'],seed,cfg):
    print(f'{a.task} {day} seed {seed} epoch {epoch}: {mse:.5f}',flush=True)
   pred,target,index,features=predict(model,test,stats,256,'cpu'); _,scored=calibration_split(index,3000)
   w=model.head.weight.detach().cpu().numpy().T; b=model.head.bias.detach().cpu().numpy()
   values=[]
   for seconds in (5,15,30,60):
    bins=seconds*50; cal=np.array([sid==0 and t<bins for sid,t in index],dtype=bool)
    base=calibrate(pred,target,features,cal,scored,w,b,stats['y_mean'],stats['y_scale']) if cal.sum()>=2 else dict(no_calibration=float(r2_score(target[scored],pred[scored],multioutput='variance_weighted')),output_correction=None,anchored_refit=None)
    mean,scale=channel_normalization_stats(test[0][0][:bins],stats['x_mean'],stats['x_scale'])
    local={**stats,'x_mean':mean,'x_scale':scale}
    pn,yn,inorm,fn=predict(model,test,local,256,'cpu')
    if inorm!=index: raise ValueError('Prediction indices differ')
    norm=calibrate(pn,yn,fn,cal,scored,w,b,stats['y_mean'],stats['y_scale']) if cal.sum()>=2 else dict(no_calibration=float(r2_score(yn[scored],pn[scored],multioutput='variance_weighted')),output_correction=None,anchored_refit=None)
    values.append(dict(seconds=seconds,calibration_bins_used=int(cal.sum()),no_calibration=base['no_calibration'],output_correction=base['output_correction'],anchored_refit=base['anchored_refit'],norm_no_calibration=norm['no_calibration'],norm_output_correction=norm['output_correction'],norm_anchored_refit=norm['anchored_refit']))
    print(a.task,day,seed,seconds,values[-1],flush=True)
   out.write_text(json.dumps(dict(task=a.task,day=day,seed=seed,train_days=split['train_days'],epochs=selection['chosen_epochs'],fixed_score_after_seconds=60,results=values),indent=2,allow_nan=False)+'\n')
  del train,test
if __name__=='__main__': main()
