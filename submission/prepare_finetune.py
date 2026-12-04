"""Prepare a per-session fully fine-tuned alternative from an existing base bundle."""
import argparse, copy, time
from pathlib import Path
import numpy as np
import torch
from falcon_challenge.config import FalconConfig, FalconTask
from TCN.data_long import SPECS
from TCN.model import TCN
from TCN.train_refactored import load_sessions
from TCN.tcn_adaptations import finetune

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['m1','m2','h1'],required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--shard-count',type=int,default=1)
    p.add_argument('--shard-index',type=int,default=0)
    a=p.parse_args(); torch.set_num_threads(1)
    if a.shard_count < 1 or not 0 <= a.shard_index < a.shard_count: p.error('Invalid shard')
    bundle=torch.load(a.base,map_location='cpu',weights_only=False)
    if bundle['task'] != a.task or bundle.get('adaptation') == 'finetune': raise ValueError('Expected an anchored base bundle for the chosen task')
    channels,outputs,history=SPECS[a.task]
    model=TCN(channels,outputs,bundle['hidden'],bundle['dropout'])
    model.load_state_dict(bundle['state_dict']); model.eval()
    cfg=FalconConfig(task=FalconTask[a.task]); files=sorted(a.data_root.glob('*held-in-calib/*.nwb'))+sorted(a.data_root.glob('*held-out-calib/*.nwb'))
    tagged={cfg.hash_dataset(f.stem):f for f in files}
    if len(tagged)!=len(files) or set(tagged)!=set(bundle['sessions']): raise ValueError('Calibration file tags must match the base bundle')
    bundle=copy.deepcopy(bundle); bundle['adaptation']='finetune'
    all_sessions=bundle['sessions']; bundle['sessions']={}
    for i,key in enumerate(sorted(tagged)):
        if i % a.shard_count != a.shard_index: continue
        x,y,mask=load_sessions([tagged[key]],a.task,'ema',bundle['alpha'])[0]
        x,y,mask=x[:3000],y[:3000],mask[:3000]
        if mask.sum()<10: raise ValueError(f'Too few calibration labels for {key}')
        cal=all_sessions[key]; bundle['sessions'][key]=cal
        stats=dict(x_mean=cal['x_mean'],x_scale=cal['x_scale'],y_mean=bundle['y_mean'],y_scale=bundle['y_scale'],history=history)
        torch.manual_seed(a.seed+i)
        start=time.perf_counter()
        tuned,epochs=finetune(model,[(x,y,mask)],stats,np.ones(int(mask.sum()),dtype=bool))
        cal['state_dict']={k:v.detach().cpu().clone() for k,v in tuned.state_dict().items()}
        cal['weight']=tuned.head.weight.detach().numpy().T.copy()
        cal['bias']=tuned.head.bias.detach().numpy().copy()
        cal['finetune_epochs']=epochs; cal['finetune_seconds']=time.perf_counter()-start
        print(f'{key}: epochs={epochs}, seconds={cal["finetune_seconds"]:.1f}',flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True); torch.save(bundle,a.out)
    print(f'Saved {a.out}',flush=True)

if __name__=='__main__': main()
