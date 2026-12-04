"""Train a TCN and calibrate each released session without using evaluation labels."""
import argparse
from pathlib import Path
import numpy as np
import torch
from falcon_challenge.config import FalconConfig, FalconTask
from TCN.train_refactored import load_sessions
from TCN.nested_duration import training_checkpoints
from TCN.cross_day_tcn import predict
from TCN.adaptations import channel_normalization_stats, choose_lambda, anchored_refit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['m1','m2','h1'],required=True)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--seed',type=int,default=0)
    args=p.parse_args()
    torch.set_num_threads(1)
    train_files=sorted(args.data_root.glob('*held-in-calib/*.nwb'))
    heldout=sorted(args.data_root.glob('*held-out-calib/*.nwb'))
    if not train_files or not heldout:
        raise ValueError('Both held-in and held-out calibration files are required')

    train=load_sessions(train_files,args.task,'ema',.2)
    settings=dict(task=args.task,hidden=32,dropout=.3,weight_decay=.001,lr=.001,batch_size=256,device='cpu')
    for epoch,model,stats,loss in training_checkpoints(train,args.epochs,args.seed,settings):
        print(f'epoch {epoch}: loss={loss:.5f}',flush=True)
    config=FalconConfig(task=FalconTask[args.task]); sessions={}
    for path in train_files+heldout:
        key=config.hash_dataset(path.stem)
        if key in sessions:
            raise ValueError(f'Duplicate session tag {key}; group its calibration files before proceeding')
        cal=load_sessions([path],args.task,'ema',.2)

        x,y,mask=cal[0]; x=x[:3000]; y=y[:3000]; mask=mask[:3000]
        if mask.sum()<10: raise ValueError(f'Too few calibration labels: {path}')
        mean,scale=channel_normalization_stats(x,stats['x_mean'],stats['x_scale'])
        local={**stats,'x_mean':mean,'x_scale':scale}
        _,target,_,features=predict(model,[(x,y,mask)],local,256,'cpu')
        w=model.head.weight.detach().numpy().T; b=model.head.bias.detach().numpy()
        standardized=(target-stats['y_mean'])/stats['y_scale']
        lam=choose_lambda(features,standardized,w,b)
        weight,bias=anchored_refit(features,standardized,w,b,lam)
        sessions[key]=dict(x_mean=mean,x_scale=scale,weight=weight.astype(np.float32),bias=bias.astype(np.float32),lambda_=lam)
        print(f'{key}: {mask.sum()} labeled bins, lambda {lam}',flush=True)
    bundle=dict(task=args.task,hidden=32,dropout=.3,alpha=.2,state_dict=model.state_dict(),y_mean=stats['y_mean'],y_scale=stats['y_scale'],sessions=sessions)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(bundle,args.out)
    print(f'Saved {args.out}',flush=True)

if __name__=='__main__': main()
