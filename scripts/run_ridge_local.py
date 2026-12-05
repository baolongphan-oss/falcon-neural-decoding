"""Run the archived Colab ridge cross-day evaluation locally and save JSON.

Requires the FALCON starter repository and this project's trusted ridge caches.
Results reproduce the archived protocol, not the newer unavailable ridge work.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from falcon_challenge.config import FalconTask
from falcon_challenge.dataloaders import load_nwb

ROOT = Path(__file__).resolve().parents[1]
TASKS = {'m1': ('000941', 64, ('20120926','20120927','20120928')),
         'm2': ('000953', 96, ('20201020','20201027','20201028')),
         'h1': ('000954', 176, ('19250108','19250113','19250115','19250119','19250120'))}

def day_of(path, task):
    day = path.stem.split('_ses-', 1)[1]
    return day[:10].replace('-', '') if task == 'm2' else day[:8]

def valid_rows(targets, mask, pred):
    return mask & np.isfinite(targets).all(axis=1) & np.isfinite(pred).all(axis=1)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--falcon-repo', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=ROOT/'data')
    p.add_argument('--cache', type=Path, default=ROOT/'Ridge regression/Cache')
    p.add_argument('--days', nargs='+')
    p.add_argument('--histories', nargs='+', type=int, choices=[0,5], default=[0,5])
    p.add_argument('--out', type=Path, required=True)
    a=p.parse_args(); repo=a.falcon_repo.resolve()
    sys.path[:0]=[str(repo),str(repo/'decoder_demos')]
    from filtering import apply_exponential_filter
    from decoder_demos.decoding_utils import generate_lagged_matrix
    dataset, channels, default_days=TASKS[a.task]
    dirs=list((a.data_root/dataset).glob('*held-in-calib'))
    if len(dirs)!=1: raise ValueError(f'Expected one held-in calibration folder, found {dirs}')
    files=sorted(dirs[0].glob('*.nwb')); rows=[]
    for day in a.days or default_days:
        if day not in default_days: raise ValueError(f'Unsupported test day: {day}')
        earlier=[f for f in files if day_of(f,a.task)<day]
        test=[f for f in files if day_of(f,a.task)==day]
        if not earlier or not test: raise ValueError(f'Incomplete split for {day}')
        for history in a.histories:
            path=a.cache/f'sklearn_{a.task}_before_{day}_history{history}.pkl'

            with path.open('rb') as f: model=pickle.load(f)
            if model['task'] != FalconTask[a.task] or model['history'] != history or model['decoder'].n_features_in_ != channels*(history+1) or len(model['x_mean']) != len(earlier):
                raise ValueError(f'Cache does not match split: {path}')
            mean=np.mean(np.stack(list(model['x_mean'].values())),axis=0)
            std=np.mean(np.stack(list(model['x_std'].values())),axis=0); std[std==0]=1
            data=[]
            for file in test:
                neural,target,_,mask=load_nwb(file,FalconTask[a.task])
                features=(apply_exponential_filter(neural)-mean)/std
                if history:
                    lagged=generate_lagged_matrix(features,history)
                    if len(lagged)!=len(target)-history: raise ValueError('History alignment mismatch')
                    pred=np.full(target.shape,np.nan); pred[history:]=model['decoder'].predict(lagged)
                else: pred=model['decoder'].predict(features)
                data.append((file,target,np.asarray(mask,bool),pred))
            _,target,mask,pred=data[0]; n=3000
            if len(target)<=n: raise ValueError('First test file is too short')
            cal=valid_rows(target[:n],mask[:n],pred[:n])
            if cal.sum()<2: raise ValueError('Too few calibration rows')
            correction=Ridge(alpha=100).fit(pred[:n][cal],target[:n][cal]-pred[:n][cal])
            scores=[]
            for i,(file,target,mask,pred) in enumerate(data):
                start=n if i==0 else 0; valid=valid_rows(target[start:],mask[start:],pred[start:])
                if valid.sum()<2: raise ValueError(f'Too few scoring rows in {file}')
                y=target[start:][valid]; base=pred[start:][valid]
                scores.append(dict(file=file.name,bins=int(valid.sum()),no_calibration=float(r2_score(y,base,multioutput='variance_weighted')),output_correction=float(r2_score(y,base+correction.predict(base),multioutput='variance_weighted'))))
            result=dict(task=a.task,day=day,history=history,training_files=len(earlier),calibration_bins_used=int(cal.sum()),no_calibration_mean=float(np.mean([v['no_calibration'] for v in scores])),output_correction_mean=float(np.mean([v['output_correction'] for v in scores])),file_scores=scores)

            efficiency=[]
            _,first_y,first_mask,first_pred=data[0]
            for seconds in (5,15,30,60):
                end=seconds*50
                valid_cal=valid_rows(first_y[:end],first_mask[:end],first_pred[:end])
                if valid_cal.sum()<2:
                    efficiency.append(dict(seconds=seconds, calibration_bins_used=int(valid_cal.sum()), output_correction_mean=None))
                    continue
                base=first_pred[:end][valid_cal]
                fix=Ridge(alpha=100).fit(base,first_y[:end][valid_cal]-base)
                per_file=[]
                for i,(_,targets,mask,predictions) in enumerate(data):
                    start=3000 if i==0 else 0
                    valid=valid_rows(targets[start:],mask[start:],predictions[start:])
                    predicted=predictions[start:][valid]
                    per_file.append(float(r2_score(targets[start:][valid],predicted+fix.predict(predicted),multioutput='variance_weighted')))
                efficiency.append(dict(seconds=seconds,calibration_bins_used=int(valid_cal.sum()),output_correction_mean=float(np.mean(per_file))))
            result['efficiency']=efficiency
            rows.append(result); print(json.dumps(result),flush=True)
    payload=dict(protocol='Archived ridge: prior days; first 3000 bins of first test file for output correction; remaining eligible bins scored',note='Simulated new-day development results, not EvalAI held-out scores',results=rows)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists(): raise FileExistsError(f'Refusing to overwrite {a.out}')
    a.out.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(f'Saved {a.out}',flush=True)

if __name__ == '__main__': main()
