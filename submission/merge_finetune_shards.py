"""Merge and validate fine-tuning shards against their common base bundle."""
import argparse
from pathlib import Path
import torch

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('shards',type=Path,nargs='+')
    a=p.parse_args(); base=torch.load(a.base,map_location='cpu',weights_only=False)
    merged={}
    for path in a.shards:
        shard=torch.load(path,map_location='cpu',weights_only=False)
        if shard['task']!=base['task'] or shard.get('adaptation')!='finetune': raise ValueError(f'Wrong shard: {path}')
        if any(not torch.equal(shard['state_dict'][k],v) for k,v in base['state_dict'].items()): raise ValueError(f'Base model mismatch: {path}')
        if merged.keys() & shard['sessions'].keys(): raise ValueError('Overlapping shard keys')
        merged.update(shard['sessions'])
    if set(merged)!=set(base['sessions']): raise ValueError('Incomplete or unexpected session keys')
    base['adaptation']='finetune'; base['sessions']=merged
    a.out.parent.mkdir(parents=True,exist_ok=True); torch.save(base,a.out)
    print(f'Saved {len(merged)} calibrated sessions in {a.out}')
if __name__=='__main__': main()
