"""Download released calibration and minival NWB files for a FALCON task."""
import argparse, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--task',required=True,choices=['m1','m2','h1'])
p.add_argument('--data-root',type=Path,default=Path('data'))
p.add_argument('--workers',type=int,default=4)
a=p.parse_args(); ds={'m1':'000941','m2':'000953','h1':'000954'}[a.task]
url=f'https://api.dandiarchive.org/api/dandisets/{ds}/versions/draft/assets/?page_size=100'; assets=[]
while url:
    with urlopen(url,timeout=60) as response: page=json.load(response)
    assets += [i for i in page['results'] if i['path'].endswith('.nwb') and any(s in i['path'] for s in ('held-in-calib/','held-out-calib/','held-in-minival/'))]
    url=page.get('next')
print(f'{len(assets)} files, {sum(i["size"] for i in assets)/1e9:.2f} GB',flush=True)
def download(item):
    dest=a.data_root/ds/item['path']; dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and dest.stat().st_size==item['size']: return
    temp=dest.with_suffix('.nwb.part')
    print('Downloading',dest.name,flush=True)
    with urlopen(f'https://api.dandiarchive.org/api/assets/{item["asset_id"]}/download/',timeout=120) as src, temp.open('wb') as out:
        while chunk:=src.read(1024*1024): out.write(chunk)
    if temp.stat().st_size!=item['size']: raise RuntimeError(f'Incomplete download: {temp}')
    temp.replace(dest)
with ThreadPoolExecutor(max_workers=a.workers) as executor:
    list(executor.map(download, assets))
print('Download complete',flush=True)
