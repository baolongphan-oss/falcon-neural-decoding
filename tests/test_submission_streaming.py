"""Streaming predictions must reproduce the training window pipeline."""
from pathlib import Path
import tempfile
import numpy as np
import torch
from falcon_challenge.config import FalconConfig, FalconTask
from TCN.data_long import Windows, smooth
from TCN.model import TCN
from submission.decoder import TCNDecoder

def test_stream_matches_offline_windows():
    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    x = rng.poisson(.2, (40,64)).astype(np.float32)
    mean = rng.random(64).astype(np.float32)
    scale = rng.uniform(.5,2,64).astype(np.float32)
    model = TCN(64,16,32,.3).eval()
    w = model.head.weight.detach().numpy().T.copy()
    b = model.head.bias.detach().numpy().copy()
    cal = dict(x_mean=mean,x_scale=scale,weight=w,bias=b)
    bundle=dict(task='m1',hidden=32,dropout=.3,alpha=.2,state_dict=model.state_dict(),y_mean=np.zeros(16,np.float32),y_scale=np.ones(16,np.float32),sessions={'20120924':cal})
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'model.pt'; torch.save(bundle,path)
        decoder=TCNDecoder(FalconConfig(task=FalconTask.m1),path)
        decoder.reset([Path('sub-MonkeyL-held-in-minival_ses-20120924_behavior+ecephys.nwb')])
        actual=np.stack([decoder.predict(row[None])[0] for row in x])
        data=Windows([(smooth(x,.2),np.zeros((40,16),np.float32),np.ones(40,bool))],mean,scale,0,1,30)
        with torch.no_grad(): expected=model(torch.stack([data[i][0] for i in range(len(data))])).numpy()
        np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)

def test_finetuned_session_uses_its_own_temporal_weights():
    torch.manual_seed(7)
    base=TCN(64,16,32,.3).eval()
    tuned=TCN(64,16,32,.3).eval()
    x=np.full((1,64),.25,np.float32)
    mean=np.zeros(64,np.float32); scale=np.ones(64,np.float32)
    cal=dict(x_mean=mean,x_scale=scale,weight=tuned.head.weight.detach().numpy().T.copy(),bias=tuned.head.bias.detach().numpy().copy(),state_dict=tuned.state_dict())
    bundle=dict(task='m1',hidden=32,dropout=.3,alpha=.2,adaptation='finetune',state_dict=base.state_dict(),y_mean=np.zeros(16,np.float32),y_scale=np.ones(16,np.float32),sessions={'20120924':cal})
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'model.pt'; torch.save(bundle,path)
        decoder=TCNDecoder(FalconConfig(task=FalconTask.m1),path)
        decoder.reset([Path('sub-MonkeyL-held-in-minival_ses-20120924_behavior+ecephys.nwb')])
        result=decoder.predict(x)[0]
        window=np.zeros((1,64,30),np.float32); window[:,:,-1]=.2*x
        with torch.no_grad(): expected=tuned(torch.from_numpy(window)).numpy()[0]
        np.testing.assert_allclose(result,expected,rtol=1e-5,atol=1e-6)
