"""Paired guard check in 60 random participants per eligible age band. No changes to primary outputs."""
import os
for key in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[key]='1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import hilbert,sosfiltfilt
from n2_age_matched import FILTERS, intrinsic_mean,to_125,RESULTS
from n2_lead_duration import locked_inputs
from n2_envelope_controls import covariance,rates,interval
from n2_signal_qc import count_from_edf

def check(job):
    root,s,v,idx,verify,before,after=job
    wave=f'shhs{v}'
    stem=f'{wave}-{s}'
    with np.load(root/'handle'/wave/(stem+'.npz'),allow_pickle=True) as f:
        x=f['EEG'].ravel()
        fs=f['EEG'].shape[1]//30
        assert np.all(f['y'][idx]==2)
    if verify:
        root=Path(os.environ.get("N2_RAW_SHHS",root))
        with pyedflib.EdfReader(str(root/'polysomnography/edfs'/wave/(stem+'.edf'))) as e:
            ch=e.getSignalLabels().index('EEG')
            raw=e.readSignal(ch)
            assert fs==e.getSampleFrequency(ch) and len(raw)>=len(x)
            np.testing.assert_array_equal(x,raw[:len(x)].astype('f'))
        assert count_from_edf(root/'polysomnography',str(s),str(v),before)==after
    pos=idx[:,None]*30*fs+np.arange(-15*fs,45*fs)
    w=to_125(np.pad(x,15*fs,mode='reflect')[pos+15*fs].astype(float),fs)
    amp=np.stack([abs(hilbert(sosfiltfilt(h,w,axis=1),axis=1)[:,1875:5625]) for h in FILTERS],axis=1)
    z=np.log(amp.reshape(200,6,150,25).mean(-1)+1e-6)
    c=covariance(z-z.mean(-1,keepdims=True))
    return intrinsic_mean(c),np.log(c.diagonal(axis1=1,axis2=2)).mean(0),int(verify),fs

if __name__=='__main__':
    ids,g,idx,full,diag=locked_inputs()
    rng=np.random.default_rng(20261207)
    ix=np.concatenate([rng.choice(np.where(g==a)[0],60,replace=False) for a in np.unique(g)])
    q=pd.read_csv(RESULTS/'n2_signal_qc_by_participant.csv').set_index('nsrrid')
    jobs=[(Path(sys.argv[1])/'shhs',ids[i],v,idx[i,v-1],k%60<3,int(q.loc[ids[i],f'shhs{v}_before']),int(q.loc[ids[i],f'shhs{v}_after'])) for k,i in enumerate(ix) for v in [1,2]]
    with ProcessPoolExecutor(int(os.environ.get("N2_WORKERS",10))) as pool:
        data=[]
        for j,item in enumerate(pool.map(check,jobs)):
            data.append(item)
            if j%150==0: print(j,flush=True)
    f,d,verified,hz=zip(*data)
    groups=g[ix]
    gains=[]
    rows=[]
    for name,a,b in [('5s',full[ix],diag[ix]),('15s',np.reshape(f,(-1,2,6,6)),np.reshape(d,(-1,2,6)))]:
        u,v=rates(a,groups,50),rates(b,groups,50)
        gains.append(u-v)
        rows.append([name,u.mean(),v.mean(),(u-v).mean(),*interval(u-v,groups)])
    delta=gains[1]-gains[0]
    rows.append(['15s_minus_5s',rows[1][1]-rows[0][1],rows[1][2]-rows[0][2],delta.mean(),*interval(delta,groups)])
    out=pd.DataFrame(rows,columns=['guard','full','diag','gain_pp','lo','hi'])
    print(sum(verified),hz.count(128),out.to_string(index=False))
    out.to_csv(RESULTS/'audit_n2_guards.csv',index=False)
