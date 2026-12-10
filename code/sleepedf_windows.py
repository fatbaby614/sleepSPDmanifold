"""Compare four averaging windows on paired Sleep Cassette epoch samples."""
from pathlib import Path
import os
from concurrent.futures import ProcessPoolExecutor
import sys
from n2_age_matched import RESULTS,SEED,choose_epochs,to_125,intrinsic_mean
from n2_signal_qc import BANDPASS,NOTCH
from n2_envelope_controls import rates,interval
from n2_lead_duration import nested_indices
import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import sosfiltfilt,filtfilt,hilbert
from n2_time_windows import bin_amp,MS,FILTERS

def night(job):
    folder,s,v,expected=job
    stem=f'SC4{s:02d}{v}'
    hyp,=folder.glob(stem+'*Hypnogram.edf')
    psg,=folder.glob(stem+'*PSG.edf')
    with pyedflib.EdfReader(str(hyp)) as h:
        starts,durations,labels=h.readAnnotations()
        date=h.getStartdatetime()
    with pyedflib.EdfReader(str(psg)) as e:
        delta=(date-e.getStartdatetime()).total_seconds()
        tt=np.concatenate([np.arange(start+delta,start+delta+dur,30.) for start,dur,label in zip(starts,durations,labels) if label=='Sleep stage 2'])
        assert (tt%30==0).all() and np.all(np.diff(tt)>0)
        idx=(tt/30).astype(int)
        signals=[e.readSignal(e.getSignalLabels().index(name)) for name in ['EEG Fpz-Cz','EEG Pz-Oz']]
    good=np.ones(len(idx),bool)
    for sig in signals:
        batch=to_125(sig[3000*idx[:,None]+np.arange(3000)],100)
        y=filtfilt(*NOTCH,sosfiltfilt(BANDPASS,batch,axis=1),axis=1)
        good&=(np.ptp(y,axis=1)<200)&(np.std(y,axis=1)>.5)
    assert good.sum()==expected
    ix=choose_epochs(idx[good],len(signals[0])//3000,np.random.default_rng([SEED,s,v]))[0]
    subsets=[nested_indices(s,v,0)[1],np.arange(200)]
    for j in range(20):
        rng=np.random.default_rng([92731,SEED,s,v,j])
        subsets.append(np.sort(np.argsort(rng.random((50,4)),axis=1)[:,:2]+4*np.arange(50)[:,None],axis=None))
    out=[]
    for sig in signals:
        pos=ix[:,None]*3000+np.arange(-500,3500)
        w=to_125(np.pad(sig,500,mode="reflect")[pos+500],100)
        amps=[abs(hilbert(sosfiltfilt(h,w,axis=1),axis=1)[:,625:4375]) for h in FILTERS]
        for ms in MS:
            z=np.stack([np.log(bin_amp(x,ms)+1e-6) for x in amps],axis=1)
            z-=z.mean(2,keepdims=True)
            c=z@z.transpose(0,2,1)/(z.shape[2]-1)
            c+=(1e-6*np.trace(c,axis1=1,axis2=2)/6)[:,None,None]*np.eye(6)
            out.append([(intrinsic_mean(c[k]),np.log(c[k].diagonal(axis1=1,axis2=2)).mean(0)) for k in subsets])
    return out

if __name__=='__main__':
    folder=Path(sys.argv[1])
    tab=pd.read_excel(folder/'SC-subjects.xls').set_index(['subject','night'],verify_integrity=True)
    audit=pd.read_csv(RESULTS/'sleepedf_n2_nights.csv').set_index(['subject','night'])
    assert tab.age.sort_index().equals(audit.age.sort_index())
    a=tab.age.unstack().dropna()[1].astype(int)//10*10
    a=a[a.groupby(a).transform('size')>=10]
    assert len(a)==43
    jobs=[(folder/'sleep-cassette',int(s),v,audit.loc[(s,v),'clean']) for s in a.index for v in [1,2]]
    with ProcessPoolExecutor(int(os.environ.get("N2_WORKERS",6))) as pool:
        nights=list(pool.map(night,jobs))
    rows=[]
    g=a.to_numpy()
    old=pd.read_csv(RESULTS/'sleepedf_n2_people.csv')

    prev=pd.read_csv(RESULTS/'audit_n2_external.csv').set_index(['lead','condition'])
    for lead,name in enumerate(['SC_Fpz-Cz','SC_Pz-Oz']):
        ref=old[old.cohort_lead==name].set_index('id').loc[a.index]
        scores=np.array([[[rates(np.array([x[4*lead+i][j][k] for x in nights]).reshape((43,2,6,6) if k==0 else (43,2,6)),g,10) for k in [0,1]] for j in range(22)] for i in range(4)])
        np.testing.assert_allclose(scores[1,0].T,ref[['full_pct','diag_pct']],atol=1e-9,rtol=0)
        for label,b in [('original100',scores[:,:1]),('all200',scores[:,1:2]),('new100',scores[:,2:])]:
            f,d=b[1].mean(0)
            np.testing.assert_allclose([f.mean(),d.mean()],prev.loc[(name,label),['full','diag']],rtol=0,atol=1e-9)
            for ms,block in zip(MS,b):
                u,v=block.mean(0)
                row=dict(lead=name,condition=label,ms=ms,full=u.mean(),diag=v.mean())
                for key,y in [('gain',u-v),('dfull',u-f),('dgain',u-v-(f-d))]:
                    row[key]=y.mean()
                    row[key+'_lo'],row[key+'_hi']=interval(y,g)
                row['gain_wins']=int((((block[:,0]-block[:,1])-(b[1,:,0]-b[1,:,1])).mean(1)>1e-9).sum())
                rows.append(row)
    out=pd.DataFrame(rows)
    out.to_csv(RESULTS/'sleepedf_windows.csv',index=False)
    print(out.round(2).to_string(index=False))
