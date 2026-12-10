"""SHHS paired averaging-window sensitivity, reusing locked epoch indices only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib, argparse
from n2_age_matched import FILTERS, intrinsic_mean, to_125, RESULTS
from n2_lead_duration import locked_inputs
from n2_envelope_controls import rates, interval
from scipy.signal import hilbert, sosfiltfilt
import numpy as np
import pandas as pd

MS=(100,200,500,1000)

def bin_amp(a,ms):
    # A sample holds over [i,i+1). Split a boundary sample equally across half-sample edges.
    if ms in (200,1000):
        return a.reshape(len(a),-1,ms//8).mean(-1)
    b=a.reshape(len(a),-1,ms//4)
    k=b.shape[-1]//2
    mid=b[:,:,k]*.5
    return np.stack((b[:,:,:k].sum(-1)+mid,b[:,:,k+1:].sum(-1)+mid),axis=-1).reshape(len(a),-1)/(k+.5)

def night(job):
    root,s,v,idx,ref,dref=job
    stem=f'shhs{v}-{s}'
    path=root/'shhs/handle'/f'shhs{v}'/(stem+'.npz')
    cache=RESULTS/'n2_window_cache'/(stem+'.npz')
    sig=hashlib.sha256(Path(__file__).read_bytes()+idx.tobytes()+ref.tobytes()+dref.tobytes()+
        str((path.stat().st_size,path.stat().st_mtime_ns)).encode()).hexdigest()
    if cache.exists():
        with np.load(cache) as c:
            if str(c['sig'])==sig:
                return c['f'],c['d']
    with np.load(path,allow_pickle=True) as c:
        x=c['EEG']
        fs=x.shape[1]//30
        if not np.all(c['y'][idx]==2) or fs not in (125,128): raise ValueError(stem)
    last=x.size-1
    pos=(idx[:,None]*30*fs+np.arange(-5*fs,35*fs))%(2*last)
    w=to_125(x.ravel()[np.minimum(pos,2*last-pos)].astype(float),fs)
    bands={ms:[] for ms in MS}
    for h in FILTERS:
        a=np.abs(hilbert(sosfiltfilt(h,w,axis=1),axis=1)[:,625:4375])
        for ms in MS:
            bands[ms].append(np.log(bin_amp(a,ms)+1e-6))
    f,d=[],[]
    for ms in MS:
        z=np.stack(bands[ms],axis=1)
        z-=z.mean(-1,keepdims=True)
        c=z@z.swapaxes(1,2)/(z.shape[-1]-1)
        c+=(np.trace(c,axis1=1,axis2=2)*1e-6/6)[:,None,None]*np.eye(6)
        f.append(intrinsic_mean(c))
        d.append(np.log(c.diagonal(axis1=1,axis2=2)).mean(0))
    np.testing.assert_allclose(f[1],ref,rtol=0,atol=1e-9)
    np.testing.assert_allclose(d[1],dref,rtol=0,atol=1e-9)
    tmp=cache.with_suffix('.tmp.npz')
    np.savez(tmp,sig=sig,f=f,d=d)
    tmp.replace(cache)
    return f,d

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    ids,g,ix,F,D=locked_inputs()
    (RESULTS/'n2_window_cache').mkdir(exist_ok=True)
    jobs=[(args.root,s,j+1,ix[i,j],F[i,j],D[i,j]) for i,s in enumerate(ids) for j in range(2)]
    with ProcessPoolExecutor(args.workers) as pool:
        data=[]
        for j,item in enumerate(pool.map(night,jobs),1):
            data.append(item)
            if j%200==0 or j==len(jobs): print(j,'nights',flush=True)
    f,d=zip(*data)
    f=np.asarray(f).reshape(-1,2,4,6,6)
    d=np.asarray(d).reshape(-1,2,4,6)
    scores={ms:(rates(f[:,:,i],g,50),rates(d[:,:,i],g,50)) for i,ms in enumerate(MS)}
    base,bd=scores[200]
    prior=pd.read_csv(RESULTS/'n2_envelope_people.csv').set_index('nsrrid').loc[ids]
    np.testing.assert_allclose([base,bd],prior[['real','diag']].to_numpy().T,rtol=0,atol=1e-9)
    rows=[]
    people=pd.DataFrame(dict(nsrrid=ids,age_low=g))
    for ms,(u,v) in scores.items():
        people[f'full_{ms}']=u
        people[f'diag_{ms}']=v
        row=dict(ms=ms,bins=30000//ms,n=len(u),full_pct=u.mean(),diag_pct=v.mean())
        for name,values in [('gain',u-v),('gain_change',u-v-(base-bd)),('full_change',u-base)]:
            row[name]=values.mean()
            row[name+'_lo'],row[name+'_hi']=interval(values,g)
        rows.append(row)
    people.to_csv(RESULTS/'n2_window_people.csv',index=False)
    tab=pd.DataFrame(rows)
    tab.to_csv(RESULTS/'n2_window_summary.csv',index=False)
    print(tab.to_string(index=False))
if __name__=='__main__': main()
