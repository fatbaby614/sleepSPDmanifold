from n2_time_windows import RESULTS, intrinsic_mean, locked_inputs, rates, interval
from n2_envelope_controls import envelopes
import numpy as np,pandas as pd,sys,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def cov(z):
    z=z-z.mean(-1,keepdims=True)
    c=z@z.swapaxes(-1,-2)/(z.shape[-1]-1)
    return c+(1e-6*np.trace(c,axis1=1,axis2=2)/6)[:,None,None]*np.eye(6)
def diag(c):return np.log(c.diagonal(axis1=1,axis2=2)).mean(0)
def night(job):
    root,s,v,ix=job
    stem=f'shhs{v}-{s}.npz'
    source=root/'shhs/handle'/f'shhs{v}'/stem
    out=RESULTS/'long_controls_cache'/stem
    ref=RESULTS/'n2_window_cache'/stem
    key=hashlib.sha256(ix.tobytes()+ref.read_bytes()+Path(__file__).read_bytes()+str(source.stat().st_mtime_ns).encode()).hexdigest()
    if out.exists():
        with np.load(out) as z:
            if str(z['key'])==key:return z['f'],z['d']
    with np.load(source) as z:
        x=z['EEG']
        assert np.all(z['y'][ix]==2)
    short=envelopes(x,x.shape[1]//30,ix)
    # Centering the logs only multiplies amplitudes by a band/epoch constant.
    # The additive epsilon is already inside exp(short) and survives averaging.
    long=np.log(np.exp(short).reshape(200,6,30,5).mean(-1))
    c=cov(long)
    with np.load(ref) as r:
        for k,t in [(1,cov(short)),(3,c)]:
            np.testing.assert_allclose(intrinsic_mean(t),r['f'][k],rtol=0,atol=1e-9)
            np.testing.assert_allclose(diag(t),r['d'][k],rtol=0,atol=1e-9)
    f=[];d=[]
    for j in range(5):
        a=cov(short[:,:,j::5])
        f.append(intrinsic_mean(a));d.append(diag(a))
    for j in range(20):
        rng=np.random.default_rng([78101,20261203,int(s),v,j])
        u=rng.integers(30,size=(200,6,1))
        a=cov(np.take_along_axis(long,(np.arange(30)-u)%30,axis=2))
        np.testing.assert_allclose(a.diagonal(axis1=1,axis2=2),c.diagonal(axis1=1,axis2=2),rtol=0,atol=1e-12)
        f.append(intrinsic_mean(a))
    tmp=out.with_suffix('.tmp.npz')
    np.savez(tmp,key=key,f=f,d=d)
    tmp.replace(out)
    return f,d

def score(job):return rates(*job,50)

if __name__=='__main__':
    ids,g,ix,_,_=locked_inputs()
    (RESULTS/'long_controls_cache').mkdir(exist_ok=True)
    jobs=[(Path(sys.argv[1]),s,v,ix[i,v-1]) for i,s in enumerate(ids) for v in [1,2]]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv)>2 else 6) as pool:
        data=[]
        for i,item in enumerate(pool.map(night,jobs),1):
            data.append(item)
            if i%250==0 or i==len(jobs):print(i,flush=True)
        f,d=zip(*data)
        f=np.asarray(f).reshape(-1,2,25,6,6)
        d=np.asarray(d).reshape(-1,2,5,6)
        scores=np.array(list(pool.map(score,[(x[:,:,j],g) for x in [f,d] for j in range(x.shape[2])])))
    p=pd.read_csv(RESULTS/'n2_window_people.csv').set_index('nsrrid').loc[ids]
    e=pd.read_csv(RESULTS/'n2_envelope_people.csv').set_index('nsrrid').loc[ids]
    np.testing.assert_allclose(e.real,p.full_200)
    np.testing.assert_allclose(e['diag'],p.diag_200)
    u,v,w=scores[:5].mean(0),scores[25:].mean(0),scores[5:25].mean(0)
    a,b,c,d=p.full_200,p.diag_200,p.full_1000,p.diag_1000
    tests={'shift1_full':w,'shift1_gain':w-d,'alignment1':c-w,'alignment02':a-e.shifted,
           'alignment_change':(c-w)-(a-e.shifted),'thin_full':u,'thin_diag':v,'thin_gain':u-v,
           'thin_minus_short_full':u-a,'thin_minus_short_gain':u-v-(a-b),
           'long_minus_thin_full':c-u,'long_minus_thin_diag':d-v,'long_minus_thin_gain':c-d-(u-v)}
    pd.DataFrame(tests,index=p.index).to_csv(RESULTS/'long_controls_people.csv')
    t=pd.DataFrame([[k,np.mean(x),*interval(np.asarray(x),g)] for k,x in tests.items()],columns=['contrast','estimate','lo','hi'])
    t.to_csv(RESULTS/'long_controls_summary.csv',index=False)
    pd.DataFrame(dict(method=['phase']*5+['shift']*20,index=list(range(5))+list(range(20)),full=scores[:25].mean(1),diagonal=np.r_[scores[25:].mean(1),np.repeat(d.mean(),20)])).to_csv(RESULTS/'long_controls_draws.csv',index=False)
    print(t.to_string(index=False))
