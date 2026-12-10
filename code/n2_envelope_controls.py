"""Run the locked N2 envelope controls: python code/n2_envelope_controls.py SHHS_ROOT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from math import comb

from n2_age_matched import FS, FILTERS, RESULTS, SEED, intrinsic_mean, to_125
from n2_lead_duration import locked_inputs
from n2_identification import airm_distances
from n2_top1_bootstrap import bootstrap_means
import numpy as np
import pandas as pd
from scipy.signal import hilbert, sosfiltfilt
from scipy.spatial.distance import cdist


def envelopes(signal, fs, selected):
    x = signal.reshape(-1)
    last = len(x)-1
    pos = (selected[:,None]*(30*fs) + np.arange(-5*fs,35*fs)) % (2*last)
    windows = to_125(x[np.minimum(pos,2*last-pos)].astype(float), fs)
    bands = []
    for sos in FILTERS:
        amp = np.abs(hilbert(sosfiltfilt(sos,windows,axis=1),axis=1)[:,5*FS:35*FS])
        bands.append(np.log(amp.reshape(len(selected),150,25).mean(axis=2)+1e-6))
    values = np.stack(bands,axis=1)
    return values-values.mean(axis=2,keepdims=True)


def covariance(values):
    cov = values @ values.swapaxes(1,2) / 149
    dimension = cov.shape[1]
    cov += (1e-6*np.trace(cov,axis1=1,axis2=2)/dimension)[:,None,None]*np.eye(dimension)
    return cov


def extract(job):
    root,sid,visit,indices,ref,diag,cache = job
    path = cache / f"{sid}-{visit}.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["indices"],indices)
            np.testing.assert_allclose(z["reference"],ref,atol=1e-9,rtol=0)
            assert z["shifted"].shape==(20,6,6)
        return
    wave = f"shhs{visit}"
    with np.load(root/"shhs/handle"/wave/f"{wave}-{sid}.npz",allow_pickle=True) as z:
        info = z["channel_info"].item()
        if isinstance(info,list):
            info=info[0]
        assert np.all(z["y"][indices]==2)
        values=envelopes(z["EEG"],int(info["EEG"]["fs"]),indices)
    real = covariance(values)
    np.testing.assert_allclose(intrinsic_mean(real),ref,atol=1e-9,rtol=0)
    logdiag=np.log(real.diagonal(axis1=1,axis2=2)).mean(axis=0)
    np.testing.assert_allclose(logdiag,diag,atol=1e-9,rtol=0)
    five=covariance(values[:,:5])
    shifted=[]
    offdiag=np.triu_indices(6,1)
    magnitudes=[np.abs(real[:,offdiag[0],offdiag[1]]).mean()]
    for draw in range(20):
        rng=np.random.default_rng([SEED,int(sid),visit,draw])
        shift=rng.integers(150,size=(*values.shape[:2],1))
        cov=covariance(np.take_along_axis(values,(np.arange(150)-shift)%150,axis=2))
        np.testing.assert_allclose(cov.diagonal(axis1=1,axis2=2),real.diagonal(axis1=1,axis2=2),rtol=1e-12)
        magnitudes.append(np.abs(cov[:,offdiag[0],offdiag[1]]).mean())
        shifted.append(intrinsic_mean(cov))
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,indices=indices,reference=ref,five=intrinsic_mean(five),
             five_diag=np.log(five.diagonal(axis1=1,axis2=2)).mean(axis=0),
             shifted=shifted,mean_abs_offdiag=magnitudes)
    tmp.replace(path)


def rates(features,groups,size):
    scores=np.full(len(groups),np.nan)
    for group in np.unique(groups):
        idx=np.flatnonzero(groups==group)
        if len(idx)<size:
            continue
        a,b=features[idx,0],features[idx,1]
        distances=cdist(a,b) if a.ndim==2 else np.stack([airm_distances(q,b) for q in a])
        true=distances.diagonal()[:,None]
        assert np.isfinite(distances).all() and np.all((distances==true).sum(axis=1)==1)
        scores[idx]=[100*comb(int(w),size-1)/comb(len(idx)-1,size-1)
                     for w in (distances>true).sum(axis=1)]
    return scores


def interval(diff,groups):
    draws=sum(bootstrap_means(diff[groups==g],int(g))*(groups==g).sum() for g in np.unique(groups))/len(diff)
    return np.percentile(draws,[2.5,97.5])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    ids,g,ix,ref,diag=locked_inputs()
    cache=RESULTS/"n2_envelope_v1"
    cache.mkdir(exist_ok=True)
    jobs=[(args.root,s,v+1,ix[i,v],ref[i,v],diag[i,v],cache) for i,s in enumerate(ids) for v in range(2)]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,_ in enumerate(pool.map(extract,jobs),1):
            if i%100==0: print(i,len(jobs),flush=True)
    saved={k:[] for k in ("five","five_diag","shifted","mean_abs_offdiag")}
    for _,s,v,*_ in jobs:
        with np.load(cache/f"{s}-{v}.npz") as z:
            for k in saved: saved[k].append(z[k])
    data={k:np.array(a).reshape(len(ids),2,*a[0].shape) for k,a in saved.items()}
    pd.DataFrame(dict(draw=range(-1,20),mean_abs_epoch_offdiag=
                      data["mean_abs_offdiag"].mean(axis=(0,1)))).to_csv(
                          RESULTS/"n2_envelope_offdiag.csv",index=False)
    df=pd.DataFrame(dict(nsrrid=ids,age_low=g,real=rates(ref,g,50),diag=rates(diag,g,50),
                         five=rates(data["five"],g,50),five_diag=rates(data["five_diag"],g,50)))
    shift=np.stack([rates(data["shifted"][:,:,i],g,50) for i in range(20)])
    df["shifted"]=shift.mean(axis=0)
    df.to_csv(RESULTS/"n2_envelope_people.csv",index=False)
    pd.DataFrame(dict(draw=np.arange(20),rate_pct=shift.mean(axis=1))).to_csv(RESULTS/"n2_envelope_draws.csv",index=False)
    contrasts={"six_gain":df.real-df.diag,"five_gain":df.five-df.five_diag,
               "five_minus_six_gain":(df.five-df.five_diag)-(df.real-df.diag),
               "shift_gain":df.shifted-df.diag,"real_minus_shift":df.real-df.shifted}
    out=[]
    for name,d in contrasts.items():
        lo,hi=interval(d.to_numpy(),g)
        out.append(dict(contrast=name,pp=d.mean(),lo=lo,hi=hi))
    pd.DataFrame(out).to_csv(RESULTS/"n2_envelope_contrasts.csv",index=False)
    print(df.mean(),out,flush=True)


if __name__=="__main__":
    main()
