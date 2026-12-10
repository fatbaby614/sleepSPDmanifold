"""Sleep Cassette two-night replication and common-age SHHS bridge."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from n2_envelope_controls import envelopes, covariance, rates, interval
from n2_age_matched import choose_epochs, intrinsic_mean, RESULTS, SEED, to_125
from n2_lead_duration import locked_inputs, nested_indices
from n2_signal_qc import BANDPASS, NOTCH
from scipy.signal import filtfilt, sosfiltfilt
import pyedflib
import numpy as np
import pandas as pd


def night(job):
    folder,sid,visit=job
    prefix=f"SC4{sid:02d}{visit}"
    psg,=folder.glob(prefix+"*PSG.edf")
    hyp,=folder.glob(prefix+"*Hypnogram.edf")
    with pyedflib.EdfReader(str(hyp)) as h:
        onset,duration,labels=h.readAnnotations()
        start=h.getStartdatetime()
    with pyedflib.EdfReader(str(psg)) as e:
        offset=(start-e.getStartdatetime()).total_seconds()
        n2=labels=="Sleep stage 2"
        starts=(offset+onset[n2])/30
        lengths=duration[n2]/30
        np.testing.assert_allclose(starts,np.round(starts),atol=1e-7,rtol=0)
        np.testing.assert_allclose(lengths,np.round(lengths),atol=1e-7,rtol=0)
        idx=np.concatenate([np.arange(round(a),round(a+b)) for a,b in zip(starts,lengths)]).astype(int)
        assert np.all(np.diff(idx)>0) and idx.min()>=0
        keep=np.ones(len(idx),dtype=bool)
        signals=[]
        for label in ("EEG Fpz-Cz","EEG Pz-Oz"):
            ch=e.getSignalLabels().index(label)
            fs=int(e.getSampleFrequency(ch))
            assert fs==100 and e.getPhysicalDimension(ch).lower() in ("uv","µv","μv")
            x=e.readSignal(ch)
            length=len(x)//(30*fs)
            assert idx.max()<length
            epochs=x[:length*30*fs].reshape(length,-1)[idx]
            clean=filtfilt(*NOTCH,sosfiltfilt(BANDPASS,to_125(epochs,fs),axis=1),axis=1)
            keep &= (np.ptp(clean,axis=1)<200)&(np.std(clean,axis=1)>0.5)
            signals.append(x)
    eligible=idx[keep]
    feats={}
    if len(eligible)>=100:
        rng=np.random.default_rng([SEED,sid,visit])
        if len(eligible)>=200:
            selected,_=choose_epochs(eligible,length,rng)
            selected=selected[nested_indices(sid,visit,0)[1]]
        else:
            selected=np.array([rng.choice(pool) for pool in np.array_split(eligible,100)])
        for i,x in enumerate(signals):
            cov=covariance(envelopes(x,fs,selected))
            feats[i]=(intrinsic_mean(cov),np.log(cov.diagonal(axis1=1,axis2=2)).mean(axis=0))
    return sid,visit,len(idx),len(eligible),feats


def evaluate(label,ids,ages,full,diag):
    g=(ages//10*10).astype(int)
    f,d=rates(full,g,10),rates(diag,g,10)
    valid=np.isfinite(f)&np.isfinite(d)
    if not valid.any(): raise ValueError(f"No eligible stratum in {label}")
    tab=pd.DataFrame(dict(cohort_lead=label,id=ids[valid],age=ages[valid],age_low=g[valid],
                          full_pct=f[valid],diag_pct=d[valid]))
    gain=f[valid]-d[valid]
    lo,hi=interval(gain,g[valid])
    row=dict(cohort_lead=label,n=len(tab),full_pct=f[valid].mean(),diagonal_pct=d[valid].mean(),
             gain_pp=gain.mean(),ci_low=lo,ci_high=hi)
    return tab,row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    meta=pd.read_excel(args.root/"SC-subjects.xls").set_index(["subject","night"],verify_integrity=True)
    folder=args.root/"sleep-cassette"
    assert len(list(folder.glob("*PSG.edf")))==len(meta)
    nights={}
    audit=[]
    with ProcessPoolExecutor(args.workers) as pool:
        for sid,v,total,clean,feat in pool.map(night,[(folder,int(s),int(v)) for s,v in meta.index]):
            age=int(meta.loc[(sid,v),"age"])
            audit.append(dict(subject=sid,night=v,age=age,n2=total,clean=clean))
            nights[sid,v]=feat
    audit=pd.DataFrame(audit)
    audit.to_csv(RESULTS/"sleepedf_n2_nights.csv",index=False)
    paired=audit.pivot(index="subject",columns="night",values="clean").dropna()
    baseline=audit.query("night==1").set_index("subject").age
    ids=paired.index[(paired.min(axis=1)>=100)].to_numpy()
    ages=baseline.loc[ids].to_numpy()
    ids200=paired.index[paired.min(axis=1)>=200]
    counts=baseline.loc[ids200].floordiv(5).value_counts()
    assert counts.max()<50, "Primary 200/50 design feasible; use the primary protocol"
    tables,summary=[],[]
    for lead,label in enumerate(["Fpz-Cz","Pz-Oz"]):
        def feature(k):
            return np.array([[nights[s,v][lead][k] for v in (1,2)] for s in ids])
        table,row=evaluate("SC_"+label,ids,ages,feature(0),feature(1))
        tables.append(table)
        summary.append(row)
    # Apply exactly the same candidate count and decade boundaries on common ages.
    shids,_,_,_,_=locked_inputs()
    sha=pd.read_csv(RESULTS/"n2_200_distances.csv").set_index("nsrrid").loc[shids,"baseline_age"].to_numpy()
    overlap=(ages>=sha.min())&(ages<=sha.max())
    ext,row=evaluate("SC_Fpz-Cz_common",ids[overlap],ages[overlap], 
        np.array([[nights[s,v][0][0] for v in (1,2)] for s in ids[overlap]]),
        np.array([[nights[s,v][0][1] for v in (1,2)] for s in ids[overlap]]))
    tables.append(ext)
    summary.append(row)
    shfull,shdiag,keys=[],[],[]
    for path in sorted((RESULTS/"n2_lead_duration_features").glob("nights_*.npz")):
        with np.load(path) as z:
            keys.extend(zip(z["ids"],z["visits"]))
            shfull.extend(z["c4_short_full"][:,0,1])
            shdiag.extend(z["c4_short_diagonal"][:,0,1])
    assert keys==[(s,v) for s in shids for v in (1,2)]
    use=(sha>=ext.age.min())&(sha<=ext.age.max())&np.isin(sha//10*10,ext.age_low.unique())
    tab,row=evaluate("SHHS_C4_common",shids[use],sha[use],
                     np.array(shfull).reshape(-1,2,6,6)[use],np.array(shdiag).reshape(-1,2,6)[use])
    tables.append(tab)
    summary.append(row)
    pd.concat(tables).to_csv(RESULTS/"sleepedf_n2_people.csv",index=False)
    pd.DataFrame(summary).to_csv(RESULTS/"sleepedf_n2_summary.csv",index=False)
    print(len(meta),len(paired),len(ids),len(ids200),counts.max(),summary,flush=True)


if __name__=="__main__":
    main()
