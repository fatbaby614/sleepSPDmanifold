"""Rebuild SHHS galleries, delete Sleep Cassette participants, and permute identities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import comb
from pathlib import Path

from n2_lead_duration import locked_inputs
from n2_sleepedf_replication import night
from n2_identification import RESULTS, airm_distances
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


@lru_cache(None)
def lookup(n, k):
    return np.array([100*comb(w,k-1)/comb(n-1,k-1) for w in range(n)])


def evaluate(label, ids, ages, full, diag, prior, k, draws):
    rng = np.random.default_rng(20261204)
    null_rng = np.random.default_rng(20261205)
    groups = []
    for age in np.unique(ages):
        i = np.flatnonzero(ages == age)
        ds = np.stack([np.stack([airm_distances(q,full[i,1]) for q in full[i,0]]),
                       cdist(diag[i,0],diag[i,1])])
        assert np.isfinite(ds).all() and np.all(np.diff(np.sort(ds,axis=2),axis=2)>0)
        worse = ds > ds.diagonal(axis1=1,axis2=2)[:,:,None]
        lut = lookup(len(i),k)
        np.testing.assert_allclose(lut[worse.sum(axis=2)].T,prior[i],atol=1e-9)
        ranks = np.argsort(np.argsort(ds,axis=2),axis=2)
        groups.append((ids[i],worse,lut[len(i)-1-ranks]))
    shhs = label=="SHHS_C4"
    rows=[]
    for j in range(draws if shhs else len(ids)):
        sums=np.zeros(2)
        n=0
        for members,worse,_ in groups:
            total=len(members)
            idx=(rng.choice(total,int(np.floor(0.8*total)),replace=False)
                 if shhs else np.flatnonzero(members!=ids[j]))
            assert len(idx)>=k
            counts=worse[:,idx,:][:,:,idx].sum(axis=2)
            sums+=lookup(len(idx),k)[counts].sum(axis=1)
            n+=len(idx)
        f,d=sums/n
        rows.append((label,j,None if shhs else ids[j],n,f,d,f-d))
    null=[]
    for j in range(draws):
        sums=np.zeros(2)
        for members,_,probs in groups:
            ix=np.arange(len(members))
            sums+=probs[:,ix,null_rng.permutation(ix)].sum(axis=1)
        f,d=sums/len(ids)
        null.append((label,j,f,d,f-d))
    return rows,null


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sleep_edf",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    ids,g,_,full,diag=locked_inputs()
    prior=pd.read_csv(RESULTS/"n2_representation_by_person.csv").query("direction=='forward'").set_index("nsrrid").loc[ids]
    rows,null=evaluate("SHHS_C4",ids,g,full,diag,prior[["full_top1_pct","diagonal_top1_pct"]].values,50,2000)
    data=pd.read_csv(RESULTS/"sleepedf_n2_people.csv")
    ids=data.loc[data.cohort_lead=="SC_Fpz-Cz","id"].to_numpy()
    jobs=[(args.sleep_edf/"sleep-cassette",int(s),v) for s in ids for v in (1,2)]
    with ProcessPoolExecutor(args.workers) as pool:
        nights={(s,v):feat for s,v,_,_,feat in pool.map(night,jobs)}
    for lead,label in enumerate(["SC_Fpz-Cz","SC_Pz-Oz"]):
        prior=data[data.cohort_lead==label].set_index("id").loc[ids]
        full,diag=[np.array([[nights[s,v][lead][k] for v in (1,2)] for s in ids]) for k in (0,1)]
        r,n=evaluate(label,ids,prior.age_low.values,full,diag,prior[["full_pct","diag_pct"]].values,10,2000)
        rows.extend(r)
        null.extend(n)
    pd.DataFrame(rows,columns=["lead","iteration","omitted","n","full_pct","diag_pct","gain_pp"]).to_csv(
        RESULTS/"n2_gallery_rebuilt.csv",index=False)
    pd.DataFrame(null,columns=["lead","iteration","full_pct","diag_pct","gain_pp"]).to_csv(
        RESULTS/"n2_gallery_permuted.csv",index=False)


    obs=pd.read_csv(RESULTS/"n2_gallery_rebuilt.csv")
    perm=pd.read_csv(RESULTS/"n2_gallery_permuted.csv")
    summary=[]
    for lead,t in obs.groupby("lead"):
        u=perm[perm.lead==lead]
        if lead=="SHHS_C4":
            src=pd.read_csv(RESULTS/"n2_envelope_people.csv")
            orig=(src.real-src.diag).mean()
        else:
            src=data[data.cohort_lead==lead]
            orig=(src.full_pct-src.diag_pct).mean()
        summary.append([lead,len(t),int(t.n.iloc[0]),orig,t.gain_pp.mean(),*t.gain_pp.quantile([0,.025,.5,.975,1]),u.full_pct.mean(),u.diag_pct.mean()])
    pd.DataFrame(summary,columns="lead runs retained original_gain mean_gain min_gain p025 median p975 max_gain perm_full_pct perm_diagonal_pct".split()).to_csv(RESULTS/"n2_gallery_summary.csv",index=False)

if __name__=="__main__":
    main()
