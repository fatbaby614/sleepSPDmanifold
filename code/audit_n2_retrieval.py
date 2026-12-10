"""Independent N2 audit. Usage: python code/audit_n2_retrieval.py E:/datasets/Sleep/SHHS"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import hypergeom
R=Path(__file__).resolve().parents[1]/'results'
root=Path(sys.argv[1])/'shhs'
def csv(name):
    return pd.read_csv(R/(name+'.csv'))
def meta(v,cols):
    return pd.read_csv(root/f'datasets/shhs{v}-dataset-0.21.0.csv',encoding='latin1',usecols=['nsrrid']+cols).set_index('nsrrid',verify_integrity=True)
def edfs(v):
    return {int(p.stem.split('-')[1]) for p in (root/f'polysomnography/edfs/shhs{v}').glob('*.edf')}
a=meta(1,['age_s1','gender','stdydtqa'])
b=meta(2,['stdatep'])
q=csv('n2_signal_qc_by_participant').set_index('nsrrid',verify_integrity=True)
assert edfs(1)&edfs(2)==set(q.index)
for k in [120,180,200,240]:
    print(k,*[(q[[f'shhs{v}_{c}' for v in [1,2]]].min(axis=1)>=k).sum() for c in ['before','after']])
z=np.load(R/'n2_200_nights.npz')
x=np.load(R/'n2_representation_features.npz')
eligible=q.index[(q.shhs1_after>=200)&(q.shhs2_after>=200)]
assert set(eligible)==set(z['nsrrid'])
age=a.loc[eligible].age_s1//5*5
ids=x['nsrrid']
assert set(age.index[age.groupby(age).transform('size')>=50])==set(ids) and len(np.unique(ids))==len(ids)
ix=pd.Index(z['nsrrid']).get_indexer(ids)
g=age.loc[ids].to_numpy()
sex=a.loc[ids].gender.to_numpy()
days=(b.stdatep-a.stdydtqa).loc[ids]
print('age, women, days',np.percentile(a.loc[ids].age_s1,[25,50,75]),sum(sex==2),np.percentile(days,[0,25,50,75,100]))
assert (np.diff(z['epoch_indices'],axis=-1)>0).all()
full=z['matrices'][ix]
diag=x['log_diagonal']
print('min eigenvalue',np.linalg.eigvalsh(full).min())
def distance(t):
    if t.ndim==3:
        return cdist(t[:,0],t[:,1],'cityblock' if t.shape[-1]==179 else 'euclidean')
    # Whiten using Cholesky factors, independent of the original symmetric square root.
    w=np.linalg.inv(np.linalg.cholesky(t[:,0]))
    return np.array([np.linalg.norm(np.log(np.linalg.eigvalsh(u@t[:,1]@u.T)),axis=-1) for u in w])
def score(t,groups,reverse=False,jack=False):
    scores=np.full(len(ids),np.nan)
    delta=np.zeros(len(ids))
    ranks=np.zeros(len(ids),int)
    top=np.zeros((len(ids),10))
    for st in np.unique(groups):
        ii=np.where(groups==st)[0]
        n=len(ii)
        if n<50: continue
        d=distance(t[ii])
        if reverse: d=d.T
        assert np.isfinite(d).all() and ((d==np.diag(d)[:,None]).sum(1)==1).all()
        closer=d<np.diag(d)[:,None]
        r=closer.sum(1)
        ranks[ii]=r+1
        top[ii]=100*hypergeom.cdf(np.arange(10),n-1,r[:,None],49)
        scores[ii]=top[ii,0]
        if jack:
            assert n>=51
            # Removing one person also removes their follow-up from all other galleries.
            lookup=100*hypergeom.pmf(0,n-2,np.arange(n-1),49)
            left=lookup[np.clip(r[:,None]-closer.astype(int),0,n-2)]
            np.fill_diagonal(left,0)
            delta[ii]=left.sum(0)-scores[ii].sum()
    return scores,ranks,top.mean(0),delta
def ci(v,st):
    rng=np.random.default_rng(7122026)
    total=np.zeros(50000)
    for k in np.unique(st):
        y=v[st==k]
        for i in range(0,50000,500):
            total[i:i+500]+=rng.choice(y,(500,len(y))).sum(1)
    return np.percentile(total/len(v),[2.5,97.5])
def compare(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-9)
prior=csv('n2_representation_by_person')
curve=csv('n2_retrieval_curve')
store={}
for name,t in [('full',full),('diagonal',diag),('spectrum',x['log_psd'])]:
    for dr in ['forward','reverse']:
        ref=prior[prior.direction==dr].set_index('nsrrid').loc[ids]
        u,r,c,j=score(t,g,dr=='reverse',dr=='forward')
        compare(u,ref[name+'_top1_pct'])
        compare(r,ref[name+'_rank'])
        if dr=='forward':
            compare(c,curve[curve.method==name].rate_pct)
            store[name]=u,j
        print(name,dr,u.mean())
f,jf=store['full']
d,jd=store['diagonal']
gain=f-d
deleted=(gain.sum()+jf-jd)/(len(ids)-1)
se=np.sqrt(sum((len(v)-1)/len(v)*np.sum((v-v.mean())**2) for k in np.unique(g) for v in [deleted[g==k]]))
print('gain, fresh bootstrap, jackknife SE, approximate normal interval, deletion range',gain.mean(),ci(gain,g),se,gain.mean()+np.array([-1,1])*1.96*se,deleted.min(),deleted.max())
matched=csv('n2_age_sex_people').set_index('nsrrid')
for t,name in [(full,'matched_full_pct'),(diag,'matched_diag_pct')]:
    u=score(t,g*10+sex)[0]
    ok=np.isfinite(u)
    compare(u[ok],matched.loc[ids[ok],name])
    print(name,ok.sum(),np.nanmean(u))
four=[]
for s in ids:
    row=[]
    for v in (1,2):
        with np.load(R/'n2_four_band_nights'/f'{s}-{v}.npz') as h:
            row.append((h['full'],h['diag'],int(h['fs'])))
    four.append(row)
prior4=csv('n2_four_band_people').set_index('nsrrid').loc[ids]
for i,name in enumerate(['four_full','four_diag']):
    u=score(np.array([[v[i] for v in row] for row in four]),g)[0]
    compare(u,prior4[name])
    print(name,u.mean())
ok=np.array([row[1][2]==125 for row in four])
groups=np.where(ok,g,-np.arange(len(g))-1)
fu,du=[score(t,groups)[0] for t in [full,diag]]
print('125Hz only',np.isfinite(fu).sum(),np.nanmean(fu),np.nanmean(du),np.nanmean(fu-du))
print('excluded/included age and women',[(len(i),a.loc[i].age_s1.mean(),(a.loc[i].gender==2).mean()) for i in [q.index.difference(ids),ids]])
print('PASS')
