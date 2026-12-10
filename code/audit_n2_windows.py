"""Independent checks of fractional binning, every window's rankings and paired effects."""
from pathlib import Path
from n2_time_windows import MS,bin_amp
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from scipy.spatial.distance import cdist
r=Path(__file__).resolve().parents[1]/'results'
a=np.random.default_rng(721).random((5,3750))
for ms in MS:
    check=np.repeat(a,2,axis=1).reshape(len(a),-1,ms//4).mean(2)
    np.testing.assert_allclose(bin_amp(a,ms),check,rtol=0,atol=1e-13)
p=pd.read_csv(r/'n2_window_people.csv').set_index('nsrrid',verify_integrity=True)
summary=pd.read_csv(r/'n2_window_summary.csv').set_index('ms')
assert len(p)==2197
base=p.full_200-p.diag_200
for age,rows in p.groupby('age_low'):
    n=len(rows)
    items=[]
    for sid in rows.index:
        for v in (1,2):
            with np.load(r/'n2_window_cache'/f'shhs{v}-{sid}.npz') as t:
                items.append((t['f'],t['d']))
    f,d=zip(*items)
    f=np.asarray(f).reshape(n,2,4,6,6)
    d=np.asarray(d).reshape(n,2,4,6)
    assert np.linalg.eigvalsh(f).min()>0
    for i,ms in enumerate(MS):
        b=np.linalg.inv(np.linalg.cholesky(f[:,0,i]))
        dist=np.stack([np.linalg.norm(np.log(np.linalg.eigvalsh(u@f[:,1,i]@u.T)),axis=1) for u in b])
        for label,matrix in [('full',dist),('diag',cdist(d[:,0,i],d[:,1,i]))]:
            t=np.diag(matrix)[:,None]
            assert np.all((matrix==t).sum(1)==1)
            prob=100*hypergeom.pmf(0,n-1,(matrix<t).sum(1),49)
            np.testing.assert_allclose(prob,rows[f'{label}_{ms}'],rtol=0,atol=1e-9)
for ms in MS:
    u,v=p[f'full_{ms}'],p[f'diag_{ms}']
    np.testing.assert_allclose(summary.loc[ms,['full_pct','diag_pct','gain','gain_change','full_change']],
        [u.mean(),v.mean(),(u-v).mean(),(u-v-base).mean(),(u-p.full_200).mean()],rtol=0,atol=1e-9)
print('PASS: fractional bins, SPD, all 17576 probabilities and paired point estimates.')
