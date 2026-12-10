from sleepedf_windows import night,MS,RESULTS
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys
import numpy as np,pandas as pd
from scipy.stats import hypergeom
from scipy.spatial.distance import cdist

def delete(x,g):
    # Row zero is intact. Every other row removes one query and its candidate.
    total=np.zeros(len(g)+1)
    for age in np.unique(g):
        i=np.flatnonzero(g==age)
        n=len(i)
        assert n>=11
        a,b=x[i,0],x[i,1]
        if x.ndim==4:
            w=np.linalg.inv(np.linalg.cholesky(a))
            m=np.array([np.linalg.norm(np.log(np.linalg.eigvalsh(t@b@t.T)),axis=1) for t in w])
        else:m=cdist(a,b)
        true=m.diagonal()[:,None]
        assert ((m==true).sum(1)==1).all()
        near=m<true
        r=near.sum(1)
        base=hypergeom.pmf(0,n-1,r,9).sum()
        total+=base
        left=hypergeom.pmf(0,n-2,np.minimum(n-2,r[:,None]-near.astype(int)),9)
        np.fill_diagonal(left,0)
        total[i+1]+=left.sum(0)-base
    total[0]*=100/len(g)
    total[1:]*=100/(len(g)-1)
    return total

if __name__=='__main__':
    folder=Path(sys.argv[1])
    audit=pd.read_csv(RESULTS/'sleepedf_n2_nights.csv').set_index(['subject','night'])
    a=audit.age.unstack().dropna()[1].astype(int)//10*10
    a=a[a.groupby(a).transform('size')>=10]
    assert len(a)==43
    jobs=[(folder/'sleep-cassette',int(s),v,audit.loc[(s,v),'clean']) for s in a.index for v in [1,2]]
    with ProcessPoolExecutor(int(os.environ.get('N2_WORKERS',4))) as pool:
        nights=list(pool.map(night,jobs))
    prev=pd.read_csv(RESULTS/'sleepedf_windows.csv').set_index(['lead','condition','ms'])
    rows=[];details=[]
    for lead,name in enumerate(['SC_Fpz-Cz','SC_Pz-Oz']):
        scores=np.array([[[delete(np.array([x[4*lead+i][j][k] for x in nights]).reshape((43,2,6,6) if k==0 else (43,2,6)),a.to_numpy()) for k in [0,1]] for j in range(22)] for i in range(4)])
        for label,b in [('original100',scores[:,:1]),('all200',scores[:,1:2]),('new100',scores[:,2:])]:
            f,d=b[1].mean(0)
            for ms,block in zip(MS,b):
                u,v=block.mean(0)
                for key,y in [('full',u),('diag',v),('gain',u-v),('dfull',u-f),('dgain',u-v-(f-d))]:
                    np.testing.assert_allclose(y[0],prev.loc[(name,label,ms),key],atol=1e-9,rtol=0)
                    z=y[1:]
                    rows.append([name,label,ms,key,y[0],z.min(),z.max(),(z>1e-9).sum(),(z< -1e-9).sum(),max(abs(z-y[0]))])
                    details.extend([[name,label,ms,key,s,val] for s,val in zip(a.index,z)])
    pd.DataFrame(details,columns='lead condition ms metric omitted value'.split()).to_csv(RESULTS/'sc_window_loo_private.csv',index=False)
    t=pd.DataFrame(rows,columns='lead condition ms metric original minimum maximum positive negative max_abs_change'.split())
    t.to_csv(RESULTS/'sc_window_loo_summary.csv',index=False)
    print(t.query("ms==1000 and metric in ['dfull','dgain']").round(3).to_string(index=False))
